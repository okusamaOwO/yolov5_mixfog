# YOLOv5 Vanilla Mean Teacher Training
# Semi-supervised training using the Mean Teacher paradigm.
#
# Usage:
#   python train_mean_teacher.py \
#       --data data/your_data.yaml \
#       --weights yolov5s.pt \
#       --epochs 100 \
#       --weight-consistency-loss 1.0
#
# data.yaml must include a 'target_train' key pointing to unlabeled images.

from helpers.sigmoid_rampup import sigmoid_rampup
from helpers.update_teacher import update_teacher
from helpers.add_noise import add_weak_augmentation, add_strong_augmentation
from utils.torch_utils import (
    EarlyStopping,
    ModelEMA,
    de_parallel,
    select_device,
    smart_DDP,
    smart_optimizer,
    smart_resume,
    torch_distributed_zero_first,
)
from utils.plots import plot_evolve
from utils.metrics import fitness
from utils.loss import ComputeLoss
from utils.loggers.comet.comet_utils import check_comet_resume
from utils.loggers import LOGGERS, Loggers
from utils.general import (
    LOGGER,
    TQDM_BAR_FORMAT,
    check_amp,
    check_dataset,
    check_file,
    check_git_info,
    check_git_status,
    check_img_size,
    check_requirements,
    check_suffix,
    check_yaml,
    colorstr,
    get_latest_run,
    increment_path,
    init_seeds,
    intersect_dicts,
    labels_to_class_weights,
    labels_to_image_weights,
    methods,
    one_cycle,
    print_args,
    print_mutation,
    strip_optimizer,
    yaml_save,
)
from utils.downloads import attempt_download, is_url
from utils.dataloaders import create_dataloader
from utils.callbacks import Callbacks
from utils.autobatch import check_train_batch_size
from utils.autoanchor import check_anchors
from models.yolo import Model
from models.experimental import attempt_load
import val as validate  # for end-of-epoch mAP
import argparse
import math
import os
import random
import subprocess
import sys
import time
from copy import deepcopy
from datetime import datetime, timedelta
from itertools import cycle
from pathlib import Path

try:
    import comet_ml  # must be imported before torch (if installed)
except ImportError:
    comet_ml = None

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.optim import lr_scheduler
from tqdm import tqdm

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative


LOCAL_RANK = int(os.getenv("LOCAL_RANK", -1))
RANK = int(os.getenv("RANK", -1))
WORLD_SIZE = int(os.getenv("WORLD_SIZE", 1))
GIT_INFO = check_git_info()


def train(hyp, opt, device, callbacks):
    """
    Vanilla Mean Teacher semi-supervised training for YOLOv5.

    A student model is trained on labeled source data with the standard supervised loss.
    Simultaneously, a teacher model (EMA of the student) generates pseudo-labels on
    unlabeled target data; the student is penalised by a consistency loss against those
    soft predictions. The teacher is never updated directly by back-prop.

    Args:
        hyp  (str | dict): Path to hyperparameters YAML or a hyp dict.
        opt  (argparse.Namespace): Parsed command-line options.
        device (torch.device): Training device.
        callbacks (Callbacks): Training callbacks object.
    """
    (
        save_dir, epochs, batch_size, weights, single_cls, evolve,
        data, cfg, resume, noval, nosave, workers, freeze,
    ) = (
        Path(opt.save_dir), opt.epochs, opt.batch_size, opt.weights,
        opt.single_cls, opt.evolve, opt.data, opt.cfg, opt.resume,
        opt.noval, opt.nosave, opt.workers, opt.freeze,
    )
    callbacks.run("on_pretrain_routine_start")

    # ── Directories ──────────────────────────────────────────────────────────
    w = save_dir / "weights"
    (w.parent if evolve else w).mkdir(parents=True, exist_ok=True)
    last, best = w / "last.pt", w / "best.pt"

    # ── Hyperparameters ───────────────────────────────────────────────────────
    if isinstance(hyp, str):
        with open(hyp, errors="ignore") as f:
            hyp = yaml.safe_load(f)
    LOGGER.info(colorstr("hyperparameters: ") +
                ", ".join(f"{k}={v}" for k, v in hyp.items()))
    opt.hyp = hyp.copy()

    if not evolve:
        yaml_save(save_dir / "hyp.yaml", hyp)
        yaml_save(save_dir / "opt.yaml", vars(opt))

    # ── Loggers ───────────────────────────────────────────────────────────────
    data_dict = None
    if RANK in {-1, 0}:
        include_loggers = list(LOGGERS)
        if getattr(opt, "ndjson_console", False):
            include_loggers.append("ndjson_console")
        if getattr(opt, "ndjson_file", False):
            include_loggers.append("ndjson_file")
        loggers = Loggers(
            save_dir=save_dir,
            weights=weights,
            opt=opt,
            hyp=hyp,
            logger=LOGGER,
            include=tuple(include_loggers),
        )
        for k in methods(loggers):
            callbacks.register_action(k, callback=getattr(loggers, k))
        data_dict = loggers.remote_dataset
        if resume:
            weights, epochs, hyp, batch_size = opt.weights, opt.epochs, opt.hyp, opt.batch_size

    # ── Config ────────────────────────────────────────────────────────────────
    plots = not evolve and not opt.noplots
    cuda = device.type != "cpu"
    init_seeds(opt.seed + 1 + RANK, deterministic=True)
    with torch_distributed_zero_first(LOCAL_RANK):
        data_dict = data_dict or check_dataset(data)

    train_path = data_dict["train"]
    val_path = data_dict["val"]
    assert "target_train" in data_dict, (
        "'target_train' key not found in data yaml. "
        "Please add a 'target_train' entry pointing to your unlabeled images."
    )
    unsupervised_data_path = data_dict["target_train"]

    nc = 1 if single_cls else int(data_dict["nc"])
    names = {0: "item"} if single_cls and len(
        data_dict["names"]) != 1 else data_dict["names"]
    is_coco = isinstance(val_path, str) and val_path.endswith(
        "coco/val2017.txt")

    # EMA decay for teacher update
    alpha = opt.ema_alpha

    # ── Student Model ─────────────────────────────────────────────────────────
    check_suffix(weights, ".pt")
    pretrained = weights.endswith(".pt")
    if pretrained:
        with torch_distributed_zero_first(LOCAL_RANK):
            weights = attempt_download(weights)
        ckpt = torch.load(weights, map_location="cpu")
        student_model = Model(
            cfg or ckpt["model"].yaml, ch=3, nc=nc, anchors=hyp.get("anchors")).to(device)
        exclude = ["anchor"] if (cfg or hyp.get(
            "anchors")) and not resume else []
        csd = ckpt["model"].float().state_dict()
        csd = intersect_dicts(csd, student_model.state_dict(), exclude=exclude)
        student_model.load_state_dict(csd, strict=False)
        LOGGER.info(
            f"Transferred {len(csd)}/{len(student_model.state_dict())} items from {weights}")
    else:
        student_model = Model(
            cfg, ch=3, nc=nc, anchors=hyp.get("anchors")).to(device)
    amp = check_amp(student_model)

    # ── Freeze layers ─────────────────────────────────────────────────────────
    freeze = [f"model.{x}." for x in (
        freeze if len(freeze) > 1 else range(freeze[0]))]
    for k, v in student_model.named_parameters():
        v.requires_grad = True
        if any(x in k for x in freeze):
            LOGGER.info(f"freezing {k}")
            v.requires_grad = False

    # ── Image / batch size ────────────────────────────────────────────────────
    gs = max(int(student_model.stride.max()), 32)
    imgsz = check_img_size(opt.imgsz, gs, floor=gs * 2)
    if RANK == -1 and batch_size == -1:
        batch_size = check_train_batch_size(student_model, imgsz, amp)
        loggers.on_params_update({"batch_size": batch_size})

    # ── Optimizer ─────────────────────────────────────────────────────────────
    nbs = 64
    accumulate = max(round(nbs / batch_size), 1)
    hyp["weight_decay"] *= batch_size * accumulate / nbs
    optimizer = smart_optimizer(
        student_model, opt.optimizer, hyp["lr0"], hyp["momentum"], hyp["weight_decay"])

    # ── Scheduler ─────────────────────────────────────────────────────────────
    if opt.cos_lr:
        lf = one_cycle(1, hyp["lrf"], epochs)
    else:
        def lf(x):
            return (1 - x / epochs) * (1.0 - hyp["lrf"]) + hyp["lrf"]

    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)

    # ── EMA (for logging / checkpointing student EMA) ─────────────────────────
    ema = ModelEMA(student_model) if RANK in {-1, 0} else None

    # ── Resume ────────────────────────────────────────────────────────────────
    best_fitness, start_epoch = 0.0, 0
    if pretrained:
        if resume:
            best_fitness, start_epoch, epochs = smart_resume(
                ckpt, optimizer, ema, weights, epochs, resume)
        del ckpt, csd

    # ── DP mode ───────────────────────────────────────────────────────────────
    if cuda and RANK == -1 and torch.cuda.device_count() > 1:
        LOGGER.warning(
            "WARNING ⚠️ DP not recommended, use torch.distributed.run for best DDP Multi-GPU results.")
        student_model = torch.nn.DataParallel(student_model)

    # ── SyncBatchNorm ─────────────────────────────────────────────────────────
    if opt.sync_bn and cuda and RANK != -1:
        student_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(
            student_model).to(device)
        LOGGER.info("Using SyncBatchNorm()")

    # ── Labeled (supervised) dataloader ───────────────────────────────────────
    train_loader, dataset = create_dataloader(
        train_path,
        imgsz,
        batch_size // WORLD_SIZE,
        gs,
        single_cls,
        hyp=hyp,
        augment=True,
        cache=None if opt.cache == "val" else opt.cache,
        rect=opt.rect,
        rank=LOCAL_RANK,
        workers=workers,
        image_weights=opt.image_weights,
        quad=opt.quad,
        prefix=colorstr("train: "),
        shuffle=True,
        seed=opt.seed,
    )

    # ── Unlabeled (unsupervised) dataloader ───────────────────────────────────
    # augment=False because we handle weak/strong augmentation manually
    unsupervised_loader, _ = create_dataloader(
        unsupervised_data_path,
        imgsz,
        batch_size // WORLD_SIZE,
        gs,
        single_cls,
        hyp=hyp,
        augment=False,
        cache=None if opt.cache == "val" else opt.cache,
        rect=opt.rect,
        rank=LOCAL_RANK,
        workers=workers,
        image_weights=False,
        quad=opt.quad,
        prefix=colorstr("unlabeled: "),
        shuffle=True,
        seed=opt.seed,
    )

    labels = np.concatenate(dataset.labels, 0)
    mlc = int(labels[:, 0].max())
    assert mlc < nc, f"Label class {mlc} exceeds nc={nc} in {data}. Possible class labels are 0-{nc - 1}"

    # ── Validation loader ─────────────────────────────────────────────────────
    if RANK in {-1, 0}:
        val_loader = create_dataloader(
            val_path,
            imgsz,
            batch_size // WORLD_SIZE * 2,
            gs,
            single_cls,
            hyp=hyp,
            cache=None if noval else opt.cache,
            rect=True,
            rank=-1,
            workers=workers * 2,
            pad=0.5,
            prefix=colorstr("val: "),
        )[0]

        if not resume:
            if not opt.noautoanchor:
                check_anchors(dataset, model=student_model,
                              thr=hyp["anchor_t"], imgsz=imgsz)
            student_model.half().float()

        callbacks.run("on_pretrain_routine_end", labels, names)

    # ── DDP mode ──────────────────────────────────────────────────────────────
    if cuda and RANK != -1:
        student_model = smart_DDP(student_model)

    # ── Model attributes ──────────────────────────────────────────────────────
    nl = de_parallel(student_model).model[-1].nl
    hyp["box"] *= 3 / nl
    hyp["cls"] *= nc / 80 * 3 / nl
    hyp["obj"] *= (imgsz / 640) ** 2 * 3 / nl
    hyp["label_smoothing"] = opt.label_smoothing
    student_model.nc = nc
    student_model.hyp = hyp
    student_model.class_weights = labels_to_class_weights(
        dataset.labels, nc).to(device) * nc
    student_model.names = names

    # ── Teacher model (EMA initialised from student, no gradients) ────────────
    teacher_model = deepcopy(de_parallel(student_model)).to(device)
    teacher_model.nc = nc
    teacher_model.hyp = hyp
    teacher_model.class_weights = student_model.class_weights
    teacher_model.names = names
    for param in teacher_model.parameters():
        param.requires_grad = False
    LOGGER.info(
        "Teacher model created as a deepcopy of the student (no gradients).")

    # ── Training loop setup ───────────────────────────────────────────────────
    t0 = time.time()
    nb = len(train_loader)
    nw = max(round(hyp["warmup_epochs"] * nb), 100)
    last_opt_step = -1
    maps = np.zeros(nc)
    results = (0, 0, 0, 0, 0, 0, 0)
    scheduler.last_epoch = start_epoch - 1
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    stopper, stop = EarlyStopping(patience=opt.patience), False
    compute_loss = ComputeLoss(student_model)

    # Consistency loss schedule
    consistency_warmup_epochs = opt.consistency_warmup  # no loss for first N epochs
    # ramp over M epochs after warmup
    consistency_rampup_length = opt.consistency_rampup

    callbacks.run("on_train_start")
    LOGGER.info(
        f"Image sizes {imgsz} train, {imgsz} val\n"
        f"Using {train_loader.num_workers * WORLD_SIZE} dataloader workers\n"
        f"Logging results to {colorstr('bold', save_dir)}\n"
        f"Starting Mean Teacher training for {epochs} epochs...\n"
        f"  alpha (EMA decay) = {alpha}\n"
        f"  consistency warmup epochs = {consistency_warmup_epochs}\n"
        f"  consistency rampup length = {consistency_rampup_length}\n"
        f"  max consistency weight    = {opt.weight_consistency_loss}"
    )

    for epoch in range(start_epoch, epochs):  # epoch ─────────────────────────
        callbacks.run("on_train_epoch_start")
        student_model.train()
        teacher_model.train()

        # Optional per-class image weighting (labeled set only)
        if opt.image_weights:
            cw = student_model.class_weights.cpu().numpy() * (1 - maps) ** 2 / nc
            iw = labels_to_image_weights(
                dataset.labels, nc=nc, class_weights=cw)
            dataset.indices = random.choices(
                range(dataset.n), weights=iw, k=dataset.n)

        # ── Consistency loss weight for this epoch ────────────────────────────
        epochs_since_warmup = max(0, epoch - consistency_warmup_epochs)
        weight_consistency = (
            opt.weight_consistency_loss
            * sigmoid_rampup(epochs_since_warmup, consistency_rampup_length)
            if epoch >= consistency_warmup_epochs
            else 0.0
        )

        mloss = torch.zeros(4, device=device)  # box, obj, cls, consistency
        if RANK != -1:
            train_loader.sampler.set_epoch(epoch)

        pbar = enumerate(train_loader)
        LOGGER.info(
            ("\n" + "%11s" * 8)
            % ("Epoch", "GPU_mem", "box_loss", "obj_loss", "cls_loss", "con_loss", "Instances", "Size")
        )
        if RANK in {-1, 0}:
            pbar = tqdm(pbar, total=nb, bar_format=TQDM_BAR_FORMAT)

        optimizer.zero_grad()
        target_iter = iter(cycle(unsupervised_loader))

        for i, (source_imgs, source_labels, paths, _) in pbar:  # batch ──────
            # Get one batch of unlabeled target images
            target_imgs, _, target_paths, _ = next(target_iter)

            callbacks.run("on_train_batch_start")
            ni = i + nb * epoch  # integrated batch index

            # ── Weak aug → teacher input; strong aug on top → student input ──
            imgs_teacher = add_weak_augmentation(
                target_imgs)          # [B,3,H,W] uint8→float
            # [B,3,H,W] same geometry + color jitter
            imgs_student = add_strong_augmentation(imgs_teacher)

            # Move to device and normalise to [0,1]
            source_imgs = source_imgs.to(
                device, non_blocking=True).float() / 255
            imgs_teacher = imgs_teacher.to(
                device, non_blocking=True).float() / 255
            imgs_student = imgs_student.to(
                device, non_blocking=True).float() / 255

            # ── Warmup ────────────────────────────────────────────────────────
            if ni <= nw:
                xi = [0, nw]
                accumulate = max(1, np.interp(
                    ni, xi, [1, nbs / batch_size]).round())
                for j, x in enumerate(optimizer.param_groups):
                    x["lr"] = np.interp(
                        ni, xi,
                        [hyp["warmup_bias_lr"] if j == 0 else 0.0,
                            x["initial_lr"] * lf(epoch)]
                    )
                    if "momentum" in x:
                        x["momentum"] = np.interp(
                            ni, xi, [hyp["warmup_momentum"], hyp["momentum"]])

            # ── Multi-scale ───────────────────────────────────────────────────
            if opt.multi_scale:
                sz = random.randrange(
                    int(imgsz * 0.5), int(imgsz * 1.5) + gs) // gs * gs
                sf = sz / max(source_imgs.shape[2:])
                if sf != 1:
                    ns = [math.ceil(x * sf / gs) *
                          gs for x in source_imgs.shape[2:]]
                    source_imgs = nn.functional.interpolate(
                        source_imgs, size=ns, mode="bilinear", align_corners=False)
                    imgs_teacher = nn.functional.interpolate(
                        imgs_teacher, size=ns, mode="bilinear", align_corners=False)
                    imgs_student = nn.functional.interpolate(
                        imgs_student, size=ns, mode="bilinear", align_corners=False)

            # ── Forward ───────────────────────────────────────────────────────
            with torch.cuda.amp.autocast(amp):
                # 1. Supervised loss on labeled source images
                student_pred_source = student_model(source_imgs)
                supervised_loss, supervised_loss_items = compute_loss(
                    student_pred_source, source_labels.to(device)
                )

                # 2. Consistency loss on unlabeled target images
                #    Student sees strongly-augmented view; Teacher sees weakly-augmented view.
                student_pred_target = student_model(
                    imgs_student)   # list of scale tensors
                with torch.no_grad():
                    teacher_pred_target = teacher_model(
                        imgs_teacher)  # no grad

                consistency_loss = torch.tensor(0.0, device=device)
                for s_feat, t_feat in zip(student_pred_target, teacher_pred_target):
                    consistency_loss += F.smooth_l1_loss(
                        s_feat, t_feat, reduction="mean")

                # Scale by batch size to match supervised_loss scaling convention
                consistency_loss = consistency_loss * source_imgs.shape[0]

                # Combined loss vector for logging (unscaled per image)
                combined_loss_items = torch.cat([
                    supervised_loss_items,
                    (consistency_loss.detach() /
                     source_imgs.shape[0]).unsqueeze(0),
                ])

                total_loss = supervised_loss + weight_consistency * consistency_loss

                if RANK != -1:
                    total_loss *= WORLD_SIZE
                if opt.quad:
                    total_loss *= 4.0

            # ── Backward ──────────────────────────────────────────────────────
            scaler.scale(total_loss).backward()

            # ── Optimize ──────────────────────────────────────────────────────
            if ni - last_opt_step >= accumulate:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    student_model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                if ema:
                    ema.update(student_model)
                last_opt_step = ni
                # EMA update of teacher from student
                update_teacher(student_model, teacher_model, alpha)

            # ── Logging ───────────────────────────────────────────────────────
            if RANK in {-1, 0}:
                mloss = (mloss * i + combined_loss_items) / (i + 1)
                mem = f"{torch.cuda.memory_reserved() / 1e9 if torch.cuda.is_available() else 0:.3g}G"
                pbar.set_description(
                    ("%11s" * 2 + "%11.4g" * 6)
                    % (
                        f"{epoch}/{epochs - 1}", mem,
                        *mloss,
                        source_labels.shape[0], source_imgs.shape[-1],
                    )
                )
                callbacks.run("on_train_batch_end", student_model,
                              ni, source_imgs, source_labels, paths, list(mloss))
                if callbacks.stop_training:
                    return
            # end batch ────────────────────────────────────────────────────────

        # ── Scheduler ─────────────────────────────────────────────────────────
        lr = [x["lr"] for x in optimizer.param_groups]
        scheduler.step()

        if RANK in {-1, 0}:
            callbacks.run("on_train_epoch_end", epoch=epoch)
            # Update student EMA attributes (for logging)
            ema.update_attr(student_model, include=[
                            "yaml", "nc", "hyp", "names", "stride", "class_weights"])
            final_epoch = (epoch + 1 == epochs) or stopper.possible_stop

            # ── Validate teacher ──────────────────────────────────────────────
            if not noval or final_epoch:
                results, maps, _ = validate.run(
                    data_dict,
                    batch_size=batch_size // WORLD_SIZE * 2,
                    imgsz=imgsz,
                    half=amp,
                    model=teacher_model,       # validate teacher
                    single_cls=single_cls,
                    dataloader=val_loader,
                    save_dir=save_dir,
                    plots=False,
                    callbacks=callbacks,
                    compute_loss=compute_loss,
                )

            # ── Update best mAP ───────────────────────────────────────────────
            fi = fitness(np.array(results).reshape(1, -1))
            stop = stopper(epoch=epoch, fitness=fi)
            if fi > best_fitness:
                best_fitness = fi
            # Pass only the 3 supervised losses (box, obj, cls) to the logger;
            # the 4th slot (consistency) is tracked in the progress bar only.
            # The stock logger's self.keys has exactly 13 entries: 3 train + 4 metrics + 3 val + 3 lr.
            log_vals = list(mloss[:3]) + list(results) + lr
            callbacks.run("on_fit_epoch_end", log_vals,
                          epoch, best_fitness, fi)

            # ── Save checkpoint ───────────────────────────────────────────────
            if (not nosave) or (final_epoch and not evolve):
                ckpt = {
                    "epoch": epoch,
                    "best_fitness": best_fitness,
                    # save teacher
                    "model": deepcopy(de_parallel(teacher_model)).half(),
                    "student": deepcopy(de_parallel(student_model)).half(),
                    "ema": deepcopy(ema.ema).half(),
                    "updates": ema.updates,
                    "optimizer": optimizer.state_dict(),
                    "opt": vars(opt),
                    "git": GIT_INFO,
                    "date": datetime.now().isoformat(),
                }
                torch.save(ckpt, last)
                if best_fitness == fi:
                    torch.save(ckpt, best)
                if opt.save_period > 0 and epoch % opt.save_period == 0:
                    torch.save(ckpt, w / f"epoch{epoch}.pt")
                del ckpt
                callbacks.run("on_model_save", last, epoch,
                              final_epoch, best_fitness, fi)

        # ── Early stopping ────────────────────────────────────────────────────
        if RANK != -1:
            broadcast_list = [stop if RANK == 0 else None]
            dist.broadcast_object_list(broadcast_list, 0)
            if RANK != 0:
                stop = broadcast_list[0]
        if stop:
            break
        # end epoch ────────────────────────────────────────────────────────────

    # end training ─────────────────────────────────────────────────────────────
    if RANK in {-1, 0}:
        LOGGER.info(
            f"\n{epoch - start_epoch + 1} epochs completed in {(time.time() - t0) / 3600:.3f} hours.")
        for f in last, best:
            if f.exists():
                strip_optimizer(f)
                if f is best:
                    LOGGER.info(f"\nValidating {f}...")
                    results, _, _ = validate.run(
                        data_dict,
                        batch_size=batch_size // WORLD_SIZE * 2,
                        imgsz=imgsz,
                        model=attempt_load(f, device).half(),
                        iou_thres=0.65 if is_coco else 0.60,
                        single_cls=single_cls,
                        dataloader=val_loader,
                        save_dir=save_dir,
                        save_json=is_coco,
                        verbose=True,
                        plots=plots,
                        callbacks=callbacks,
                        compute_loss=compute_loss,
                    )
                    if is_coco:
                        callbacks.run("on_fit_epoch_end", list(
                            mloss[:3]) + list(results) + lr, epoch, best_fitness, fi)

        callbacks.run("on_train_end", last, best, epoch, results)

    torch.cuda.empty_cache()
    return results


def parse_opt(known=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=ROOT /
                        "yolov5s.pt", help="initial weights path")
    parser.add_argument("--cfg", type=str, default="", help="model.yaml path")
    parser.add_argument("--data", type=str, default=ROOT /
                        "data/coco128.yaml", help="dataset.yaml path")
    parser.add_argument("--hyp", type=str, default=ROOT /
                        "data/hyps/hyp.scratch-low.yaml", help="hyperparameters path")
    parser.add_argument("--epochs", type=int, default=100,
                        help="total training epochs")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="total batch size for all GPUs, -1 for autobatch")
    parser.add_argument("--imgsz", "--img", "--img-size", type=int,
                        default=640, help="train, val image size (pixels)")
    parser.add_argument("--rect", action="store_true",
                        help="rectangular training")
    parser.add_argument("--resume", nargs="?", const=True,
                        default=False, help="resume most recent training")
    parser.add_argument("--nosave", action="store_true",
                        help="only save final checkpoint")
    parser.add_argument("--noval", action="store_true",
                        help="only validate final epoch")
    parser.add_argument("--noautoanchor", action="store_true",
                        help="disable AutoAnchor")
    parser.add_argument("--noplots", action="store_true",
                        help="save no plot files")
    parser.add_argument("--evolve", type=int, nargs="?", const=300,
                        help="evolve hyperparameters for x generations")
    parser.add_argument("--evolve_population", type=str, default=ROOT /
                        "data/hyps", help="location for loading population")
    parser.add_argument("--resume_evolve", type=str, default=None,
                        help="resume evolve from last generation")
    parser.add_argument("--bucket", type=str, default="", help="gsutil bucket")
    parser.add_argument("--cache", type=str, nargs="?",
                        const="ram", help="image --cache ram/disk")
    parser.add_argument("--image-weights", action="store_true",
                        help="use weighted image selection for training")
    parser.add_argument("--device", default="",
                        help="cuda device, i.e. 0 or 0,1,2,3 or cpu")
    parser.add_argument("--multi-scale", action="store_true",
                        help="vary img-size +/- 50%%")
    parser.add_argument("--single-cls", action="store_true",
                        help="train multi-class data as single-class")
    parser.add_argument("--optimizer", type=str,
                        choices=["SGD", "Adam", "AdamW"], default="SGD", help="optimizer")
    parser.add_argument("--sync-bn", action="store_true",
                        help="use SyncBatchNorm, only available in DDP mode")
    parser.add_argument("--workers", type=int, default=8,
                        help="max dataloader workers (per RANK in DDP mode)")
    parser.add_argument("--project", default=ROOT /
                        "runs/train", help="save to project/name")
    parser.add_argument("--name", default="exp", help="save to project/name")
    parser.add_argument("--exist-ok", action="store_true",
                        help="existing project/name ok, do not increment")
    parser.add_argument("--quad", action="store_true", help="quad dataloader")
    parser.add_argument("--cos-lr", action="store_true",
                        help="cosine LR scheduler")
    parser.add_argument("--label-smoothing", type=float,
                        default=0.0, help="Label smoothing epsilon")
    parser.add_argument("--patience", type=int, default=100,
                        help="EarlyStopping patience (epochs without improvement)")
    parser.add_argument("--freeze", nargs="+", type=int,
                        default=[0], help="Freeze layers: backbone=10, first3=0 1 2")
    parser.add_argument("--save-period", type=int, default=-1,
                        help="Save checkpoint every x epochs (disabled if < 1)")
    parser.add_argument("--seed", type=int, default=0,
                        help="Global training seed")
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="Automatic DDP Multi-GPU argument, do not modify")

    # Mean Teacher specific arguments
    parser.add_argument(
        "--weight-consistency-loss", type=float, default=1.0,
        help="Maximum weight for the consistency loss term"
    )
    parser.add_argument(
        "--consistency-warmup", type=int, default=15,
        help="Number of epochs before consistency loss is activated (default: 15)"
    )
    parser.add_argument(
        "--consistency-rampup", type=int, default=10,
        help="Number of epochs to ramp up consistency loss weight via sigmoid after warmup (default: 20)"
    )
    parser.add_argument(
        "--ema-alpha", type=float, default=0.99,
        help="EMA decay for teacher model update (default: 0.99)"
    )

    # Logger arguments
    parser.add_argument("--entity", default=None, help="Entity")
    parser.add_argument("--upload_dataset", nargs="?", const=True,
                        default=False, help='Upload data, "val" option')
    parser.add_argument("--bbox_interval", type=int, default=-1,
                        help="Set bounding-box image logging interval")
    parser.add_argument("--artifact_alias", type=str,
                        default="latest", help="Version of dataset artifact to use")

    # NDJSON logging
    parser.add_argument("--ndjson-console",
                        action="store_true", help="Log ndjson to console")
    parser.add_argument("--ndjson-file", action="store_true",
                        help="Log ndjson to file")

    return parser.parse_known_args()[0] if known else parser.parse_args()


def main(opt, callbacks=Callbacks()):
    if RANK in {-1, 0}:
        print_args(vars(opt))
        check_git_status()
        check_requirements(ROOT / "requirements.txt")

    # Resume
    if opt.resume and not check_comet_resume(opt) and not opt.evolve:
        last = Path(check_file(opt.resume) if isinstance(
            opt.resume, str) else get_latest_run())
        opt_yaml = last.parent.parent / "opt.yaml"
        opt_data = opt.data
        if opt_yaml.is_file():
            with open(opt_yaml, errors="ignore") as f:
                d = yaml.safe_load(f)
        else:
            d = torch.load(last, map_location="cpu")["opt"]
        opt = argparse.Namespace(**d)
        opt.cfg, opt.weights, opt.resume = "", str(last), True
        if is_url(opt_data):
            opt.data = check_file(opt_data)
    else:
        opt.data, opt.cfg, opt.hyp, opt.weights, opt.project = (
            check_file(opt.data),
            check_yaml(opt.cfg),
            check_yaml(opt.hyp),
            str(opt.weights),
            str(opt.project),
        )
        assert len(opt.cfg) or len(
            opt.weights), "either --cfg or --weights must be specified"
        if opt.evolve:
            if opt.project == str(ROOT / "runs/train"):
                opt.project = str(ROOT / "runs/evolve")
            opt.exist_ok, opt.resume = opt.resume, False
        if opt.name == "cfg":
            opt.name = Path(opt.cfg).stem
        opt.save_dir = str(increment_path(
            Path(opt.project) / opt.name, exist_ok=opt.exist_ok))

    # DDP mode
    device = select_device(opt.device, batch_size=opt.batch_size)
    if LOCAL_RANK != -1:
        msg = "is not compatible with YOLOv5 Multi-GPU DDP training"
        assert not opt.image_weights, f"--image-weights {msg}"
        assert not opt.evolve, f"--evolve {msg}"
        assert opt.batch_size != - \
            1, f"AutoBatch with --batch-size -1 {msg}, please pass a valid --batch-size"
        assert opt.batch_size % WORLD_SIZE == 0, f"--batch-size {opt.batch_size} must be multiple of WORLD_SIZE"
        assert torch.cuda.device_count() > LOCAL_RANK, "insufficient CUDA devices for DDP command"
        torch.cuda.set_device(LOCAL_RANK)
        device = torch.device("cuda", LOCAL_RANK)
        dist.init_process_group(
            backend="nccl" if dist.is_nccl_available() else "gloo",
            timeout=timedelta(seconds=10800),
        )

    # Train
    if not opt.evolve:
        train(opt.hyp, opt, device, callbacks)


def run(**kwargs):
    """Usage: import train_mean_teacher; train_mean_teacher.run(data='my.yaml', weights='yolov5s.pt')"""
    opt = parse_opt(True)
    for k, v in kwargs.items():
        setattr(opt, k, v)
    main(opt)
    return opt


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)
