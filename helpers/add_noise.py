import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch
import numpy as np

# ==========================================
# 1. Define The Pipelines
# ==========================================

# SHARED / TEACHER (Weak Augmentation)
# Goal: Geometric changes only.
aug_geometric = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.15, rotate_limit=15, p=0.75),
])

# STUDENT ONLY (Strong Augmentation)
# Goal: Appearance changes (Color & Pixel Distortion).
# Applied on top of the teacher's geometric transform to keep the same crop/flip.
aug_pixel_distortion = A.Compose([
    A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=0.8),
    A.OneOf([
        A.GaussianBlur(blur_limit=(3, 7), p=1.0),
        A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
    ], p=0.5),
])

# Helper to convert back to Tensor at the very end
to_tensor = ToTensorV2()

# ==========================================
# 2. Define The Functions
# ==========================================


def add_random_noise(imgs, std=10.0):
    """Add random Gaussian noise to a uint8 image tensor (CPU)."""
    noise = torch.randn_like(imgs.float()) * std
    noisy = imgs.float() + noise
    return noisy.clamp(0, 255).to(imgs.dtype)


def add_weak_augmentation(batch_imgs: torch.Tensor) -> torch.Tensor:
    """
    Applies WEAK (Geometric) augmentation to a batch of images.
    Input:  [B, 3, H, W] uint8 or float tensor (0-255)
    Output: [B, 3, H, W] float32 tensor (0-255)
    """
    imgs = batch_imgs.detach().cpu()
    if imgs.dtype != torch.uint8:
        imgs = imgs.to(torch.uint8)

    out_tensors = []
    for img in imgs:
        img_np = img.permute(1, 2, 0).numpy()  # [H, W, 3]
        augmented = aug_geometric(image=img_np)['image']
        out_tensors.append(to_tensor(image=augmented)['image'])

    return torch.stack(out_tensors, dim=0).float()


def add_strong_augmentation(teacher_batch_imgs: torch.Tensor) -> torch.Tensor:
    """
    Applies STRONG (Pixel/Color) augmentation on top of already-geom-augmented images.
    Expects the output of add_weak_augmentation as input, so that student and teacher
    share the same geometric transformation.
    Input:  [B, 3, H, W] float32 tensor (0-255)
    Output: [B, 3, H, W] float32 tensor (0-255)
    """
    imgs = teacher_batch_imgs.detach().cpu()
    if imgs.dtype != torch.uint8:
        imgs = imgs.to(torch.uint8)

    out_tensors = []
    for img in imgs:
        img_np = img.permute(1, 2, 0).numpy()  # [H, W, 3]
        augmented = aug_pixel_distortion(image=img_np)['image']
        out_tensors.append(to_tensor(image=augmented)['image'])

    return torch.stack(out_tensors, dim=0).float()
