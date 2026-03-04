from pathlib import Path

import torchvision.transforms.functional as TF

from utils.general import LOGGER


def save_mixed_images(mixed_source_imgs, mixed_target_imgs, save_dir, epoch, batch_idx):
    """
    Save individual images from mixed_source_imgs and mixed_target_imgs
    Args:
        mixed_source_imgs: mixed source images [B, C, H, W] (normalized 0-1)
        mixed_target_imgs: mixed target images [B, C, H, W] (normalized 0-1)
        save_dir: directory to save images
        epoch: current epoch number
        batch_idx: current batch index
    """
    # Create directory if it doesn't exist
    epoch_dir = Path(save_dir) / f'epoch_{epoch}' / f'batch_{batch_idx}'
    epoch_dir.mkdir(parents=True, exist_ok=True)

    # Save mixed source images
    for i, img_tensor in enumerate(mixed_source_imgs):
        # Clamp to [0, 1] and convert to PIL
        img_pil = TF.to_pil_image(img_tensor.cpu().clamp(0, 1))
        save_path = epoch_dir / f'source{i+1}.png'
        img_pil.save(save_path)

    # Save mixed target images
    for i, img_tensor in enumerate(mixed_target_imgs):
        # Clamp to [0, 1] and convert to PIL
        img_pil = TF.to_pil_image(img_tensor.cpu().clamp(0, 1))
        save_path = epoch_dir / f'target{i+1}.png'
        img_pil.save(save_path)

    LOGGER.info(
        f'Saved {len(mixed_source_imgs)} source and {len(mixed_target_imgs)} target images to {epoch_dir}')
