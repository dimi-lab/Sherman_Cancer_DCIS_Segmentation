import albumentations as A
from albumentations.core.transforms_interface import DualTransform
from albumentations.pytorch import ToTensorV2
import numpy as np
import random

class SynchronizedAugmentation:
    def __init__(self):
        # Define augmentation pipeline
        self.transform = A.Compose([
            A.HorizontalFlip(p=0.5),  # Horizontal flip
            A.VerticalFlip(p=0.5),    # Vertical flip
            A.RandomRotate90(p=0.5),  # Random 90-degree rotation
            A.RandomBrightnessContrast(p=0.2),  # Adjust brightness/contrast
            A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5),  # Scale, rotate, shift
            ToTensorV2()  # Convert to tensor
        ])

    def __call__(self, high_res_image, low_res_image, high_res_mask, low_res_mask):
        # Create a random seed to ensure all transformations are synchronized
        seed = random.randint(0, 10000)

        # Apply transformation to high-res image and mask
        random.seed(seed)
        np.random.seed(seed)
        augmented_high_res = self.transform(image=high_res_image, mask=high_res_mask)

        # Apply the same transformation to low-res image and mask
        random.seed(seed)
        np.random.seed(seed)
        augmented_low_res = self.transform(image=low_res_image, mask=low_res_mask)

        return (
            augmented_high_res['image'], augmented_low_res['image'],
            augmented_high_res['mask'], augmented_low_res['mask']
        )

# Example usage
if __name__ == "__main__":
    from PIL import Image

    # Load sample data
    high_res_image = np.array(Image.open("path/to/high_res_image.png"))
    low_res_image = np.array(Image.open("path/to/low_res_image.png"))
    high_res_mask = np.array(Image.open("path/to/high_res_mask.png"))
    low_res_mask = np.array(Image.open("path/to/low_res_mask.png"))

    # Initialize augmentation
    augmenter = SynchronizedAugmentation()

    # Apply augmentation
    high_res_img_aug, low_res_img_aug, high_res_mask_aug, low_res_mask_aug = augmenter(
        high_res_image, low_res_image, high_res_mask, low_res_mask
    )

    # Convert to PIL for visualization
    high_res_img_aug = Image.fromarray(high_res_img_aug.permute(1, 2, 0).numpy().astype('uint8'))
    high_res_img_aug.show()
