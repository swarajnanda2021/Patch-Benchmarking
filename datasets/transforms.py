import torch
import numpy as np
from torchvision import transforms
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


# Implementation for segmentation datasets
class SynchronizedTransform:
    def __init__(self, transform_settings: dict, input_shape: int = 96):
        self.transform_settings = transform_settings
        self.input_shape = input_shape
        self.mean = self.transform_settings["normalize"]["mean"]
        self.std = self.transform_settings["normalize"]["std"]
        self.train_spatial_transforms, self.train_image_transforms = self.get_train_transforms()
        self.normalize = transforms.Normalize(mean=self.mean, std=self.std)
        self.val_transforms = self.get_val_transforms()

    def get_train_transforms(self):
        spatial_transforms = [
            A.RandomRotate90(p=self.transform_settings.get("RandomRotate90", {}).get("p", 0)),
            A.HorizontalFlip(p=self.transform_settings.get("HorizontalFlip", {}).get("p", 0)),
            A.VerticalFlip(p=self.transform_settings.get("VerticalFlip", {}).get("p", 0)),
        ]

        image_transforms = [
            A.Downscale(
                scale_min=self.transform_settings.get("Downscale", {}).get("scale", 0.5),
                scale_max=self.transform_settings.get("Downscale", {}).get("scale", 0.5),
                p=self.transform_settings.get("Downscale", {}).get("p", 0)
            ),
            A.Blur(blur_limit=self.transform_settings.get("Blur", {}).get("blur_limit", 7),
                  p=self.transform_settings.get("Blur", {}).get("p", 0)),
            A.ColorJitter(
                brightness=self.transform_settings.get("ColorJitter", {}).get("scale_setting", 0.25),
                contrast=self.transform_settings.get("ColorJitter", {}).get("scale_setting", 0.25),
                saturation=self.transform_settings.get("ColorJitter", {}).get("scale_color", 0.1),
                hue=self.transform_settings.get("ColorJitter", {}).get("scale_color", 0.05),
                p=self.transform_settings.get("ColorJitter", {}).get("p", 0)
            ),
            ToTensorV2()
        ]

        return A.Compose(spatial_transforms), A.Compose(image_transforms)

    def get_val_transforms(self):
        return A.Compose([
            ToTensorV2()
        ])

    def _ensure_range_0_to_1(self, image):
        if isinstance(image, np.ndarray):
            if image.dtype == np.uint8:
                return image.astype(np.float32) / 255.0
            elif image.dtype == np.float32 or image.dtype == np.float64:
                return np.clip(image, 0, 1)
        elif isinstance(image, torch.Tensor):
            if image.dtype == torch.uint8:
                return image.float() / 255.0
            elif image.dtype == torch.float32 or image.dtype == torch.float64:
                return torch.clamp(image, 0, 1)
        return image

    def __call__(self, image, mask, is_training=True):
        if is_training:
            combined = np.concatenate([image, mask], axis=2)
            transformed_combined = self.train_spatial_transforms(image=combined)["image"]
            # Apply spatial transforms
            image = transformed_combined[:, :, :3]
            mask = transformed_combined[:, :, 3:4]
            # Apply
            image = self.train_image_transforms(image=image)["image"]
        else:
            image = self.val_transforms(image=image)["image"]
            mask = mask

        image = self._ensure_range_0_to_1(image)
        image = self.normalize(image)

        return image, mask

class DinoTransforms(object):
    """Enhanced transformations for DINO with support for multiple augmentations per type."""
    def __init__(
        self,
        local_size=96,
        global_size=224,
        local_crop_scale=(0.05, 0.4),
        global_crop_scale=(0.4, 1.0),
        n_local_crops=1,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        augmentations_per_type=1,  # New parameter to control augmentations per type
    ):
        self.n_local_crops = n_local_crops
        self.global_size = global_size
        self.local_size = local_size
        self.local_crop_scale = local_crop_scale
        self.global_crop_scale = global_crop_scale
        self.mean = mean
        self.std = std
        self.augmentations_per_type = augmentations_per_type

        # Basic transforms
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Compose([
            self.to_tensor,
            transforms.Normalize(mean=mean, std=std),
        ])

        # DINO color augmentation
        self.flip_and_color_jitter = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                p=0.8
            ),
            transforms.RandomGrayscale(p=0.01),
        ])

        # Global view 1 - repeated for augmentations_per_type
        self.global_1 = transforms.Compose([
            transforms.Resize((global_size, global_size), interpolation=Image.BICUBIC),
            transforms.RandomResizedCrop(size=global_size, scale=global_crop_scale, interpolation=Image.BICUBIC),
            self.flip_and_color_jitter,
            transforms.GaussianBlur(3, (0.1, 0.15)),
            self.to_tensor,
            transforms.Normalize(mean=mean, std=std),
        ])

        # Global view 2 - repeated for augmentations_per_type
        self.global_2 = transforms.Compose([
            transforms.Resize((global_size, global_size), interpolation=Image.BICUBIC),
            transforms.RandomResizedCrop(size=global_size, scale=global_crop_scale, interpolation=Image.BICUBIC),
            self.flip_and_color_jitter,
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.15)),
            transforms.RandomSolarize(threshold=64, p=0.5),
            self.to_tensor,
            transforms.Normalize(mean=mean, std=std),
        ])

        # Local crops - repeated for augmentations_per_type
        self.local = transforms.Compose([
            transforms.Resize((global_size, global_size), interpolation=Image.BICUBIC),
            transforms.RandomResizedCrop(size=local_size, scale=local_crop_scale, interpolation=Image.BICUBIC),
            self.flip_and_color_jitter,
            transforms.GaussianBlur(3, (0.1, 0.15)),
            self.to_tensor,
            transforms.Normalize(mean=mean, std=std),
        ])

    def __call__(self, x):
        """Generate multiple augmentations for each type."""
        crops = []

        # Generate augmentations_per_type for global_1
        for _ in range(self.augmentations_per_type):
            crops.append(self.global_1(x))

        # Generate augmentations_per_type for global_2
        for _ in range(self.augmentations_per_type):
            crops.append(self.global_2(x))

        # Generate augmentations_per_type for local views
        for _ in range(self.augmentations_per_type * self.n_local_crops):
            crops.append(self.local(x))

        return crops
