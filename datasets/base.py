import os
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image


# Base dataset class for classification
class BaseClassificationDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        """
        Base classification dataset.

        Args:
            root_dir: Path to dataset
            split: 'train', 'test', 'val', or 'all' (combines available splits)
            transform: Image transformations
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.samples = []
        self.targets = []
        self.class_to_idx = {}

        # Populate samples and targets
        self._load_dataset()

    def _get_available_splits(self):
        """Determine which splits are available in the dataset."""
        possible_splits = {
            'train': ['Training', 'train'],
            'test': ['Test', 'test'],
            'val': ['Validation', 'validation', 'val']
        }

        available_splits = []
        for split_name, folders in possible_splits.items():
            for folder in folders:
                if (self.root_dir / folder).exists():
                    available_splits.append((split_name, folder))
                    break

        return available_splits

    def _load_dataset(self):
        """
        Load dataset - to be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement _load_dataset()")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, target = self.samples[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, target

# Base dataset for segmentation
class BaseSegmentationDataset(Dataset):
    def __init__(self, root_dir, split='train', magnification='40x', transform=None):
        """
        Base segmentation dataset.

        Args:
            root_dir: Path to dataset
            split: 'train' or 'test'
            magnification: Resolution ('20x' or '40x')
            transform: Image transformations
        """
        self.root_dir = Path(root_dir)
        self.split = split if split == 'train' else 'test'
        self.transform = transform
        self.magnification = magnification
        self._load_dataset()

    def _load_dataset(self):
        """
        Load dataset - to be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement _load_dataset()")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Get an item - to be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement __getitem__()")
