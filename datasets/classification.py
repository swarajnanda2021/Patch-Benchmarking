import os
from pathlib import Path

from benchmarking.datasets.base import BaseClassificationDataset


class MHISTDataset(BaseClassificationDataset):
    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir: Path to dataset
            split: 'train', 'test', or 'all' (combines all splits)
            transform: Image transformations
        """
        super().__init__(root_dir, split, transform)

    def _load_dataset(self):
        # Determine which splits to load
        if self.split == 'all':
            # Look for all possible split directories
            split_dirs = []
            for possible_split in ['Training', 'Test', 'Validation', 'train', 'test', 'val']:
                split_path = self.root_dir / possible_split
                if split_path.exists():
                    split_dirs.append(split_path)
            if not split_dirs:  # If no split directories, assume flat structure
                split_dirs = [self.root_dir]
        else:
            # Map split names to directory names
            split_map = {
                'train': 'Training',
                'test': 'Test'
            }
            actual_split = split_map.get(self.split, self.split)
            split_path = self.root_dir / actual_split
            if split_path.exists():
                split_dirs = [split_path]
            else:
                split_dirs = []

        if not split_dirs:
            print(f"Warning: No valid split directories found for {self.split}")
            return

        # Get all classes from the first split directory
        classes = sorted([d for d in os.listdir(split_dirs[0])
                         if os.path.isdir(os.path.join(split_dirs[0], d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

        # Load samples from all split directories
        for split_dir in split_dirs:
            for class_name in classes:
                class_dir = split_dir / class_name
                if not class_dir.exists():
                    continue

                class_idx = self.class_to_idx[class_name]

                for img_name in os.listdir(class_dir):
                    if img_name.endswith('.png'):
                        img_path = class_dir / img_name
                        self.samples.append((str(img_path), class_idx))
                        self.targets.append(class_idx)

        print(f"Loaded {len(self.samples)} samples from MHIST dataset (split: {self.split})")


class CRCDataset(BaseClassificationDataset):
    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir: Path to dataset
            split: 'train', 'test', or 'all' (combines all splits)
            transform: Image transformations
        """
        super().__init__(root_dir, split, transform)

    def _load_dataset(self):
        # Determine which splits to load
        if self.split == 'all':
            # Look for all possible split directories
            split_dirs = []
            for possible_split in ['Training', 'Test', 'Validation', 'train', 'test', 'val']:
                split_path = self.root_dir / possible_split
                if split_path.exists():
                    split_dirs.append(split_path)
            if not split_dirs:  # If no split directories, assume flat structure
                split_dirs = [self.root_dir]
        else:
            # Map split names to directory names
            split_map = {
                'train': 'Training',
                'test': 'Test'
            }
            actual_split = split_map.get(self.split, self.split)
            split_path = self.root_dir / actual_split
            if split_path.exists():
                split_dirs = [split_path]
            else:
                split_dirs = []

        if not split_dirs:
            print(f"Warning: No valid split directories found for {self.split}")
            return

        # Get all classes from the first split directory
        classes = sorted([d for d in os.listdir(split_dirs[0])
                         if os.path.isdir(os.path.join(split_dirs[0], d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

        # Load samples from all split directories
        for split_dir in split_dirs:
            for class_name in classes:
                class_dir = split_dir / class_name
                if not class_dir.exists():
                    continue

                class_idx = self.class_to_idx[class_name]

                for img_name in os.listdir(class_dir):
                    if img_name.endswith(('.png', '.jpg')):
                        img_path = class_dir / img_name
                        self.samples.append((str(img_path), class_idx))
                        self.targets.append(class_idx)

        print(f"Loaded {len(self.samples)} samples from CRC dataset (split: {self.split})")


class PCamDataset(BaseClassificationDataset):
    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir: Path to dataset
            split: 'train', 'test', or 'all' (combines all splits)
            transform: Image transformations
        """
        super().__init__(root_dir, split, transform)

    def _load_dataset(self):
        # Determine which splits to load
        if self.split == 'all':
            # Look for all possible split directories
            split_dirs = []
            for possible_split in ['Training', 'Test', 'Validation', 'train', 'test', 'val']:
                split_path = self.root_dir / possible_split
                if split_path.exists():
                    split_dirs.append(split_path)
            if not split_dirs:  # If no split directories, assume flat structure
                split_dirs = [self.root_dir]
        else:
            # Map split names to directory names
            split_map = {
                'train': 'Training',
                'test': 'Test'
            }
            actual_split = split_map.get(self.split, self.split)
            split_path = self.root_dir / actual_split
            if split_path.exists():
                split_dirs = [split_path]
            else:
                split_dirs = []

        if not split_dirs:
            print(f"Warning: No valid split directories found for {self.split}")
            return

        # Get all classes from the first split directory
        classes = sorted([d for d in os.listdir(split_dirs[0])
                         if os.path.isdir(os.path.join(split_dirs[0], d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

        # Load samples from all split directories
        for split_dir in split_dirs:
            for class_name in classes:
                class_dir = split_dir / class_name
                if not class_dir.exists():
                    continue

                class_idx = self.class_to_idx[class_name]

                for img_name in os.listdir(class_dir):
                    if img_name.endswith(('.png', '.jpg')):
                        img_path = class_dir / img_name
                        self.samples.append((str(img_path), class_idx))
                        self.targets.append(class_idx)

        print(f"Loaded {len(self.samples)} samples from PCam dataset (split: {self.split})")


class BRACSDataset(BaseClassificationDataset):
    """BRACS dataset with train/test/val splits."""
    def __init__(self, root_dir, split='all', transform=None):
        """
        Args:
            root_dir: Path to BRACS dataset
            split: 'train', 'test', 'val', or 'all' (combines all splits)
            transform: Image transformations
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.samples = []
        self.targets = []
        self.class_to_idx = {}

        # Load dataset
        self._load_dataset()

    def _load_dataset(self):
        # Define class mapping (0-6 folders)
        self.class_to_idx = {str(i): i for i in range(7)}

        # Determine which splits to load
        if self.split == 'all':
            splits_to_load = ['train', 'test', 'val']
        else:
            splits_to_load = [self.split]

        # Load from each split
        for split_name in splits_to_load:
            split_dir = self.root_dir / split_name
            if not split_dir.exists():
                print(f"Warning: Split directory {split_dir} does not exist")
                continue

            # Load each class
            for class_idx in range(7):
                class_dir = split_dir / str(class_idx)
                if not class_dir.exists():
                    continue

                for img_name in os.listdir(class_dir):
                    if img_name.endswith(('.png', '.jpg', '.jpeg')):
                        img_path = class_dir / img_name
                        self.samples.append((str(img_path), class_idx))
                        self.targets.append(class_idx)

        print(f"Loaded {len(self.samples)} samples from BRACS dataset (split: {self.split})")


class MiDOGDataset(BaseClassificationDataset):
    """MiDOG++ classification dataset with train/test splits."""
    def __init__(self, root_dir, split='all', transform=None):
        """
        Args:
            root_dir: Path to MiDOG++ classification dataset
            split: 'train', 'test', or 'all' (combines all splits)
            transform: Image transformations
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.samples = []
        self.targets = []
        self.class_to_idx = {}

        # Load dataset
        self._load_dataset()

    def _load_dataset(self):
        # Define class mapping
        self.class_to_idx = {'hard_negative': 0, 'mitosis': 1}

        # Determine which splits to load
        if self.split == 'all':
            splits_to_load = ['train', 'test']
        else:
            splits_to_load = [self.split]

        # Load from each split
        for split_name in splits_to_load:
            split_dir = self.root_dir / split_name
            if not split_dir.exists():
                print(f"Warning: Split directory {split_dir} does not exist")
                continue

            # Load each class
            for class_name, class_idx in self.class_to_idx.items():
                class_dir = split_dir / class_name
                if not class_dir.exists():
                    continue

                for img_name in os.listdir(class_dir):
                    if img_name.endswith(('.png', '.jpg', '.jpeg')):
                        img_path = class_dir / img_name
                        self.samples.append((str(img_path), class_idx))
                        self.targets.append(class_idx)

        print(f"Loaded {len(self.samples)} samples from MiDOG++ dataset (split: {self.split})")
