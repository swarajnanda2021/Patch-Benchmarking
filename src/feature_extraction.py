import os
import gc
import random
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from torchvision import transforms

from benchmarking.datasets.transforms import DinoTransforms


class FeatureExtractor:
    """
    Extracts features from images using a backbone model.
    """
    def __init__(self, backbone, device, feature_dim=1024):
        self.backbone = backbone
        self.backbone.eval()
        self.device = device
        self.feature_dim = feature_dim

    @torch.no_grad()
    def extract_features(self, images):
        """Extract features from a batch of images."""
        if isinstance(images, list):
            images = torch.stack(images)

        images = images.to(self.device)
        features = self.backbone(images)
        return features

    @torch.no_grad()
    def extract_multi_scale_features(self, images):
        """Extract intermediate features at multiple scales."""
        if isinstance(images, list):
            images = torch.stack(images)

        images = images.to(self.device)
        features = self.backbone.get_intermediate_layers(images)
        return features



class AugmentationDataset(torch.utils.data.Dataset):
    """Dataset that applies multiple augmentations to each image for representation metrics."""
    def __init__(
        self,
        dataset,
        augmentations_per_image,
        global_size,
        local_size,
        n_local_crops,
        global_crop_scale,
        local_crop_scale,
        mean,
        std
    ):
        self.dataset = dataset
        self.augmentations_per_image = augmentations_per_image

        # Calculate augmentations per type to get total augmentations_per_image
        types_count = 2 + n_local_crops  # global_1, global_2, and n_local_crops
        augmentations_per_type = max(1, augmentations_per_image // types_count)

        self.transforms = DinoTransforms(
            local_size=local_size,
            global_size=global_size,
            local_crop_scale=local_crop_scale,
            global_crop_scale=global_crop_scale,
            n_local_crops=n_local_crops,
            mean=mean,
            std=std,
            augmentations_per_type=augmentations_per_type,
        )

        total_augs = augmentations_per_type * (2 + n_local_crops)
        print(f"Generating {total_augs} augmentations per image")
        print(f"- {augmentations_per_type} variations of global_1")
        print(f"- {augmentations_per_type} variations of global_2")
        print(f"- {augmentations_per_type} variations of each of the {n_local_crops} local crops")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, labels = self.dataset[idx]
        if isinstance(image, torch.Tensor):
            # Convert tensor to PIL Image if needed
            image = transforms.ToPILImage()(image)

        # Get all augmentations for this image
        augmentations = self.transforms(image)

        # Debug print to verify we're getting multiple augmentations
        if idx == 0:  # Only for the first image
            print(f"DEBUG: Generated {len(augmentations)} augmentations for image {idx}")

        return augmentations,labels

def extract_dataset_features(
    backbone,
    dataset,
    batch_size,
    num_workers,
    device,
    save_path=None,
    desc="Extracting features",
    large_dataset_threshold=10000  # Parameter to detect large datasets
):
    """
    Extract features from a dataset using the backbone model.
    For large datasets, save features locally to avoid OOM by using chunked processing.
    """
    # Skip if features already exist
    if save_path and os.path.exists(save_path):
        print(f"Features already exist at {save_path}, skipping extraction")
        # Load features from file
        data = torch.load(save_path)
        return data['features'], data['labels']

    # Create DataLoader
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    extractor = FeatureExtractor(backbone, device)

    # Determine if this is a large dataset that needs special handling
    is_large_dataset = len(dataset) > large_dataset_threshold

    # For large datasets, create temp directory for feature chunks
    if is_large_dataset:
        temp_dir = os.path.join(os.path.dirname(save_path) if save_path else '.', 'temp_features')
        os.makedirs(temp_dir, exist_ok=True)

        # Keep track of all saved chunk files
        chunk_files = []

        all_features = []
        all_labels = []
        chunk_counter = 0
    else:
        # For smaller datasets, store in memory
        features = []
        labels = []

    # Use progress bar for tracking
    progress_bar = tqdm(total=len(loader), desc=desc)

    # Extract features
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(loader):
            batch_features = extractor.extract_features(images)

            if is_large_dataset:
                # For large datasets, append to list and periodically save to disk
                all_features.append(batch_features.cpu())
                all_labels.append(targets)

                # Save to disk every 100 batches to avoid OOM
                if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == len(loader):
                    chunk_counter += 1
                    temp_features_file = os.path.join(temp_dir, f'features_chunk_{chunk_counter}.pt')
                    temp_labels_file = os.path.join(temp_dir, f'labels_chunk_{chunk_counter}.pt')

                    temp_features = torch.cat(all_features, dim=0)
                    temp_labels = torch.cat(all_labels, dim=0)

                    # Save this chunk with unique filenames
                    torch.save(temp_features, temp_features_file)
                    torch.save(temp_labels, temp_labels_file)

                    # Add to list of chunk files
                    chunk_files.append((temp_features_file, temp_labels_file))

                    print(f"Saved chunk {chunk_counter} with {temp_features.shape[0]} features to disk (batch {batch_idx+1}/{len(loader)})")

                    # Clear memory
                    all_features = []
                    all_labels = []
                    gc.collect()
                    torch.cuda.empty_cache()
            else:
                # For smaller datasets, keep in memory
                features.append(batch_features.cpu())
                labels.append(targets)

            progress_bar.update(1)

    progress_bar.close()

    # Process final batches for large datasets if there are any left
    if is_large_dataset and all_features:
        chunk_counter += 1
        temp_features_file = os.path.join(temp_dir, f'features_chunk_{chunk_counter}.pt')
        temp_labels_file = os.path.join(temp_dir, f'labels_chunk_{chunk_counter}.pt')

        temp_features = torch.cat(all_features, dim=0)
        temp_labels = torch.cat(all_labels, dim=0)

        torch.save(temp_features, temp_features_file)
        torch.save(temp_labels, temp_labels_file)

        # Add to list of chunk files
        chunk_files.append((temp_features_file, temp_labels_file))

        print(f"Saved final chunk {chunk_counter} with {temp_features.shape[0]} features to disk")

        # Clear memory
        all_features = []
        all_labels = []
        gc.collect()
        torch.cuda.empty_cache()

    # For large datasets, load and combine all chunks
    if is_large_dataset:
        print(f"Combining {len(chunk_files)} chunks of features...")

        # First pass: count total number of samples to pre-allocate tensor
        total_samples = 0
        feature_dim = None

        for feat_file, _ in chunk_files:
            chunk_data = torch.load(feat_file, map_location='cpu')
            total_samples += chunk_data.shape[0]
            if feature_dim is None:
                feature_dim = chunk_data.shape[1]

        # Pre-allocate tensors for efficiency
        combined_features = torch.zeros((total_samples, feature_dim), dtype=torch.float32)
        combined_labels = torch.zeros(total_samples, dtype=torch.long)

        # Second pass: fill the pre-allocated tensors
        start_idx = 0
        for feat_file, label_file in chunk_files:
            chunk_features = torch.load(feat_file, map_location='cpu')
            chunk_labels = torch.load(label_file, map_location='cpu')

            end_idx = start_idx + chunk_features.shape[0]
            combined_features[start_idx:end_idx] = chunk_features
            combined_labels[start_idx:end_idx] = chunk_labels

            start_idx = end_idx

            # Delete chunk files after loading
            os.remove(feat_file)
            os.remove(label_file)

        features = combined_features
        labels = combined_labels
    else:
        # For smaller datasets, concatenate in-memory features
        features = torch.cat(features, dim=0)
        labels = torch.cat(labels, dim=0)

    # Print statistics about the extracted features
    print(f"Extracted features statistics:")
    print(f"  Total samples: {features.shape[0]}")
    print(f"  Feature dimension: {features.shape[1]}")
    print(f"  Label distribution: ", end="")

    # Count unique labels and their frequencies
    unique_labels, counts = torch.unique(labels, return_counts=True)
    label_distribution = {int(l.item()): int(c.item()) for l, c in zip(unique_labels, counts)}
    print(label_distribution)

    # Save features and labels if path is provided
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({'features': features, 'labels': labels}, save_path)

    # Clean up temporary directory if it exists
    if is_large_dataset and os.path.exists(temp_dir) and not os.listdir(temp_dir):
        os.rmdir(temp_dir)

    return features, labels


def custom_collate(batch):
    """Custom collate function to properly handle lists of augmentations."""
    # Each item in batch is a tuple (augmentations_list, label) or just augmentations_list
    augmentations_lists = [item[0] if isinstance(item, tuple) else item for item in batch]
    # Return the list of augmentations for each sample
    return augmentations_lists



def extract_augmentation_features(
    backbone,
    dataset,
    sample_size,
    augmentations_per_image,
    global_size,
    local_size,
    n_local_crops,
    global_crop_scale,
    local_crop_scale,
    normalize_mean,
    normalize_std,
    batch_size,
    num_workers,
    device,
    save_path=None
):
    """
    Extract features for LiDAR metrics with multiple augmentations per image.

    Args:
        backbone: The backbone model
        dataset: Base dataset to extract samples from
        sample_size: Number of images to sample
        augmentations_per_image: Target number of total augmentations per image
        global_size: Size of global crops
        local_size: Size of local crops
        n_local_crops: Number of local crops
        global_crop_scale: Scale range for global crops
        local_crop_scale: Scale range for local crops
        normalize_mean: Mean for normalization
        normalize_std: Std for normalization
        batch_size: Batch size for DataLoader
        num_workers: Number of workers for DataLoader
        device: Device to use
        save_path: Path to save features

    Returns:
        Tensor of features shaped [n_samples, n_augmentations, feature_dim]
    """
    # Skip if features already exist
    if save_path and os.path.exists(save_path):
        print(f"Augmentation features already exist at {save_path}, loading...")
        features = torch.load(save_path)
        print(f"Loaded features shape: {features.shape}")

        # Check if loaded features have at least 2 augmentations per image
        # This is required for LiDAR calculation
        if features.shape[1] < 2:
            print(f"WARNING: Loaded features have only {features.shape[1]} augmentations per image.")
            print(f"LiDAR requires at least 2 augmentations per image. Regenerating features...")
        else:
            return features

    # Ensure sample_size is at least 1
    sample_size = max(1, sample_size)

    # Ensure augmentations_per_image is at least 2 (LiDAR requirement)
    augmentations_per_image = max(2, augmentations_per_image)

    # Check if dataset is empty
    if len(dataset) == 0:
        print(f"Warning: Empty dataset provided to extract_augmentation_features")
        # Return empty tensor with correct shape
        return torch.zeros((0, augmentations_per_image, backbone.embed_dim), device='cpu')

    # Sample a subset of the dataset
    actual_sample_size = min(sample_size, len(dataset))
    indices = random.sample(range(len(dataset)), actual_sample_size)
    subset = torch.utils.data.Subset(dataset, indices)

    print(f"Creating augmentation dataset with {len(subset)} images")
    print(f"Target: {augmentations_per_image} augmentations per image")

    # Create dataset with multiple augmentations per image
    aug_dataset = AugmentationDataset(
        subset,
        augmentations_per_image=augmentations_per_image,
        global_size=global_size,
        local_size=local_size,
        n_local_crops=n_local_crops,
        global_crop_scale=global_crop_scale,
        local_crop_scale=local_crop_scale,
        mean=normalize_mean,
        std=normalize_std,
    )

    # Create data loader - we process one sample at a time to maintain the sample/augmentation structure
    loader = torch.utils.data.DataLoader(
        aug_dataset,
        batch_size=1,  # Process one image at a time
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=custom_collate
    )

    extractor = FeatureExtractor(backbone, device)

    # Initialize feature storage in correct format: [n_samples, n_augmentations, feature_dim]
    all_features = []

    # Use progress bar
    progress_bar = tqdm(total=len(loader), desc="Extracting augmentation features")

    # Extract features preserving sample/augmentation structure
    with torch.no_grad():
        for batch_idx, augmentations_list in enumerate(loader):
            # Since batch_size=1, we get a list with a single item, which is itself a list of augmentations
            augmentations = augmentations_list[0]  # Get the augmentations for this sample

            # Debug info for first batch
            if batch_idx == 0:
                print(f"Sample {batch_idx}: Found {len(augmentations)} augmentations")
                if len(augmentations) < augmentations_per_image:
                    print(f"WARNING: Expected {augmentations_per_image} augmentations but got {len(augmentations)}")
                    print("Check the AugmentationDataset and DinoTransforms implementation")

            # Check if we have any augmentations
            if len(augmentations) == 0:
                print(f"WARNING: No augmentations for sample {batch_idx}, skipping")
                progress_bar.update(1)
                continue

            # Process augmentations in smaller batches to avoid OOM
            sample_features = []

            # Handle different types of augmentations (tensors or PIL images)
            try:
                # Group tensors by size to avoid stacking tensors of different dimensions
                size_groups = {}

                # Sort augmentations into groups by spatial size
                for aug in augmentations:
                    if isinstance(aug, torch.Tensor):
                        # If it's a tensor, get its shape
                        shape_key = (aug.shape[1], aug.shape[2])  # Using (H, W) as key
                        aug_tensor = aug
                    else:
                        # If it's a PIL image, convert to tensor to get shape
                        aug_tensor = transforms.ToTensor()(aug)
                        shape_key = (aug_tensor.shape[1], aug_tensor.shape[2])  # Using (H, W) as key

                    # Add to appropriate size group
                    if shape_key not in size_groups:
                        size_groups[shape_key] = []
                    size_groups[shape_key].append(aug_tensor)

                # Debug info for first batch
                if batch_idx == 0:
                    print(f"Grouped augmentations by size: {', '.join([f'{k[0]}x{k[1]}: {len(v)}' for k, v in size_groups.items()])}")

                # Process each size group separately
                for size, group in size_groups.items():
                    # Process in batches
                    for i in range(0, len(group), batch_size):
                        end_idx = min(i + batch_size, len(group))
                        # Now all tensors in this group have the same spatial dimensions
                        sub_batch = torch.stack(group[i:end_idx]).to(device)
                        # Extract features
                        batch_features = extractor.extract_features(sub_batch)
                        # Add features to this sample
                        sample_features.append(batch_features.cpu())
            except Exception as e:
                print(f"Error processing augmentations for sample {batch_idx}: {e}")
                import traceback
                traceback.print_exc()
                progress_bar.update(1)
                continue

            # Combine all feature tensors for this sample
            if sample_features:
                try:
                    # Concatenate along batch dimension (first dimension)
                    if all(isinstance(f, torch.Tensor) for f in sample_features):
                        if len(sample_features) == 1:
                            sample_tensor = sample_features[0]
                        else:
                            sample_tensor = torch.cat(sample_features, dim=0)
                    else:
                        # Handle case where we have a mix of tensors and other types
                        tensor_features = [f for f in sample_features if isinstance(f, torch.Tensor)]
                        if tensor_features:
                            sample_tensor = torch.cat(tensor_features, dim=0)
                        else:
                            print(f"WARNING: No valid features for sample {batch_idx}, skipping")
                            progress_bar.update(1)
                            continue

                    # Debug for first sample
                    if batch_idx == 0:
                        print(f"First sample features shape: {sample_tensor.shape}")

                    # Add sample dimension and append to all_features
                    all_features.append(sample_tensor.unsqueeze(0))  # Add sample dimension
                except Exception as e:
                    print(f"Error combining features for sample {batch_idx}: {e}")
                    import traceback
                    traceback.print_exc()

            progress_bar.update(1)

    progress_bar.close()

    # Combine all samples into a single tensor
    if all_features:
        try:
            combined_features = torch.cat(all_features, dim=0)  # [n_samples, n_augmentations, feature_dim]
            print(f"Extracted augmentation features shape: {combined_features.shape}")
        except Exception as e:
            print(f"Error combining all features: {e}")
            import traceback
            traceback.print_exc()
            # Return empty tensor as fallback
            combined_features = torch.zeros((0, augmentations_per_image, backbone.embed_dim), device='cpu')
    else:
        print("WARNING: No features were extracted. Check for errors in the extraction process.")
        combined_features = torch.zeros((0, augmentations_per_image, backbone.embed_dim), device='cpu')



    # Save features if path is provided
    if save_path is not None and combined_features.shape[0] > 0:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(combined_features, save_path)
        print(f"Saved augmentation features to {save_path}")

    return combined_features
