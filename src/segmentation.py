import os
import json
import gc
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from skimage.morphology import remove_small_objects, label, remove_small_holes
from skimage.segmentation import watershed
from scipy.ndimage import binary_fill_holes, distance_transform_edt, label as scipy_label, maximum_filter

from benchmarking.models.cellvit import CellViT, CellViTMultiClass
from benchmarking.src.backbone import WarmupDecayScheduler


class CombinedLoss(nn.Module):
    def __init__(self, w_xentropy=1.0, w_dice=1.0, w_mse=1.0, w_msge=1.0, w_ftversky=1.0):
        super(CombinedLoss, self).__init__()
        self.w_dice = w_dice
        self.w_mse = w_mse
        self.w_msge = w_msge
        self.w_ftversky = w_ftversky
        self.w_xentropy = w_xentropy

    def forward(self, true_mask, pred_mask, true_dist, pred_dist):
        # Cross-entropy loss
        xentropy = self.xentropy_loss(true_mask, pred_mask)
        # Dice loss
        dice = self.dice_loss(true_mask, pred_mask)
        # Mean squared error loss
        mse = self.mse_loss(true_dist, pred_dist)
        # Mean squared gradient error loss
        msge = self.msge_loss(true_dist, pred_dist, true_mask)
        # Focal Tversky loss
        focal_tversky = self.focal_tversky_loss(true_mask, pred_mask)
        # Channel consistency loss
        consistency = self.channel_consistency_loss(pred_mask)

        # Weighted sum of losses
        loss = (
            self.w_xentropy * xentropy
            + self.w_ftversky * focal_tversky
            + self.w_dice * dice
            + self.w_mse * mse
            + self.w_msge * msge
            + 1.0 * consistency
        )

        return loss

    def xentropy_loss(self, true, pred, reduction="mean"):
        epsilon = 1e-7

        # Ensure pred and true are in the correct format
        if pred.dim() == 4:
            pred = pred.permute(0, 2, 3, 1)  # NCHW to NHWC
            true = true.permute(0, 2, 3, 1)  # NCHW to NHWC

        # Apply softmax to pred
        pred = F.softmax(pred, dim=-1)

        # Clamp pred to avoid log(0)
        pred = torch.clamp(pred, epsilon, 1.0 - epsilon)

        # Compute cross entropy
        loss = -torch.sum(true * torch.log(pred), dim=-1)

        # Apply reduction
        if reduction == "mean":
            return loss.mean()
        elif reduction == "sum":
            return loss.sum()
        else:
            return loss

    def dice_loss(self, true, pred, smooth=1e-5):
        loss = 0
        weights = [0.7, 0.3]  # More weight to foreground
        for channel in range(true.shape[1]):
            inse = torch.sum(pred[:, channel] * true[:, channel], (1, 2))
            l = torch.sum(pred[:, channel], (1, 2))
            r = torch.sum(true[:, channel], (1, 2))
            loss += weights[channel] * (1.0 - (2.0 * inse + smooth) / (l + r + smooth))
        return loss.mean()

    def channel_consistency_loss(self, pred):
        pred_softmax = F.softmax(pred, dim=1)
        return F.mse_loss(pred_softmax.sum(dim=1), torch.ones_like(pred_softmax[:, 0]))

    def mse_loss(self, true, pred):
        loss = pred - true
        loss = (loss * loss).mean()
        return loss

    def focal_tversky_loss(self, true, pred):
        alpha_t = 0.7
        beta_t = 0.3
        gamma_f = 4 / 3
        smooth = 1e-6
        loss = 0

        for channel in range(true.shape[1]):
            target = true[:, channel].reshape(-1)
            inp = F.softmax(pred[:, channel], dim=1).reshape(-1)
            tp = (inp * target).sum()
            fp = ((1 - target) * inp).sum()
            fn = (target * (1 - inp)).sum()

            Tversky = (tp + smooth) / (tp + alpha_t * fn + beta_t * fp + smooth)
            loss += (1 - Tversky) ** gamma_f

        return loss / true.shape[1]

    def msge_loss(self, true, pred, focus):
        def get_sobel_kernel(size):
            assert size % 2 == 1, "Must be odd, get size=%d" % size
            h_range = torch.arange(
                -size // 2 + 1,
                size // 2 + 1,
                dtype=torch.float32,
                device=true.device,
                requires_grad=False,
            )
            v_range = torch.arange(
                -size // 2 + 1,
                size // 2 + 1,
                dtype=torch.float32,
                device=true.device,
                requires_grad=False,
            )
            h, v = torch.meshgrid(h_range, v_range, indexing='ij')
            kernel_h = h / (h * h + v * v + 1.0e-15)
            kernel_v = v / (h * h + v * v + 1.0e-15)
            return kernel_h, kernel_v

        def get_gradient_hv(hv):
            kernel_h, kernel_v = get_sobel_kernel(5)
            kernel_h = kernel_h.view(1, 1, 5, 5)
            kernel_v = kernel_v.view(1, 1, 5, 5)
            h_ch = hv[..., 0].unsqueeze(1)
            v_ch = hv[..., 1].unsqueeze(1)
            h_dh_ch = F.conv2d(h_ch, kernel_h, padding=2)
            v_dv_ch = F.conv2d(v_ch, kernel_v, padding=2)
            dhv = torch.cat([h_dh_ch, v_dv_ch], dim=1)
            dhv = dhv.permute(0, 2, 3, 1).contiguous()
            return dhv

        # Rearrange tensors for gradient computation
        pred = pred.permute(0, 2, 3, 1)
        true = true.permute(0, 2, 3, 1)
        focus = focus.permute(0, 2, 3, 1)
        focus = focus[..., 0]  # Pick nuclei channel for focus region

        focus = (focus[..., None]).float()
        focus = torch.cat([focus, focus], axis=-1)
        true_grad = get_gradient_hv(true)
        pred_grad = get_gradient_hv(pred)
        loss = pred_grad - true_grad
        loss = focus * (loss * loss)

        # Avoid division by very small numbers
        denominator = focus.sum() + 1e-8
        if denominator.item() < 1e-7:
            return torch.tensor(0.0, device=loss.device)

        loss = loss.sum() / denominator
        return loss


def proc_np_hv(pred, mask_threshold=0.5, overall_threshold=0.4):
    """
    Process Nuclei Prediction with XY Coordinate Map.

    Args:
        pred: Prediction array (mask, h_map, v_map)
        mask_threshold: Threshold for binary mask creation
        overall_threshold: Threshold for overall map processing
    """
    pred = np.array(pred, dtype=np.float32)

    blb_raw = pred[..., 0]
    v_dir_raw = pred[..., 1]
    h_dir_raw = pred[..., 2]

    # Processing
    blb = np.array(blb_raw >= 0.95, dtype=np.int32)  # Threshold for binary mask

    blb = label(blb)
    blb = remove_small_objects(blb, min_size=10)
    blb[blb > 0] = 1  # Background is 0 already

    # Normalize direction maps
    h_dir = cv2.normalize(
        h_dir_raw, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F
    )
    v_dir = cv2.normalize(
        v_dir_raw, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F
    )

    # Calculate gradients
    sobelh = cv2.Sobel(h_dir, cv2.CV_64F, 1, 0, ksize=21)
    sobelv = cv2.Sobel(v_dir, cv2.CV_64F, 0, 1, ksize=21)

    sobelh = 1 - (
        cv2.normalize(
            sobelh, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F
        )
    )
    sobelv = 1 - (
        cv2.normalize(
            sobelv, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F
        )
    )

    # Combine gradient maps
    overall = np.maximum(sobelh, sobelv)
    overall = overall - (1 - blb)
    overall[overall < 0] = 0

    # Create distance map for watershed
    dist = (1.0 - overall) * blb
    dist = -cv2.GaussianBlur(dist, (3, 3), 0)

    # Threshold overall map
    overall = np.array(overall >= overall_threshold, dtype=np.int32)

    # Create markers for watershed
    marker = blb - overall
    marker[marker < 0] = 0
    marker = binary_fill_holes(marker).astype("uint8")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    marker = cv2.morphologyEx(marker, cv2.MORPH_OPEN, kernel)
    marker = label(marker)
    marker = remove_small_objects(marker, min_size=3)

    # Apply watershed
    proced_pred = watershed(dist, markers=marker, mask=blb)

    return proced_pred


def proc_np_dt(pred, mask_threshold=0.5, min_size=10, max_hole_size=50):
    """
    Process predictions using distance transform approach for instance segmentation.

    Args:
        pred: Prediction array (mask_logits, distance_map_1, distance_map_2)
        mask_threshold: Threshold for binary mask creation
        min_size: Minimum object size to keep
        max_hole_size: Maximum hole size to fill

    Returns:
        Instance segmentation map
    """
    # Extract predictions
    blb_raw = pred[..., 0]  # Foreground probability
    distance_raw = pred[..., 1]  # Distance transform

    # Create binary mask
    blb = (blb_raw >= mask_threshold).astype(np.uint8)

    # Fill small holes
    blb = remove_small_holes(blb.astype(bool), area_threshold=max_hole_size).astype(np.uint8)

    # Remove small objects
    blb_labeled = label(blb)
    blb_labeled = remove_small_objects(blb_labeled, min_size=min_size)
    blb = (blb_labeled > 0).astype(np.uint8)

    if blb.sum() == 0:
        # No foreground detected
        return np.zeros_like(blb, dtype=np.int32)

    # Use distance transform to find seeds for watershed
    distance_map = distance_raw * blb  # Mask out background

    # Find local maxima in distance map as markers
    # Use a larger footprint for glands (they're bigger than nuclei)
    footprint_size = 15  # Adjust based on typical gland size
    local_max = maximum_filter(distance_map, size=footprint_size)
    markers = (distance_map == local_max) & (distance_map > 0.3)  # Threshold to avoid noise

    # Label markers
    markers_labeled = scipy_label(markers)[0]

    if markers_labeled.max() == 0:
        # No markers found, return the binary mask as single instance
        return blb.astype(np.int32)

    # Apply watershed using negative distance as elevation
    # Watershed treats the image as a topographic surface
    instance_map = watershed(-distance_map, markers_labeled, mask=blb)

    return instance_map.astype(np.int32)


def aggregated_jaccard_index(true, pred):
    """
    Calculate Aggregated Jaccard Index for nuclear segmentation.

    Args:
        true: Ground truth instance segmentation
        pred: Predicted instance segmentation

    Returns:
        aji: Aggregated Jaccard Index
    """
    gt_list = np.unique(true)
    pred_list = np.unique(pred)

    gt_list = gt_list[1:]  # Exclude 0, the background
    pred_list = pred_list[1:]  # Exclude 0, the background

    n_gt_nuclei = len(gt_list)
    n_pred_nuclei = len(pred_list)

    # Initialize intersection and union pixel counts
    overall_correct_count = 0
    union_pixel_count = 0

    # Create a list to track used predicted nuclei
    pred_used = np.zeros(n_pred_nuclei)

    while len(gt_list) > 0:
        # Ground truth nuclei
        gt = (true == gt_list[-1]).astype(float)

        # Compute JI of each gt with matched predicted nuclei
        predicted_match = gt * pred

        if np.sum(predicted_match) == 0:
            # No predicted nuclei for this gt (false negative)
            union_pixel_count += np.sum(gt)
            gt_list = gt_list[:-1]
        else:
            # Find best matching predicted nuclei
            predicted_nuc_index = np.unique(predicted_match)
            predicted_nuc_index = predicted_nuc_index[1:]  # exclude 0

            best_match = None
            best_ji = 0

            for idx in predicted_nuc_index:
                matched = (pred == idx).astype(float)
                nJI = np.sum(np.logical_and(gt, matched)) / np.sum(np.logical_or(gt, matched))
                if nJI > best_ji:
                    best_match = idx
                    best_ji = nJI

            predicted_nuclei = (pred == best_match).astype(float)

            # Update intersection and union pixel counts
            overall_correct_count += np.sum(np.logical_and(gt, predicted_nuclei))
            union_pixel_count += np.sum(np.logical_or(gt, predicted_nuclei))

            # Remove used gt from the list
            gt_list = gt_list[:-1]

            # Mark predicted nuclei as used
            idx_in_list = np.where(pred_list == best_match)[0]
            if idx_in_list.size > 0:
                pred_used[idx_in_list[0]] += 1

    # Add all unmatched pixels left in the predicted map to union set
    for idx in pred_list[pred_used == 0]:
        unused_nuclei = (pred == idx).astype(float)
        union_pixel_count += np.sum(unused_nuclei)

    if union_pixel_count > 0:  # If this is not an empty image
        aji = overall_correct_count / union_pixel_count
    else:
        aji = 0  # or np.nan if preferred

    return aji


def panoptic_quality_semantic(true, pred, num_classes, ignore_classes=[0, 7]):
    """
    Calculate Panoptic Quality for semantic segmentation.
    Treats each class as a "thing" and computes matching quality.

    Args:
        true: Ground truth semantic mask [H, W]
        pred: Predicted semantic mask [H, W]
        num_classes: Total number of classes
        ignore_classes: Classes to exclude from calculation

    Returns:
        pq: Panoptic Quality score
        sq: Segmentation Quality score
        rq: Recognition Quality score
        per_class_metrics: Per-class PQ, SQ, RQ
    """
    # Filter out ignore classes
    valid_classes = [c for c in range(num_classes) if c not in ignore_classes]

    # Initialize metrics
    iou_sum = 0.0
    tp = 0
    fp = 0
    fn = 0

    per_class_metrics = {}

    for cls in valid_classes:
        # Get binary masks for this class
        true_mask = (true == cls)
        pred_mask = (pred == cls)

        # Calculate intersection and union
        intersection = np.logical_and(true_mask, pred_mask).sum()
        union = np.logical_or(true_mask, pred_mask).sum()

        # Check if class is present in either ground truth or prediction
        true_present = true_mask.sum() > 0
        pred_present = pred_mask.sum() > 0

        if true_present and pred_present:
            # Both present - compute IoU
            if union > 0:
                iou = intersection / union
                iou_sum += iou
                tp += 1
            else:
                # Should not happen if both present, but handle edge case
                fn += 1
        elif true_present and not pred_present:
            # False negative - in ground truth but not predicted
            fn += 1
        elif not true_present and pred_present:
            # False positive - predicted but not in ground truth
            fp += 1
        # else: neither present - don't count

        # Store per-class metrics
        if true_present or pred_present:
            if true_present and pred_present and union > 0:
                class_iou = intersection / union
                class_sq = class_iou
                class_rq = 1.0
                class_pq = class_sq * class_rq
            else:
                class_sq = 0.0
                class_rq = 0.0
                class_pq = 0.0

            per_class_metrics[cls] = {
                'pq': class_pq,
                'sq': class_sq,
                'rq': class_rq
            }

    # Calculate overall metrics
    if tp > 0:
        sq = iou_sum / tp
    else:
        sq = 0.0

    if (tp + 0.5 * fp + 0.5 * fn) > 0:
        rq = tp / (tp + 0.5 * fp + 0.5 * fn)
    else:
        rq = 0.0

    pq = sq * rq

    return pq, sq, rq, per_class_metrics


def evaluate_segmentation_dataset(
    backbone,
    train_dataset,
    test_dataset,
    batch_size,
    num_workers,
    device,
    feature_dim,
    magnification,
    dataset_name,
    save_path=None,
    val_split=0.2,
    learning_rate=1e-4,
    weight_decay=1e-4,
    early_stop_patience=10,
    max_epochs=50,
    metrics_file=None
):
    """
    Train CellViT on training data and evaluate segmentation performance on test data.
    Now using CombinedLoss for better training stability and performance.
    """

    # Check if metrics already exist
    if metrics_file and os.path.exists(metrics_file):
        print(f"Segmentation metrics already exist at {metrics_file}, skipping evaluation")
        with open(metrics_file, 'r') as f:
            return json.load(f)

    # Split training dataset into train and validation sets
    train_size = len(train_dataset)
    val_size = int(train_size * val_split)

    # Use indices to split dataset
    indices = list(range(train_size))

    # Shuffle indices
    rng = np.random.RandomState(42)
    rng.shuffle(indices)

    train_indices = indices[val_size:]
    val_indices = indices[:val_size]

    # Create samplers
    train_sampler = torch.utils.data.SubsetRandomSampler(train_indices)
    val_sampler = torch.utils.data.SubsetRandomSampler(val_indices)

    # Create DataLoaders with larger batch size
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=16,  # Fixed batch size as in working version
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=16,  # Fixed batch size
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=16,  # Fixed batch size
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    # Initialize CellViT model
    model = CellViT(backbone, encoder_dim=feature_dim, drop_rate=0.2).to(device)

    # Use CombinedLoss with proper weights
    criterion = CombinedLoss(
        w_xentropy=1.0,
        w_dice=1.0,
        w_mse=2.5,      # Higher weight for distance MSE
        w_msge=8.0,     # Much higher weight for gradient error
        w_ftversky=0.0  # Disabled in working version
    ).to(device)

    # Use AdamW optimizer with lower learning rate
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-8,  # Start with very low LR for warmup
        betas=(0.9, 0.999),
        weight_decay=1e-5
    )

    # Define scheduler
    warmup_epochs = 5
    base_lr = learning_rate      # Peak learning rate after warmup (use function parameter)
    final_lr = learning_rate / 10 # Final LR is 1/10th of base (so if base is 5e-5, final is 5e-6)
    warmup_start_lr = learning_rate / 100  # Start warmup at 1/100th of base

    scheduler = WarmupDecayScheduler(
        optimizer,
        warmup_epochs=warmup_epochs,
        total_epochs=max_epochs,
        base_lr=base_lr,
        final_lr=final_lr,
        warmup_start_lr=warmup_start_lr
    )

    # Initialize early stopping
    best_val_aji = 0.0
    patience_counter = 0
    best_model_state = None

    # Training loop
    for epoch in range(max_epochs):
        print(f"  Epoch {epoch+1}/{max_epochs}")

        # Train - set model to train mode but keep encoder in eval mode
        model.train()
        model.encoder.eval()

        train_progress = tqdm(total=len(train_loader), desc="  Training")
        running_loss = 0.0

        for batch_idx, (images, masks, distance_maps, instance_masks) in enumerate(train_loader):
            # Move to device
            images = images.to(device)
            masks = masks.float().to(device)
            distance_maps = distance_maps.float().to(device)

            # Forward pass
            outputs = model(images, magnification)

            # Calculate loss using CombinedLoss
            loss = criterion(
                masks,                # true_mask
                outputs['masks'],     # pred_mask
                distance_maps,        # true_dist
                outputs['distances']  # pred_dist
            )

            running_loss += loss.item()

            # Backward pass
            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                filter(lambda p: p.requires_grad, model.parameters()),
                max_norm=0.3
            )

            optimizer.step()

            train_progress.update(1)
            train_progress.set_postfix({'loss': loss.item()})

            # Log individual loss components periodically
            if batch_idx % 50 == 0:
                print(f"\n  Batch {batch_idx}: Loss = {loss.item():.4f}")

        avg_loss = running_loss / len(train_loader)
        train_progress.close()
        print(f"  Training loss: {avg_loss:.4f}")

        # Validate
        model.eval()

        val_progress = tqdm(total=len(val_loader), desc="  Validating")

        val_metrics = {
            'aji': []
        }

        with torch.no_grad():
            for batch_idx, (images, masks, distance_maps, instance_masks) in enumerate(val_loader):
                # Move to device
                images = images.to(device)

                # Forward pass
                outputs = model(images, magnification)

                # Get predictions
                pred_masks = outputs['masks']
                pred_distances = outputs['distances']

                # Calculate AJI
                for i in range(images.shape[0]):
                    # Convert to numpy
                    pred_mask_np = pred_masks[i].cpu().numpy()
                    pred_distance_np = pred_distances[i].cpu().numpy()

                    # Process predictions
                    pred_np = np.stack([
                        pred_mask_np[0],
                        pred_distance_np[0],
                        pred_distance_np[1]
                    ], axis=-1)

                    # Convert instance masks to numpy
                    instance_mask_np = instance_masks[i].squeeze().cpu().numpy()

                    # Invert the ground truth instance map
                    # Set background pixel value to 0
                    instance_mask_np = np.max(instance_mask_np) - instance_mask_np

                    if dataset_name == 'GLAS':
                        pred_instance_map = proc_np_dt(pred_np)
                    else:
                        pred_instance_map = proc_np_hv(pred_np)

                    # Calculate AJI
                    aji = aggregated_jaccard_index(instance_mask_np, pred_instance_map)
                    val_metrics['aji'].append(aji)

                val_progress.update(1)

        val_progress.close()

        # Calculate mean AJI for validation
        val_aji_mean = np.mean(val_metrics['aji'])

        print(f"  Validation AJI: {val_aji_mean:.4f}")

        # Update learning rate
        scheduler.step()

        # Early stopping check
        if val_aji_mean > best_val_aji:
            best_val_aji = val_aji_mean
            patience_counter = 0
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= early_stop_patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    # Load best model for final evaluation
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        model.to(device)

    # Evaluate trained model on test set
    print("Evaluating best model on test set...")

    # Switch to evaluation mode for the entire model
    model.eval()

    # Initialize metrics
    metrics = {
        'aji': []
    }

    # Process batches with tqdm progress bar
    progress_bar = tqdm(total=len(test_loader), desc="Evaluating on test set")

    # Process batches
    with torch.no_grad():
        for batch_idx, (images, masks, distance_maps, instance_masks) in enumerate(test_loader):
            # Move to device
            images = images.to(device)

            # Forward pass
            outputs = model(images, magnification)

            # Get predictions
            pred_masks = outputs['masks']
            pred_distances = outputs['distances']

            # Calculate AJI
            for i in range(images.shape[0]):
                # Convert to numpy
                pred_mask_np = pred_masks[i].cpu().numpy()
                pred_distance_np = pred_distances[i].cpu().numpy()

                # Process predictions
                pred_np = np.stack([
                    pred_mask_np[0],
                    pred_distance_np[0],
                    pred_distance_np[1]
                ], axis=-1)

                # Convert instance masks to numpy
                instance_mask_np = instance_masks[i].squeeze().cpu().numpy()

                # Invert the ground truth instance map
                # Set background pixel value to 0
                instance_mask_np = np.max(instance_mask_np) - instance_mask_np

                # Generate instance segmentation
                if dataset_name == 'GLAS':
                    pred_instance_map = proc_np_dt(pred_np)
                else:
                    pred_instance_map = proc_np_hv(pred_np)

                # Calculate AJI
                aji = aggregated_jaccard_index(instance_mask_np, pred_instance_map)
                metrics['aji'].append(aji)

            progress_bar.update(1)

    progress_bar.close()

    # Calculate final statistics
    metrics['weight_decay'] = float(weight_decay)
    metrics['val_aji'] = float(best_val_aji)
    metrics['aji_mean'] = float(np.mean(metrics['aji']))
    metrics['aji_std'] = float(np.std(metrics['aji']))
    metrics['aji_median'] = float(np.median(metrics['aji']))
    metrics['aji_q1'] = float(np.percentile(metrics['aji'], 25))
    metrics['aji_q3'] = float(np.percentile(metrics['aji'], 75))
    metrics['aji_min'] = float(np.min(metrics['aji']))
    metrics['aji_max'] = float(np.max(metrics['aji']))
    metrics['aji_ci_lower'] = np.percentile(metrics['aji'], 2.5)
    metrics['aji_ci_upper'] = np.percentile(metrics['aji'], 97.5)

    # Save metrics
    if metrics_file is not None:
        os.makedirs(os.path.dirname(metrics_file), exist_ok=True)
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)

    return metrics




def evaluate_semantic_segmentation_dataset(
    backbone,
    train_dataset,
    test_dataset,
    num_classes,
    batch_size,
    num_workers,
    device,
    feature_dim,
    magnification,
    exclude_classes=[0, 7],
    save_path=None,
    val_split=0.2,
    learning_rate=1e-4,
    weight_decay=1e-4,
    early_stop_patience=10,
    max_epochs=50,
    metrics_file=None
):
    """
    Train CellViTMultiClass and evaluate with Panoptic Quality for semantic segmentation.
    """
    # Check if metrics already exist
    if metrics_file and os.path.exists(metrics_file):
        print(f"Semantic segmentation metrics already exist at {metrics_file}, skipping evaluation")
        with open(metrics_file, 'r') as f:
            return json.load(f)

    # Split training dataset into train and validation sets
    train_size = len(train_dataset)
    val_size = int(train_size * val_split)

    indices = list(range(train_size))
    rng = np.random.RandomState(42)
    rng.shuffle(indices)

    train_indices = indices[val_size:]
    val_indices = indices[:val_size]

    train_sampler = torch.utils.data.SubsetRandomSampler(train_indices)
    val_sampler = torch.utils.data.SubsetRandomSampler(val_indices)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, sampler=train_sampler,
        num_workers=num_workers, pin_memory=True
    )

    val_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, sampler=val_sampler,
        num_workers=num_workers, pin_memory=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    model = CellViTMultiClass(
        backbone, encoder_dim=feature_dim, num_classes=num_classes, drop_rate=0.2
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=-1).to(device)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-8, betas=(0.9, 0.999), weight_decay=weight_decay
    )

    warmup_epochs = 5
    base_lr = learning_rate
    final_lr = learning_rate / 10
    warmup_start_lr = learning_rate / 100

    scheduler = WarmupDecayScheduler(
        optimizer, warmup_epochs=warmup_epochs, total_epochs=max_epochs,
        base_lr=base_lr, final_lr=final_lr, warmup_start_lr=warmup_start_lr
    )

    best_val_pq = 0.0
    patience_counter = 0
    best_model_state = None

    for epoch in range(max_epochs):
        print(f"  Epoch {epoch+1}/{max_epochs}")

        model.train()
        model.encoder.eval()

        train_progress = tqdm(total=len(train_loader), desc="  Training")
        running_loss = 0.0

        for batch_idx, (images, masks, _, _) in enumerate(train_loader):
            images = images.to(device)
            masks = masks.long().to(device)

            outputs = model(images, magnification)
            logits = outputs['segmentation']
            loss = criterion(logits, masks)

            running_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                filter(lambda p: p.requires_grad, model.parameters()), max_norm=1.0
            )
            optimizer.step()

            train_progress.update(1)
            train_progress.set_postfix({'loss': loss.item()})

        avg_loss = running_loss / len(train_loader)
        train_progress.close()
        print(f"  Training loss: {avg_loss:.4f}")

        model.eval()
        val_progress = tqdm(total=len(val_loader), desc="  Validating")
        val_pq_list = []

        with torch.no_grad():
            for batch_idx, (images, masks, _, _) in enumerate(val_loader):
                images = images.to(device)
                masks = masks.long().to(device)

                outputs = model(images, magnification)
                logits = outputs['segmentation']
                preds = torch.argmax(logits, dim=1)

                for i in range(images.shape[0]):
                    pred_np = preds[i].cpu().numpy()
                    mask_np = masks[i].cpu().numpy()
                    pq, sq, rq, _ = panoptic_quality_semantic(
                        mask_np, pred_np, num_classes, exclude_classes
                    )
                    val_pq_list.append(pq)

                val_progress.update(1)

        val_progress.close()
        val_pq_mean = np.mean(val_pq_list)
        print(f"  Validation PQ: {val_pq_mean:.4f}")

        scheduler.step()

        if val_pq_mean > best_val_pq:
            best_val_pq = val_pq_mean
            patience_counter = 0
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= early_stop_patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        model.to(device)

    print("Evaluating best model on test set...")
    model.eval()

    metrics = {
        'pq': [], 'sq': [], 'rq': [],
        'per_class_pq': {}, 'per_class_sq': {}, 'per_class_rq': {}
    }

    progress_bar = tqdm(total=len(test_loader), desc="Evaluating on test set")

    with torch.no_grad():
        for batch_idx, (images, masks, _, _) in enumerate(test_loader):
            images = images.to(device)
            masks = masks.long().to(device)

            outputs = model(images, magnification)
            logits = outputs['segmentation']
            preds = torch.argmax(logits, dim=1)

            for i in range(images.shape[0]):
                pred_np = preds[i].cpu().numpy()
                mask_np = masks[i].cpu().numpy()

                pq, sq, rq, per_class = panoptic_quality_semantic(
                    mask_np, pred_np, num_classes, exclude_classes
                )

                metrics['pq'].append(pq)
                metrics['sq'].append(sq)
                metrics['rq'].append(rq)

                for cls, cls_metrics in per_class.items():
                    if cls not in metrics['per_class_pq']:
                        metrics['per_class_pq'][cls] = []
                        metrics['per_class_sq'][cls] = []
                        metrics['per_class_rq'][cls] = []

                    metrics['per_class_pq'][cls].append(cls_metrics['pq'])
                    metrics['per_class_sq'][cls].append(cls_metrics['sq'])
                    metrics['per_class_rq'][cls].append(cls_metrics['rq'])

            progress_bar.update(1)

    progress_bar.close()

    metrics['weight_decay'] = float(weight_decay)
    metrics['val_pq'] = float(best_val_pq)
    metrics['pq_mean'] = float(np.mean(metrics['pq']))
    metrics['pq_std'] = float(np.std(metrics['pq']))
    metrics['pq_median'] = float(np.median(metrics['pq']))
    metrics['pq_ci_lower'] = float(np.percentile(metrics['pq'], 2.5))
    metrics['pq_ci_upper'] = float(np.percentile(metrics['pq'], 97.5))
    metrics['sq_mean'] = float(np.mean(metrics['sq']))
    metrics['rq_mean'] = float(np.mean(metrics['rq']))

    per_class_pq_mean = {cls: float(np.mean(vals)) for cls, vals in metrics['per_class_pq'].items()}
    per_class_sq_mean = {cls: float(np.mean(vals)) for cls, vals in metrics['per_class_sq'].items()}
    per_class_rq_mean = {cls: float(np.mean(vals)) for cls, vals in metrics['per_class_rq'].items()}

    metrics['per_class_pq_mean'] = per_class_pq_mean
    metrics['per_class_sq_mean'] = per_class_sq_mean
    metrics['per_class_rq_mean'] = per_class_rq_mean

    if metrics_file is not None:
        os.makedirs(os.path.dirname(metrics_file), exist_ok=True)
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)

    return metrics
