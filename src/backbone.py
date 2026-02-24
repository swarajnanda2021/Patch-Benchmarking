import os
import torch
import torch.nn as nn
import numpy as np
import random

from torch.optim.lr_scheduler import _LRScheduler

from benchmarking.models.vit import VisionTransformer


class WarmupDecayScheduler(_LRScheduler):
    def __init__(self, optimizer, warmup_epochs, total_epochs, base_lr, final_lr=1e-6, warmup_start_lr=1e-8):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.final_lr = final_lr
        self.warmup_start_lr = warmup_start_lr
        super(WarmupDecayScheduler, self).__init__(optimizer)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            alpha = self.last_epoch / self.warmup_epochs
            return [self.warmup_start_lr + alpha * (self.base_lr - self.warmup_start_lr) for _ in self.base_lrs]
        else:
            # Linear decay
            alpha = (self.last_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            return [self.base_lr + alpha * (self.final_lr - self.base_lr) for _ in self.base_lrs]


# Set fixed seed for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def is_main_process():
    """Check if this is the main process in distributed training."""
    if not torch.distributed.is_available():
        return True
    if not torch.distributed.is_initialized():
        return True
    return torch.distributed.get_rank() == 0


# Model loader - extracts backbone from checkpoint
def load_dino_backbone(checkpoint_path, device):
    """
    Load the DINO backbone from a checkpoint file.
    Returns the extracted backbone model.
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    # Check if student key exists
    if 'student' not in checkpoint:
        raise ValueError(f"Checkpoint doesn't contain 'student' key. Available keys: {list(checkpoint.keys())}")

    # Extract architecture parameters from args
    args = checkpoint['args']

    # Print available args for debugging
    if is_main_process():
        print(f"Using architecture parameters from checkpoint args")

    # Extract ViT parameters
    img_size = 224  # Usually fixed
    patch_size = args.patch_size
    embed_dim = args.embeddingdim
    depth = args.vitdepth
    num_heads = args.vitheads
    num_register_tokens = 4  # This might not be explicitly in args

    if is_main_process():
        print(f"Model architecture: patch_size={patch_size}, "
              f"embed_dim={embed_dim}, depth={depth}, num_heads={num_heads}")

    # Extract the backbone from the student model
    backbone_state_dict = {}
    for k, v in checkpoint['student'].items():
        # Handle different checkpoint formats
        if k.startswith('module.backbone.'):
            new_key = k.replace('module.backbone.', '')
            backbone_state_dict[new_key] = v
        elif k.startswith('backbone.'):
            new_key = k.replace('backbone.', '')
            backbone_state_dict[new_key] = v
        elif k.startswith('module.'):
            # This is the case if the backbone is directly wrapped in DDP
            new_key = k.replace('module.', '')
            backbone_state_dict[new_key] = v

    # Create a model with the extracted architecture parameters
    backbone = VisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        num_register_tokens=4,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_norm=False,
        dual_norm=False,  # Equivalent to dp_norm in previous model
        drop_path_rate=0.4,  # Matching original implementation
        pre_norm=False,
    )

    # Load the state dict
    missing_keys, unexpected_keys = backbone.load_state_dict(backbone_state_dict, strict=False)

    if is_main_process():
        if missing_keys:
            print(f"Warning: Missing keys in state_dict: {missing_keys[:5]}...")
        if unexpected_keys:
            print(f"Warning: Unexpected keys in state_dict: {unexpected_keys[:5]}...")

    backbone.to(device)
    backbone.eval()

    # Remove output head if present
    if hasattr(backbone, 'fc'):
        backbone.fc = nn.Identity()
    if hasattr(backbone, 'head'):
        backbone.head = nn.Identity()

    return backbone
