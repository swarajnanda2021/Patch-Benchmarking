import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import OrderedDict

from benchmarking.models.blocks import Conv2DBlock, Deconv2DBlock


# CellViT implementation for segmentation evaluation
class CellViT(nn.Module):
    def __init__(self, encoder, encoder_dim=768, drop_rate=0.1):
        super().__init__()

        self.encoder = encoder

        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

        self.embed_dim = encoder_dim
        self.drop_rate = drop_rate

        # Set dimensions based on encoder size
        if self.embed_dim < 512:
            self.skip_dim_11 = 256
            self.skip_dim_12 = 128
            self.bottleneck_dim = 256
        elif self.embed_dim < 1024:
            self.skip_dim_11 = 512
            self.skip_dim_12 = 256
            self.bottleneck_dim = 512
        else:
            # Dimensions for ViT-Large and larger models
            self.skip_dim_11 = 768
            self.skip_dim_12 = 384
            self.bottleneck_dim = 768

        # Decoder architecture (simplified for brevity)
        self.decoder0 = nn.Sequential(
            Conv2DBlock(3, 32, 3, dropout=self.drop_rate),
            Conv2DBlock(32, 64, 3, dropout=self.drop_rate),
        )
        self.decoder1 = nn.Sequential(
            Deconv2DBlock(self.embed_dim, self.skip_dim_11, dropout=self.drop_rate),
            Deconv2DBlock(self.skip_dim_11, self.skip_dim_12, dropout=self.drop_rate),
            Deconv2DBlock(self.skip_dim_12, 128, dropout=self.drop_rate),
        )
        self.decoder2 = nn.Sequential(
            Deconv2DBlock(self.embed_dim, self.skip_dim_11, dropout=self.drop_rate),
            Deconv2DBlock(self.skip_dim_11, 256, dropout=self.drop_rate),
        )
        self.decoder3 = nn.Sequential(
            Deconv2DBlock(self.embed_dim, self.bottleneck_dim, dropout=self.drop_rate)
        )

        self.nuclei_binary_map_decoder = self.create_upsampling_branch(2)
        self.hv_map_decoder = self.create_upsampling_branch(2)

        self.initialize_weights()

    def initialize_weights(self):
        def init_weights(m):
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.apply(init_weights)

        # Special initialization for Deconv2DBlock
        for module in self.modules():
            if isinstance(module, Deconv2DBlock):
                for layer in module.block:
                    if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                        nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
                        if layer.bias is not None:
                            nn.init.constant_(layer.bias, 0)

        # Initialize the final layer of each decoder branch with smaller weights
        for branch in [self.nuclei_binary_map_decoder, self.hv_map_decoder]:
            final_conv = branch.decoder0_header[-1]
            if isinstance(final_conv, nn.Conv2d):
                nn.init.normal_(final_conv.weight, std=0.01)
                nn.init.constant_(final_conv.bias, 0)

    def create_upsampling_branch(self, num_classes: int) -> nn.Module:
        """
        Create Upsampling branch for segmentation
        """
        bottleneck_upsampler = nn.ConvTranspose2d(
            in_channels=self.embed_dim,
            out_channels=self.bottleneck_dim,
            kernel_size=2,
            stride=2,
            padding=0,
            output_padding=0,
        )
        decoder3_upsampler = nn.Sequential(
            Conv2DBlock(
                self.bottleneck_dim * 2, self.bottleneck_dim, dropout=self.drop_rate
            ),
            Conv2DBlock(
                self.bottleneck_dim, self.bottleneck_dim, dropout=self.drop_rate
            ),
            Conv2DBlock(
                self.bottleneck_dim, self.bottleneck_dim, dropout=self.drop_rate
            ),
            nn.ConvTranspose2d(
                in_channels=self.bottleneck_dim,
                out_channels=256,
                kernel_size=2,
                stride=2,
                padding=0,
                output_padding=0,
            ),
        )
        decoder2_upsampler = nn.Sequential(
            Conv2DBlock(256 * 2, 256, dropout=self.drop_rate),
            Conv2DBlock(256, 256, dropout=self.drop_rate),
            nn.ConvTranspose2d(
                in_channels=256,
                out_channels=128,
                kernel_size=2,
                stride=2,
                padding=0,
                output_padding=0,
            ),
        )
        decoder1_upsampler = nn.Sequential(
            Conv2DBlock(128 * 2, 128, dropout=self.drop_rate),
            Conv2DBlock(128, 128, dropout=self.drop_rate),
            nn.ConvTranspose2d(
                in_channels=128,
                out_channels=64,
                kernel_size=2,
                stride=2,
                padding=0,
                output_padding=0,
            ),
        )
        decoder0_header = nn.Sequential(
            Conv2DBlock(64 * 2, 64, dropout=self.drop_rate),
            Conv2DBlock(64, 64, dropout=self.drop_rate),
            nn.Conv2d(
                in_channels=64,
                out_channels=num_classes,
                kernel_size=1,
                stride=1,
                padding=0,
            ),
        )

        decoder = nn.Sequential(
            OrderedDict(
                [
                    ("bottleneck_upsampler", bottleneck_upsampler),
                    ("decoder3_upsampler", decoder3_upsampler),
                    ("decoder2_upsampler", decoder2_upsampler),
                    ("decoder1_upsampler", decoder1_upsampler),
                    ("decoder0_header", decoder0_header),
                ]
            )
        )

        return decoder

    def check_tensor_for_nan(self, tensor, tensor_name):
        if torch.isnan(tensor).any():
            nan_indices = torch.nonzero(torch.isnan(tensor), as_tuple=False)
            raise ValueError(f"NaN detected in {tensor_name} at indices: {nan_indices.tolist()}")

    def check_weights_for_nan(self):
        for name, param in self.named_parameters():
            if param.requires_grad and torch.isnan(param).any():
                nan_indices = torch.nonzero(torch.isnan(param), as_tuple=False)
                raise ValueError(f"NaN detected in trainable weights: {name} at indices: {nan_indices.tolist()}")

    def _forward_upsample(
        self,
        images: torch.Tensor,
        f1: torch.Tensor,
        f2: torch.Tensor,
        f3: torch.Tensor,
        f4: torch.Tensor,
        branch_decoder: nn.Sequential,
    ) -> torch.Tensor:
        self.check_tensor_for_nan(images, "images in _forward_upsample")
        self.check_tensor_for_nan(f1, "f1 in _forward_upsample")
        self.check_tensor_for_nan(f2, "f2 in _forward_upsample")
        self.check_tensor_for_nan(f3, "f3 in _forward_upsample")
        self.check_tensor_for_nan(f4, "f4 in _forward_upsample")

        b4 = branch_decoder.bottleneck_upsampler(f4)
        self.check_tensor_for_nan(b4, "b4 after bottleneck_upsampler")

        b3 = self.decoder3(f3)
        self.check_tensor_for_nan(b3, "b3 after decoder3")

        b3 = branch_decoder.decoder3_upsampler(torch.cat([b3, b4], dim=1))
        self.check_tensor_for_nan(b3, "b3 after decoder3_upsampler")

        b2 = self.decoder2(f2)
        self.check_tensor_for_nan(b2, "b2 after decoder2")

        b2 = branch_decoder.decoder2_upsampler(torch.cat([b2, b3], dim=1))
        self.check_tensor_for_nan(b2, "b2 after decoder2_upsampler")

        b1 = self.decoder1(f1)
        self.check_tensor_for_nan(b1, "b1 after decoder1")

        b1 = branch_decoder.decoder1_upsampler(torch.cat([b1, b2], dim=1))
        self.check_tensor_for_nan(b1, "b1 after decoder1_upsampler")

        b0 = self.decoder0(images)
        self.check_tensor_for_nan(b0, "b0 after decoder0")

        branch_output = branch_decoder.decoder0_header(torch.cat([b0, b1], dim=1))
        self.check_tensor_for_nan(branch_output, "branch_output")

        return branch_output

    def forward(self, images, magnification='40x'):
        # Check input images for NaN
        self.check_tensor_for_nan(images, "input images")

        # Check model weights for NaN
        self.check_weights_for_nan()

        out_dict = {}
        num_registers = 4  # Adjust based on actual model configuration
        features = self.encoder.get_intermediate_layers(images)
        f1, f2, f3, f4 = features

        # Determine the feature map size dynamically
        num_patches = f1.shape[1] - (num_registers+1)  # Subtract tokens
        feature_size = int(np.sqrt(num_patches))

        # Reshape features to [B, C, H, W] dynamically
        f1 = f1[:, (num_registers+1):, :].permute(0, 2, 1).view(f1.shape[0], -1, feature_size, feature_size)
        f2 = f2[:, (num_registers+1):, :].permute(0, 2, 1).view(f2.shape[0], -1, feature_size, feature_size)
        f3 = f3[:, (num_registers+1):, :].permute(0, 2, 1).view(f3.shape[0], -1, feature_size, feature_size)
        f4 = f4[:, (num_registers+1):, :].permute(0, 2, 1).view(f4.shape[0], -1, feature_size, feature_size)

        mask_logits = self._forward_upsample(
            images, f1, f2, f3, f4, self.nuclei_binary_map_decoder
        )
        out_dict["masks"] = F.log_softmax(mask_logits, dim=1).exp()
        out_dict["distances"] = self._forward_upsample(
                images, f1, f2, f3, f4, self.hv_map_decoder
        )

        return out_dict


class CellViTMultiClass(nn.Module):
    """
    CellViT variant for multi-class semantic segmentation.
    Single decoder branch with N output classes.
    """
    def __init__(self, encoder, encoder_dim=768, num_classes=22, drop_rate=0.1):
        super().__init__()

        self.encoder = encoder
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

        self.embed_dim = encoder_dim
        self.drop_rate = drop_rate
        self.num_classes = num_classes

        # Set dimensions based on encoder size
        if self.embed_dim < 512:
            self.skip_dim_11 = 256
            self.skip_dim_12 = 128
            self.bottleneck_dim = 256
        elif self.embed_dim < 1024:
            self.skip_dim_11 = 512
            self.skip_dim_12 = 256
            self.bottleneck_dim = 512
        else:
            self.skip_dim_11 = 768
            self.skip_dim_12 = 384
            self.bottleneck_dim = 768

        # Shared decoder layers
        self.decoder0 = nn.Sequential(
            Conv2DBlock(3, 32, 3, dropout=self.drop_rate),
            Conv2DBlock(32, 64, 3, dropout=self.drop_rate),
        )
        self.decoder1 = nn.Sequential(
            Deconv2DBlock(self.embed_dim, self.skip_dim_11, dropout=self.drop_rate),
            Deconv2DBlock(self.skip_dim_11, self.skip_dim_12, dropout=self.drop_rate),
            Deconv2DBlock(self.skip_dim_12, 128, dropout=self.drop_rate),
        )
        self.decoder2 = nn.Sequential(
            Deconv2DBlock(self.embed_dim, self.skip_dim_11, dropout=self.drop_rate),
            Deconv2DBlock(self.skip_dim_11, 256, dropout=self.drop_rate),
        )
        self.decoder3 = nn.Sequential(
            Deconv2DBlock(self.embed_dim, self.bottleneck_dim, dropout=self.drop_rate)
        )

        # Single segmentation decoder for multi-class output
        self.segmentation_decoder = self.create_upsampling_branch(num_classes)

        self.initialize_weights()

    def initialize_weights(self):
        def init_weights(m):
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.apply(init_weights)

        # Initialize final layer with smaller weights for multi-class
        final_conv = self.segmentation_decoder.decoder0_header[-1]
        if isinstance(final_conv, nn.Conv2d):
            nn.init.normal_(final_conv.weight, std=0.01)
            nn.init.constant_(final_conv.bias, 0)

    def create_upsampling_branch(self, num_classes: int) -> nn.Module:
        """Create upsampling branch for multi-class segmentation."""
        bottleneck_upsampler = nn.ConvTranspose2d(
            in_channels=self.embed_dim,
            out_channels=self.bottleneck_dim,
            kernel_size=2,
            stride=2,
            padding=0,
            output_padding=0,
        )
        decoder3_upsampler = nn.Sequential(
            Conv2DBlock(self.bottleneck_dim * 2, self.bottleneck_dim, dropout=self.drop_rate),
            Conv2DBlock(self.bottleneck_dim, self.bottleneck_dim, dropout=self.drop_rate),
            Conv2DBlock(self.bottleneck_dim, self.bottleneck_dim, dropout=self.drop_rate),
            nn.ConvTranspose2d(
                in_channels=self.bottleneck_dim,
                out_channels=256,
                kernel_size=2,
                stride=2,
                padding=0,
                output_padding=0,
            ),
        )
        decoder2_upsampler = nn.Sequential(
            Conv2DBlock(256 * 2, 256, dropout=self.drop_rate),
            Conv2DBlock(256, 256, dropout=self.drop_rate),
            nn.ConvTranspose2d(
                in_channels=256,
                out_channels=128,
                kernel_size=2,
                stride=2,
                padding=0,
                output_padding=0,
            ),
        )
        decoder1_upsampler = nn.Sequential(
            Conv2DBlock(128 * 2, 128, dropout=self.drop_rate),
            Conv2DBlock(128, 128, dropout=self.drop_rate),
            nn.ConvTranspose2d(
                in_channels=128,
                out_channels=64,
                kernel_size=2,
                stride=2,
                padding=0,
                output_padding=0,
            ),
        )
        decoder0_header = nn.Sequential(
            Conv2DBlock(64 * 2, 64, dropout=self.drop_rate),
            Conv2DBlock(64, 64, dropout=self.drop_rate),
            nn.Conv2d(
                in_channels=64,
                out_channels=num_classes,
                kernel_size=1,
                stride=1,
                padding=0,
            ),
        )

        decoder = nn.Sequential(
            OrderedDict(
                [
                    ("bottleneck_upsampler", bottleneck_upsampler),
                    ("decoder3_upsampler", decoder3_upsampler),
                    ("decoder2_upsampler", decoder2_upsampler),
                    ("decoder1_upsampler", decoder1_upsampler),
                    ("decoder0_header", decoder0_header),
                ]
            )
        )

        return decoder

    def _forward_upsample(
        self,
        images: torch.Tensor,
        f1: torch.Tensor,
        f2: torch.Tensor,
        f3: torch.Tensor,
        f4: torch.Tensor,
        branch_decoder: nn.Sequential,
    ) -> torch.Tensor:
        b4 = branch_decoder.bottleneck_upsampler(f4)
        b3 = self.decoder3(f3)
        b3 = branch_decoder.decoder3_upsampler(torch.cat([b3, b4], dim=1))

        b2 = self.decoder2(f2)
        b2 = branch_decoder.decoder2_upsampler(torch.cat([b2, b3], dim=1))

        b1 = self.decoder1(f1)
        b1 = branch_decoder.decoder1_upsampler(torch.cat([b1, b2], dim=1))

        b0 = self.decoder0(images)
        branch_output = branch_decoder.decoder0_header(torch.cat([b0, b1], dim=1))

        return branch_output

    def forward(self, images, magnification='40x'):
        out_dict = {}
        num_registers = 4
        features = self.encoder.get_intermediate_layers(images)
        f1, f2, f3, f4 = features

        # Determine feature map size dynamically
        num_patches = f1.shape[1] - (num_registers + 1)
        feature_size = int(np.sqrt(num_patches))

        # Reshape features to [B, C, H, W]
        f1 = f1[:, (num_registers+1):, :].permute(0, 2, 1).view(f1.shape[0], -1, feature_size, feature_size)
        f2 = f2[:, (num_registers+1):, :].permute(0, 2, 1).view(f2.shape[0], -1, feature_size, feature_size)
        f3 = f3[:, (num_registers+1):, :].permute(0, 2, 1).view(f3.shape[0], -1, feature_size, feature_size)
        f4 = f4[:, (num_registers+1):, :].permute(0, 2, 1).view(f4.shape[0], -1, feature_size, feature_size)

        # Single decoder for multi-class segmentation
        seg_logits = self._forward_upsample(
            images, f1, f2, f3, f4, self.segmentation_decoder
        )

        out_dict["segmentation"] = seg_logits  # Raw logits

        return out_dict
