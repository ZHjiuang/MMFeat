"""
MMFeat Network Architecture.
Integrates LightweightASPP and DeepSeparationBlock with Squeeze-and-Excitation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicLayer(nn.Module):
    """
    Basic Convolutional Layer: Conv2d -> BatchNorm -> ReLU
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, bias=False):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, stride=stride, dilation=dilation, bias=bias),
            nn.BatchNorm2d(out_channels, affine=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layer(x)


class LightweightASPP(nn.Module):
    """
    Lightweight Atrous Spatial Pyramid Pooling (ASPP).
    Combines depthwise separable convolutions to capture multi-scale global context
    with minimal parameter overhead.
    """

    def __init__(self, in_channels, out_channels, dilations=None):
        super(LightweightASPP, self).__init__()
        if dilations is None:
            dilations = [1, 4, 8, 12]

        # Branch 1: 1x1 convolution to preserve fine-grained local details
        self.b1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # Branches 2, 3, 4: 3x3 depthwise separable convolutions with different dilation rates
        self.b2 = self._build_aspp_branch(in_channels, out_channels, dilations[1])
        self.b3 = self._build_aspp_branch(in_channels, out_channels, dilations[2])
        self.b4 = self._build_aspp_branch(in_channels, out_channels, dilations[3])

        # Projection layer to fuse the 4 branches back to the target channel dimension
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 4, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def _build_aspp_branch(self, in_channels, out_channels, dilation):
        padding = dilation
        return nn.Sequential(
            # Spatial feature extraction: dilated depthwise convolution
            nn.Conv2d(in_channels, in_channels, 3, padding=padding, dilation=dilation, groups=in_channels, bias=False),
            # Cross-channel interaction: pointwise convolution
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        feat1 = self.b1(x)
        feat2 = self.b2(x)
        feat3 = self.b3(x)
        feat4 = self.b4(x)

        out = torch.cat([feat1, feat2, feat3, feat4], dim=1)
        return self.project(out)


class SqueezeExcitation(nn.Module):
    """
    Squeeze-and-Excitation (SE) channel attention module.
    """

    def __init__(self, in_channels, se_channels=None):
        super(SqueezeExcitation, self).__init__()
        if se_channels is None:
            se_channels = max(1, in_channels // 4)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, se_channels, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(se_channels, in_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        se = self.avgpool(x)
        se = self.fc1(se)
        se = self.relu(se)
        se = self.fc2(se)
        se = self.sigmoid(se)
        return x * se


class DeepSeparationBlock(nn.Module):
    """
    Depthwise-Separable Convolutional Block with Squeeze-and-Excitation.
    """

    def __init__(self, in_channels, out_channels, expansion=6, kernel_size=3, stride=1, use_se=True, se_ratio=4):
        super(DeepSeparationBlock, self).__init__()
        # Use residual connection when input/output channels match and spatial resolution is unchanged
        self.use_res_connect = stride == 1 and in_channels == out_channels

        hidden_channels = in_channels * expansion
        padding = (kernel_size - 1) // 2

        # 1. Pointwise convolution (channel expansion)
        self.pconv1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.Hardswish(inplace=True)
        )
        # 2. Depthwise convolution (spatial feature extraction)
        self.dconv = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=kernel_size,
                      stride=stride, padding=padding, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.Hardswish(inplace=True)
        )

        # Squeeze-and-Excitation attention module
        if use_se:
            self.se = SqueezeExcitation(hidden_channels, hidden_channels // se_ratio)
        else:
            self.se = None

        # 3. Pointwise convolution (channel projection)
        self.pconv2 = nn.Sequential(
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        out = self.pconv1(x)
        out = self.dconv(out)
        if self.se is not None:
            out = self.se(out)
        out = self.pconv2(out)

        if self.use_res_connect:
            return x + out
        else:
            return out


class MMFeatModel(nn.Module):
    """
    MMFeat feature detection and description network.
    """

    def __init__(self):
        super().__init__()
        self.norm = nn.InstanceNorm2d(1)

        # CNN Backbone & Heads
        self.skip1 = nn.Sequential(
            nn.AvgPool2d(4, stride=4),
            nn.Conv2d(1, 24, 1, stride=1, padding=0)
        )

        # Block 1 & 2
        self.block1 = nn.Sequential(
            BasicLayer(1, 4, stride=1),
            BasicLayer(4, 8, stride=2),
            BasicLayer(8, 8, stride=1),
            BasicLayer(8, 24, stride=2),
        )

        self.block2 = nn.Sequential(
            BasicLayer(24, 24, stride=1),
            BasicLayer(24, 24, stride=1),
        )

        # Block 3
        self.block3 = nn.Sequential(
            BasicLayer(24, 64, stride=2),
            BasicLayer(64, 64, stride=1),
            DeepSeparationBlock(64, 64, stride=1),
        )

        # Block 4
        self.block4 = nn.Sequential(
            DeepSeparationBlock(64, 64, stride=2),
            DeepSeparationBlock(64, 64, stride=1),
            DeepSeparationBlock(64, 64, stride=1),
        )

        # Block 5
        self.block5 = nn.Sequential(
            DeepSeparationBlock(64, 128, stride=2),
            DeepSeparationBlock(128, 128, stride=1),
            DeepSeparationBlock(128, 128, stride=1),
            DeepSeparationBlock(128, 64, stride=1),
        )

        # Feature Fusion
        self.block_fusion = nn.Sequential(
            DeepSeparationBlock(64, 64, stride=1),
            DeepSeparationBlock(64, 64, stride=1),
            DeepSeparationBlock(64, 64, stride=1)
        )

        # Lightweight ASPP
        self.aspp = LightweightASPP(64, 64, dilations=[1, 2, 4, 6])

        # Heatmap Head
        self.heatmap_head = nn.Sequential(
            DeepSeparationBlock(64, 64, stride=1),
            DeepSeparationBlock(64, 64, stride=1),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()
        )

        # Keypoint Head
        self.keypoint_head = nn.Sequential(
            BasicLayer(64, 64, 1, padding=0),
            BasicLayer(64, 64, 1, padding=0),
            BasicLayer(64, 64, 1, padding=0),
            nn.Conv2d(64, 65, 1),
        )

        # Fine Matcher MLP
        self.fine_matcher = nn.Sequential(
            nn.Linear(128, 512),
            nn.BatchNorm1d(512, affine=False),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512, affine=False),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512, affine=False),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512, affine=False),
            nn.ReLU(inplace=True),
            nn.Linear(512, 64),
        )

    def _unfold2d(self, x, ws=2):
        """
        Unfold tensor in 2D with desired window size (ws) and concatenate the channels.
        """
        B, C, H, W = x.shape
        x = x.unfold(2, ws, ws).unfold(3, ws, ws) \
            .reshape(B, C, H // ws, W // ws, ws ** 2)
        return x.permute(0, 1, 4, 2, 3).reshape(B, -1, H // ws, W // ws)

    def forward(self, x):
        """
        Input:
            x -> torch.Tensor(B, C, H, W): grayscale or RGB images
        Returns:
            feats     -> torch.Tensor(B, 64, H/8, W/8): dense local features
            keypoints -> torch.Tensor(B, 65, H/8, W/8): keypoint logit map
            heatmap   -> torch.Tensor(B,  1, H/8, W/8): reliability map
        """
        with torch.no_grad():
            x = x.mean(dim=1, keepdim=True)
            x = self.norm(x)

        # Main backbone
        x1 = self.block1(x)
        x2 = self.block2(x1 + self.skip1(x))
        x3 = self.block3(x2)
        x4 = self.block4(x3)
        x5 = self.block5(x4)

        # Pyramid fusion
        x4 = F.interpolate(x4, (x3.shape[-2], x3.shape[-1]), mode='bilinear', align_corners=True)
        x5 = F.interpolate(x5, (x3.shape[-2], x3.shape[-1]), mode='bilinear', align_corners=True)

        # 1. Sum features across the three pyramid scales
        fused_raw = x3 + x4 + x5
        # 2. Extract multi-scale contextual features via Lightweight ASPP
        aspp_feats = self.aspp(fused_raw)
        # 3. Residual connection and final feature refinement
        feats = self.block_fusion(aspp_feats + fused_raw)

        # Heads
        heatmap = self.heatmap_head(feats)
        keypoints = self.keypoint_head(self._unfold2d(x, ws=8))

        return feats, keypoints, heatmap
