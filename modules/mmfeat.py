"""
Inference module for MMFeat feature extraction and matching.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.interpolator import InterpolateSparse2d
from modules.model import MMFeatModel


class MMFeat(nn.Module):
    """
    Implements the inference module for MMFeat.
    Supports sparse feature extraction and matching.
    """

    def __init__(self, model=None, weights="", top_k=10000, detection_threshold=0.02):
        super().__init__()
        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if weights:
            if isinstance(weights, str):
                print('Loading weights from: ' + weights)
                self.net = MMFeatModel().to(self.dev).eval()
                wg = torch.load(weights, map_location=self.dev)
                missing, unexpected = self.net.load_state_dict(wg, strict=True)
                print("Missing:", missing)
                print("Unexpected:", unexpected)
            else:
                model.load_state_dict(weights)
                self.net = model.to(self.dev).eval()
        else:
            self.net = model.to(self.dev).eval()

        self.top_k = top_k
        self.detection_threshold = detection_threshold
        self.interpolator = InterpolateSparse2d('bicubic')

    @torch.inference_mode()
    def detectAndCompute(self, x, top_k=None, detection_threshold=None):
        """
        Compute sparse keypoints and descriptors. Supports batched mode.

        Input:
            x -> torch.Tensor(B, C, H, W): grayscale or RGB image
            top_k -> int: keep best k features
            detection_threshold -> float: keypoint NMS detection threshold
        Returns:
            List[Dict]:
                'keypoints'   -> torch.Tensor(N, 2): keypoints (x, y)
                'scores'      -> torch.Tensor(N,): keypoint scores
                'descriptors' -> torch.Tensor(N, 64): local features
        """
        if top_k is None:
            top_k = self.top_k
        if detection_threshold is None:
            detection_threshold = self.detection_threshold
        x, rh1, rw1 = self.preprocess_tensor(x)

        B, _, _H1, _W1 = x.shape

        M1, K1, H1 = self.net(x)
        M1 = F.normalize(M1, dim=1)

        # Convert logits to heatmap and extract keypoints
        K1h = self.get_kpts_heatmap(K1)
        mkpts = self.NMS(K1h, threshold=detection_threshold, kernel_size=5)

        # Compute reliability scores
        _nearest = InterpolateSparse2d('nearest')
        _bilinear = InterpolateSparse2d('bilinear')
        scores = (_nearest(K1h, mkpts, _H1, _W1) * _bilinear(H1, mkpts, _H1, _W1)).squeeze(-1)
        scores[torch.all(mkpts == 0, dim=-1)] = -1

        # Select top-k features
        idxs = torch.argsort(-scores)
        mkpts_x = torch.gather(mkpts[..., 0], -1, idxs)[:, :top_k]
        mkpts_y = torch.gather(mkpts[..., 1], -1, idxs)[:, :top_k]
        mkpts = torch.cat([mkpts_x[..., None], mkpts_y[..., None]], dim=-1)
        scores = torch.gather(scores, -1, idxs)[:, :top_k]

        # Interpolate descriptors at keypoint positions
        feats = self.interpolator(M1, mkpts, H=_H1, W=_W1)

        # L2-Normalize descriptors
        feats = F.normalize(feats, dim=-1)

        # Rescale keypoint coordinates to input image resolution
        mkpts = mkpts * torch.tensor([rw1, rh1], device=mkpts.device).view(1, 1, -1)

        valid = scores > 0
        return [
            {'keypoints': mkpts[b][valid[b]],
             'scores': scores[b][valid[b]],
             'descriptors': feats[b][valid[b]]} for b in range(B)
        ]

    @torch.inference_mode()
    def match_mmfeat(self, img10, img20, top_k=None):
        """
        Sparse feature extractor and mutual nearest neighbor (MNN) matcher.

        Input:
            img10 -> torch.Tensor (1, C, H, W) or np.ndarray (H, W, C): grayscale or RGB image
            img20 -> torch.Tensor (1, C, H, W) or np.ndarray (H, W, C): grayscale or RGB image
            top_k -> int: keep best k features
        Returns:
            Tuple[np.ndarray, np.ndarray]: matched keypoint coordinates (N, 2) in img10 and img20
        """
        if top_k is None:
            top_k = self.top_k

        # Adaptive upscaling based on target image size 1588
        def get_upscale_factor(img, target_size=1588):
            if isinstance(img, np.ndarray):
                H, W = img.shape[:2]
            else:
                H, W = img.shape[-2:]
            max_dim = max(H, W)
            return target_size / max_dim

        scale1 = get_upscale_factor(img10)
        if isinstance(img10, np.ndarray):
            img1_upscaled = cv2.resize(img10, (0, 0), fx=scale1, fy=scale1, interpolation=cv2.INTER_AREA)
        else:
            img1_upscaled = img10

        scale2 = get_upscale_factor(img20)
        if isinstance(img20, np.ndarray):
            img2_upscaled = cv2.resize(img20, (0, 0), fx=scale2, fy=scale2, interpolation=cv2.INTER_AREA)
        else:
            img2_upscaled = img20

        img1 = self.parse_input(img1_upscaled)
        img2 = self.parse_input(img2_upscaled)

        out1 = self.detectAndCompute(img1, top_k=top_k)[0]
        out2 = self.detectAndCompute(img2, top_k=top_k)[0]

        kpts1, kpts2 = out1['keypoints'], out2['keypoints']

        if (kpts1.shape[0] == 0) or (kpts2.shape[0] == 0):
            return np.zeros((0, 2)), np.zeros((0, 2))

        idxs0, idxs1 = self.match(out1['descriptors'], out2['descriptors'], min_cossim=-1)

        # Scale keypoints back to original image size
        mkpts0_scaled = out1['keypoints'][idxs0].cpu().numpy() / scale1
        mkpts1_scaled = out2['keypoints'][idxs1].cpu().numpy() / scale2

        return mkpts0_scaled, mkpts1_scaled

    def preprocess_tensor(self, x):
        """Ensure that image dimensions are divisible by 32 to avoid aliasing artifacts."""
        if isinstance(x, np.ndarray):
            if len(x.shape) == 3:
                x = torch.tensor(x).permute(2, 0, 1)[None]
            elif len(x.shape) == 2:
                x = torch.tensor(x[..., None]).permute(2, 0, 1)[None]
            else:
                raise RuntimeError('For numpy arrays, only (H,W) or (H,W,C) format is supported.')

        if len(x.shape) != 4:
            raise RuntimeError('Input tensor needs to be in (B,C,H,W) format.')

        x = x.to(self.dev).float()

        H, W = x.shape[-2:]
        _H, _W = (H // 32) * 32, (W // 32) * 32
        rh, rw = H / _H, W / _W

        x = F.interpolate(x, (_H, _W), mode='bilinear', align_corners=False)
        return x, rh, rw

    def get_kpts_heatmap(self, kpts, softmax_temp=1.0):
        """Convert 65-channel keypoint logits into a full-resolution 2D score heatmap."""
        scores = F.softmax(kpts * softmax_temp, 1)[:, :64]
        B, _, H, W = scores.shape
        heatmap = scores.permute(0, 2, 3, 1).reshape(B, H, W, 8, 8)
        heatmap = heatmap.permute(0, 1, 3, 2, 4).reshape(B, 1, H * 8, W * 8)
        return heatmap

    def NMS(self, x, threshold=0.05, kernel_size=5):
        """Perform Non-Maximum Suppression (NMS) on the keypoint heatmap."""
        B, _, H, W = x.shape
        pad = kernel_size // 2
        local_max = nn.MaxPool2d(kernel_size=kernel_size, stride=1, padding=pad)(x)
        pos = (x == local_max) & (x > threshold)
        pos_batched = [k.nonzero()[..., 1:].flip(-1) for k in pos]

        pad_val = max([len(k) for k in pos_batched])
        pos = torch.zeros((B, pad_val, 2), dtype=torch.long, device=x.device)

        # Pad keypoints and build (B, N, 2) tensor
        for b in range(len(pos_batched)):
            pos[b, :len(pos_batched[b]), :] = pos_batched[b]

        return pos

    @torch.inference_mode()
    def match(self, feats1, feats2, min_cossim=0.82):
        """Mutual nearest neighbor matching using cosine similarity."""
        cossim = feats1 @ feats2.t()
        cossim_t = feats2 @ feats1.t()

        _, match12 = cossim.max(dim=1)
        _, match21 = cossim_t.max(dim=1)

        idx0 = torch.arange(len(match12), device=match12.device)
        mutual = match21[match12] == idx0

        if min_cossim > 0:
            cossim, _ = cossim.max(dim=1)
            good = cossim > min_cossim
            idx0 = idx0[mutual & good]
            idx1 = match12[mutual & good]
        else:
            idx0 = idx0[mutual]
            idx1 = match12[mutual]

        return idx0, idx1

    def parse_input(self, x):
        """Convert input image to normalized (B, C, H, W) tensor."""
        if len(x.shape) == 3:
            x = x[None, ...]

        if isinstance(x, np.ndarray):
            x = torch.tensor(x).permute(0, 3, 1, 2) / 255

        return x
