"""
Training helper utilities for synthetic batch generation and accuracy computation.
"""

import numpy as np
import torch


def make_batch(augmentor, difficulty=0.3, train=True):
    """Sample a batch of images and apply paired geometric + photometric warps."""
    img_list = augmentor.train if train else augmentor.test
    batch_images = []

    with torch.no_grad():
        for _ in range(augmentor.batch_size):
            rdidx = np.random.randint(len(img_list))
            img = (
                torch.tensor(img_list[rdidx], dtype=torch.float32)
                .permute(2, 0, 1)
                .to(augmentor.device)
                .unsqueeze(0)
            )
            batch_images.append(img)

        batch_images = torch.cat(batch_images)
        p1, H1 = augmentor(batch_images, difficulty)
        p2, H2 = augmentor(batch_images, difficulty, TPS=True, prob_deformation=0.7)

    return p1, p2, H1, H2


def get_corresponding_pts(p1, p2, H, H2, augmentor, h, w, crop=None):
    """Compute coarse ground-truth correspondences for synthetic warped image pairs."""
    negatives, positives = [], []

    with torch.no_grad():
        rh, rw = p1.shape[-2:]
        ratio = torch.tensor([rw / w, rh / h], device=p1.device)

        H, mask1 = H
        H2, src, W, A, mask2 = H2

        x, y = torch.meshgrid(
            torch.arange(w, device=p1.device),
            torch.arange(h, device=p1.device),
            indexing='xy',
        )
        mesh = torch.cat([x.unsqueeze(-1), y.unsqueeze(-1)], dim=-1)
        target_pts = mesh.view(-1, 2) * ratio

        for batch_idx in range(len(p1)):
            T = (
                H[batch_idx],
                H2[batch_idx],
                src[batch_idx].unsqueeze(0),
                W[batch_idx].unsqueeze(0),
                A[batch_idx].unsqueeze(0),
            )
            src_pts = augmentor.get_correspondences(target_pts, T)
            tgt_pts = target_pts

            # Filter out-of-bounds pixels
            mask_valid = (
                (src_pts[:, 0] >= 0) & (src_pts[:, 1] >= 0) &
                (src_pts[:, 0] < rw) & (src_pts[:, 1] < rh)
            )
            negatives.append(tgt_pts[~mask_valid])
            tgt_pts = tgt_pts[mask_valid]
            src_pts = src_pts[mask_valid]

            # Filter invalid warped pixels
            mask_valid = (
                mask1[batch_idx, src_pts[:, 1].long(), src_pts[:, 0].long()] &
                mask2[batch_idx, tgt_pts[:, 1].long(), tgt_pts[:, 0].long()]
            )
            tgt_pts = tgt_pts[mask_valid]
            src_pts = src_pts[mask_valid]

            if crop is not None:
                rnd_idx = torch.randperm(len(src_pts), device=src_pts.device)[:crop]
                src_pts = src_pts[rnd_idx]
                tgt_pts = tgt_pts[rnd_idx]

            src_pts = src_pts / ratio
            tgt_pts = tgt_pts / ratio

            padto = 10 if crop is not None else 2
            mask_valid1 = (
                (src_pts[:, 0] >= padto) & (src_pts[:, 1] >= padto) &
                (src_pts[:, 0] < (w - padto)) & (src_pts[:, 1] < (h - padto))
            )
            mask_valid2 = (
                (tgt_pts[:, 0] >= padto) & (tgt_pts[:, 1] >= padto) &
                (tgt_pts[:, 0] < (w - padto)) & (tgt_pts[:, 1] < (h - padto))
            )
            mask_valid = mask_valid1 & mask_valid2
            tgt_pts = tgt_pts[mask_valid]
            src_pts = src_pts[mask_valid]

            # Remove repeated correspondences on the coarse grid
            lut_mat = torch.ones((h, w, 4), device=src_pts.device, dtype=src_pts.dtype) * -1
            if len(src_pts) > 0:
                lut_mat[src_pts[:, 1].long(), src_pts[:, 0].long()] = torch.cat([src_pts, tgt_pts], dim=1)
                mask_valid = torch.all(lut_mat >= 0, dim=-1)
                points = lut_mat[mask_valid]
            else:
                points = torch.empty((0, 4), device=src_pts.device, dtype=src_pts.dtype)
            positives.append(points)

    return negatives, positives


def check_accuracy(X, Y):
    """Compute top-1 nearest-neighbor matching accuracy between paired descriptors."""
    with torch.no_grad():
        dist_mat = X @ Y.t()
        nn = torch.argmax(dist_mat, dim=1)
        correct = nn == torch.arange(len(X), device=X.device)
        return correct.sum().item() / len(X)
