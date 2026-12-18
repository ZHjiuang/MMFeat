"""
Depth-based correspondence warping for MegaDepth supervision.
"""

import torch
from kornia.utils import create_meshgrid


@torch.no_grad()
def warp_kpts(kpts0, depth0, depth1, T_0to1, K0, K1):
    """
    Warp kpts0 from image 0 to image 1 using depth maps, intrinsics, and relative pose.

    Args:
        kpts0 (torch.Tensor): [N, L, 2] - <x, y>
        depth0 (torch.Tensor): [N, H, W]
        depth1 (torch.Tensor): [N, H, W]
        T_0to1 (torch.Tensor): [N, 4, 4]
        K0 (torch.Tensor): [N, 3, 3]
        K1 (torch.Tensor): [N, 3, 3]

    Returns:
        valid_mask (torch.Tensor): [N, L]
        w_kpts0 (torch.Tensor): [N, L, 2]
    """
    kpts0_long = kpts0.round().long().clip(0, 2000 - 1)

    depth0[:, 0, :] = 0
    depth1[:, 0, :] = 0
    depth0[:, :, 0] = 0
    depth1[:, :, 0] = 0

    # Sample depth and check non-zero validity
    kpts0_depth = torch.stack(
        [depth0[i, kpts0_long[i, :, 1], kpts0_long[i, :, 0]] for i in range(kpts0.shape[0])],
        dim=0,
    )
    nonzero_mask = kpts0_depth > 0

    # Unproject to camera 0 coordinates
    kpts0_h = torch.cat([kpts0, torch.ones_like(kpts0[:, :, [0]])], dim=-1) * kpts0_depth[..., None]
    kpts0_cam = K0.inverse() @ kpts0_h.transpose(2, 1)

    # Rigid transform to camera 1 coordinates
    w_kpts0_cam = T_0to1[:, :3, :3] @ kpts0_cam + T_0to1[:, :3, [3]]

    # Project to image 1 plane
    w_kpts0_h = (K1 @ w_kpts0_cam).transpose(2, 1)
    w_kpts0 = w_kpts0_h[:, :, :2] / (w_kpts0_h[:, :, [2]] + 1e-5)

    return nonzero_mask, w_kpts0


@torch.no_grad()
def spvs_coarse(data, scale=8):
    """
    Generate coarse ground-truth correspondences from dense depth and camera poses.
    """
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape

    scale1 = scale * data['scale1'][:, None] if 'scale1' in data else scale
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    # Create coarse meshgrid in image 1 and rescale to original image resolution
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1 * w1, 2).repeat(N, 1, 1)
    grid_pt1_i = scale1 * grid_pt1_c

    # Warp bi-directionally and filter by cycle consistency
    nonzero_m1, w_pt1_i = warp_kpts(
        grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0']
    )
    nonzero_m2, w_pt1_og = warp_kpts(
        w_pt1_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1']
    )

    dist = torch.linalg.norm(grid_pt1_i - w_pt1_og, dim=-1)
    mask_mutual = (dist < 1.5) & nonzero_m1 & nonzero_m2

    batched_corrs = [
        torch.cat(
            [
                w_pt1_i[i, mask_mutual[i]] / data['scale0'][i],
                grid_pt1_i[i, mask_mutual[i]] / data['scale1'][i],
            ],
            dim=-1,
        )
        for i in range(len(mask_mutual))
    ]

    # Remove duplicate correspondences on the coarse grid
    corrs = []
    for pts in batched_corrs:
        lut_mat12 = torch.ones((h0, w0, 4), device=device, dtype=torch.float32) * -1
        lut_mat21 = torch.ones((h1, w1, 4), device=device, dtype=torch.float32) * -1
        src_pts = pts[:, :2] / scale
        tgt_pts = pts[:, 2:] / scale

        valid_bounds = (
            (src_pts[:, 0] >= 0) & (src_pts[:, 0] < w0) &
            (src_pts[:, 1] >= 0) & (src_pts[:, 1] < h0) &
            (tgt_pts[:, 0] >= 0) & (tgt_pts[:, 0] < w1) &
            (tgt_pts[:, 1] >= 0) & (tgt_pts[:, 1] < h1)
        )
        src_pts = src_pts[valid_bounds]
        tgt_pts = tgt_pts[valid_bounds]

        if len(src_pts) == 0:
            corrs.append(torch.empty((0, 4), device=device, dtype=torch.float32))
            continue

        lut_mat12[src_pts[:, 1].long(), src_pts[:, 0].long()] = torch.cat([src_pts, tgt_pts], dim=1)
        mask_valid12 = torch.all(lut_mat12 >= 0, dim=-1)
        points = lut_mat12[mask_valid12]

        src_pts, tgt_pts = points[:, :2], points[:, 2:]
        lut_mat21[tgt_pts[:, 1].long(), tgt_pts[:, 0].long()] = torch.cat([src_pts, tgt_pts], dim=1)
        mask_valid21 = torch.all(lut_mat21 >= 0, dim=-1)
        points = lut_mat21[mask_valid21]

        corrs.append(points)

    return corrs
