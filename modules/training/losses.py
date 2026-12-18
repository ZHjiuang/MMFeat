"""
Loss functions for MMFeat training.
"""

import torch
import torch.nn.functional as F

from third_party.alike_wrapper import extract_alike_kpts


def dual_softmax_loss(X, Y, temp=0.2):
    """Bidirectional dual-softmax descriptor matching loss."""
    if X.size() != Y.size() or X.dim() != 2 or Y.dim() != 2:
        raise RuntimeError('X and Y shapes must match and be 2D matrices.')

    dist_mat = (X @ Y.t()) * temp
    conf_matrix12 = F.log_softmax(dist_mat, dim=1)
    conf_matrix21 = F.log_softmax(dist_mat.t(), dim=1)

    with torch.no_grad():
        conf12 = torch.exp(conf_matrix12).max(dim=-1)[0]
        conf21 = torch.exp(conf_matrix21).max(dim=-1)[0]
        conf = conf12 * conf21

    target = torch.arange(len(X), device=X.device)
    loss = F.nll_loss(conf_matrix12, target) + F.nll_loss(conf_matrix21, target)
    return loss, conf


def alike_distill_loss(kpts, img):
    """Keypoint position distillation loss using ALIKE detections."""
    C, H, W = kpts.shape
    kpts = kpts.permute(1, 2, 0)
    img = img.permute(1, 2, 0).expand(-1, -1, 3).cpu().numpy() * 255

    with torch.no_grad():
        alike_kpts = torch.tensor(extract_alike_kpts(img), device=kpts.device)
        labels = torch.ones((H, W), dtype=torch.long, device=kpts.device) * 64  # bin 64: non-keypoint
        offsets = (((alike_kpts / 8) - (alike_kpts / 8).long()) * 8).long()
        offsets = offsets[:, 0] + 8 * offsets[:, 1]
        labels[(alike_kpts[:, 1] / 8).long(), (alike_kpts[:, 0] / 8).long()] = offsets

    kpts = kpts.view(-1, C)
    labels = labels.view(-1)

    mask = labels < 64
    idxs_pos = mask.nonzero().flatten()
    idxs_neg = (~mask).nonzero().flatten()
    perm = torch.randperm(idxs_neg.size(0), device=kpts.device)[:len(idxs_pos) // 32]
    idxs_neg = idxs_neg[perm]
    idxs = torch.cat([idxs_pos, idxs_neg])

    kpts = kpts[idxs]
    labels = labels[idxs]

    with torch.no_grad():
        predicted = kpts.max(dim=-1)[1]
        acc = (labels == predicted).float().mean()

    kpts = F.log_softmax(kpts, dim=-1)
    loss = F.nll_loss(kpts, labels, reduction='mean')
    return loss, acc


def coordinate_classification_loss(coords1, pts1, conf):
    """
    Fine coordinate offset classification loss over an 8x8 cell grid (64 bins),
    weighted by matching confidence.
    """
    with torch.no_grad():
        coords1_detached = pts1 * 8
        offsets1_detached = (coords1_detached / 8) - (coords1_detached / 8).long()
        offsets1_detached = (offsets1_detached * 8).long()
        labels1 = offsets1_detached[:, 0] + 8 * offsets1_detached[:, 1]

    coords1_log = F.log_softmax(coords1, dim=-1)

    predicted = coords1.max(dim=-1)[1]
    acc = labels1 == predicted
    acc = acc[conf > 0.1]
    acc = acc.float().mean() if len(acc) > 0 else torch.tensor(0.0, device=coords1.device)

    loss = F.nll_loss(coords1_log, labels1, reduction='none')
    conf = conf / (conf.sum() + 1e-8)
    loss = (loss * conf).sum()

    return loss * 2.0, acc


def keypoint_loss(heatmap, target):
    """Reliability map supervision using L1 loss."""
    return F.l1_loss(heatmap, target) * 3.0
