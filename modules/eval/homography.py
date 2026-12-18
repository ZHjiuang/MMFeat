"""
Unified Homography Evaluation Metrics for MMFeat.

Combines the metric computation pipelines for multi-modal homography benchmarks,
including:
  - Corner reprojection mean distance and Homography AUC (@ 1, 3, 5, 7, 10, 15, 20 px)
  - Matching accuracy (@ 1, 3, 5 px, micro & macro)
  - Precision (@ 3 px, micro & macro)
  - Keypoint repeatability (@ 3 px, mutual nearest neighbor via cKDTree)
  - Inlier mean reprojection error under ground-truth homography

Dataset loading is intentionally decoupled: callers provide matched keypoints or
pre-assembled scene pair lists.
"""

from collections import defaultdict

import cv2
import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm

_TRAPZ = getattr(np, 'trapezoid', np.trapz)


def order_corners(corners):
    """Order 4 corner points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = corners.sum(axis=1)
    rect[0] = corners[np.argmin(s)]
    rect[2] = corners[np.argmax(s)]

    diff = np.diff(corners, axis=1)
    rect[1] = corners[np.argmin(diff)]
    rect[3] = corners[np.argmax(diff)]
    return rect


def error_auc(errors, thresholds=(1, 3, 5, 7, 10, 15, 20)):
    """Compute Area Under the Recall Curve (AUC) at given pixel error thresholds."""
    errors = [0] + sorted(list(errors))
    recall = list(np.linspace(0, 1, len(errors)))

    aucs = []
    for thr in thresholds:
        last_index = np.searchsorted(errors, thr)
        y = recall[:last_index] + [recall[last_index - 1]]
        x = errors[:last_index] + [thr]
        aucs.append(float(_TRAPZ(y, x) / thr))

    return {f'auc@{t}': auc for t, auc in zip(thresholds, aucs)}


def compute_mean_distance(real_H, pred_H, height, width, invert_h=False):
    """
    Compute mean Euclidean corner reprojection distance between ground-truth
    and estimated homographies.

    Args:
        real_H: (3, 3) ground-truth homography.
        pred_H: (3, 3) estimated homography.
        height: image height.
        width: image width.
        invert_h: if True, invert both homographies before warping corners
            (for datasets where H maps img1 -> img0).
    """
    corners = np.array(
        [
            [0, 0, 1],
            [width - 1, 0, 1],
            [0, height - 1, 1],
            [width - 1, height - 1, 1],
        ],
        dtype=np.float64,
    )

    real_H = np.asarray(real_H, dtype=np.float64)
    pred_H = np.asarray(pred_H, dtype=np.float64)
    if invert_h:
        real_H = np.linalg.inv(real_H)
        pred_H = np.linalg.inv(pred_H)

    real_warped = np.dot(corners, real_H.T)
    real_warped = real_warped[:, :2] / np.where(
        np.abs(real_warped[:, 2:]) < 1e-7, 1e-7, real_warped[:, 2:]
    )

    pred_warped = np.dot(corners, pred_H.T)
    pred_warped = pred_warped[:, :2] / np.where(
        np.abs(pred_warped[:, 2:]) < 1e-7, 1e-7, pred_warped[:, 2:]
    )

    real_warped = order_corners(real_warped)
    pred_warped = order_corners(pred_warped)
    return float(np.mean(np.linalg.norm(real_warped - pred_warped, axis=1)))


def compute_matching_accuracy(src_pts, dst_pts, H, thresholds=(1, 3, 5)):
    """
    Compute matching accuracy at pixel thresholds under ground-truth homography H
    (where H maps src_pts -> dst_pts).
    """
    src_pts = np.asarray(src_pts, dtype=np.float64)
    dst_pts = np.asarray(dst_pts, dtype=np.float64)
    n = src_pts.shape[0]
    if n == 0:
        return [0.0 for _ in thresholds], 0

    src_h = np.hstack([src_pts, np.ones((n, 1), dtype=np.float64)])
    proj = np.asarray(H, dtype=np.float64) @ src_h.T
    denom = np.where(np.abs(proj[2, :]) < 1e-7, 1e-7, proj[2, :])
    proj = (proj[:2, :] / denom).T

    distances = np.linalg.norm(proj - dst_pts, axis=1)
    accuracies = [float(np.sum(distances <= thr) / n) for thr in thresholds]
    return accuracies, int(n)


def compute_precision(src_pts, dst_pts, H, threshold=3.0):
    """
    Compute match precision (inlier ratio) under ground-truth homography H
    (where H maps src_pts -> dst_pts).

    Returns:
        (precision, num_correct, num_matches)
    """
    src_pts = np.asarray(src_pts, dtype=np.float64)
    dst_pts = np.asarray(dst_pts, dtype=np.float64)
    n = src_pts.shape[0]
    if n == 0:
        return 0.0, 0, 0

    src_h = np.hstack([src_pts, np.ones((n, 1), dtype=np.float64)])
    proj_h = (np.asarray(H, dtype=np.float64) @ src_h.T).T
    denom = np.where(np.abs(proj_h[:, 2:3]) < 1e-7, 1e-7, proj_h[:, 2:3])
    proj = proj_h[:, :2] / denom

    distances = np.linalg.norm(proj - dst_pts, axis=1)
    num_correct = int(np.sum(distances <= threshold))
    return float(num_correct / n), num_correct, int(n)


def compute_repeatability(kpts0, kpts1, H, shape0, shape1, threshold=3.0, border_margin=3):
    """
    Compute mutual-nearest-neighbor keypoint repeatability under ground-truth
    homography H (where H maps kpts0 -> kpts1).

    Returns:
        (repeatability, n_repeated, min_visible)
    """
    kpts0 = np.asarray(kpts0, dtype=np.float64)
    kpts1 = np.asarray(kpts1, dtype=np.float64)
    if len(kpts0) == 0 or len(kpts1) == 0:
        return 0.0, 0, 0

    H0, W0 = shape0[:2]
    H1, W1 = shape1[:2]
    H = np.asarray(H, dtype=np.float64)

    # Project kpts0 to image 1 and keep points inside valid border
    kpts0_h = np.hstack([kpts0, np.ones((len(kpts0), 1), dtype=np.float64)])
    proj0_h = (H @ kpts0_h.T).T
    proj0 = proj0_h[:, :2] / np.where(np.abs(proj0_h[:, 2:3]) < 1e-7, 1e-7, proj0_h[:, 2:3])
    val0 = (
        (proj0[:, 0] >= border_margin) & (proj0[:, 0] < W1 - border_margin) &
        (proj0[:, 1] >= border_margin) & (proj0[:, 1] < H1 - border_margin)
    )
    kpts0_vis = proj0[val0]

    # Project kpts1 to image 0 via H^-1 and keep points inside valid border
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return 0.0, 0, 0

    kpts1_h = np.hstack([kpts1, np.ones((len(kpts1), 1), dtype=np.float64)])
    proj1_h = (H_inv @ kpts1_h.T).T
    proj1 = proj1_h[:, :2] / np.where(np.abs(proj1_h[:, 2:3]) < 1e-7, 1e-7, proj1_h[:, 2:3])
    val1 = (
        (proj1[:, 0] >= border_margin) & (proj1[:, 0] < W0 - border_margin) &
        (proj1[:, 1] >= border_margin) & (proj1[:, 1] < H0 - border_margin)
    )
    kpts1_vis = kpts1[val1]

    n0, n1 = len(kpts0_vis), len(kpts1_vis)
    min_vis = min(n0, n1)
    if min_vis == 0:
        return 0.0, 0, 0

    # Mutual nearest neighbor matching via cKDTree
    tree1 = cKDTree(kpts1_vis)
    _, idx01 = tree1.query(kpts0_vis, distance_upper_bound=threshold)

    tree0 = cKDTree(kpts0_vis)
    _, idx10 = tree0.query(kpts1_vis, distance_upper_bound=threshold)

    valid0 = idx01 < n1
    matched1 = idx01[valid0]
    is_mnn = idx10[matched1] == np.where(valid0)[0]
    n_repeated = int(np.sum(is_mnn))

    return float(n_repeated / min_vis), n_repeated, int(min_vis)


def compute_reprojection_error(src_pts, dst_pts, H, inliers):
    """
    Compute mean Euclidean reprojection error over RANSAC inliers under
    ground-truth homography H (where H maps src_pts -> dst_pts).
    """
    if inliers is None or len(src_pts) == 0:
        return float('nan')

    inlier_mask = np.asarray(inliers).ravel() == 1
    if np.sum(inlier_mask) == 0:
        return float('nan')

    pts_src = np.asarray(src_pts[inlier_mask], dtype=np.float64)
    pts_dst = np.asarray(dst_pts[inlier_mask], dtype=np.float64)

    n = pts_src.shape[0]
    pts_src_h = np.hstack([pts_src, np.ones((n, 1), dtype=np.float64)])
    proj_h = (np.asarray(H, dtype=np.float64) @ pts_src_h.T).T
    denom = np.where(np.abs(proj_h[:, 2:3]) < 1e-7, 1e-7, proj_h[:, 2:3])
    proj = proj_h[:, :2] / denom

    distances = np.linalg.norm(proj - pts_dst, axis=1)
    return float(np.mean(distances))


def evaluate_homography_pair(
    mkpts0,
    mkpts1,
    real_H,
    shape0,
    shape1=None,
    raw_kpts0=None,
    raw_kpts1=None,
    ransac_thres=3.0,
    h_direction='0to1',
    precision_thr=3.0,
    repeatability_thr=3.0,
    acc_thresholds=(1, 3, 5),
):
    """
    Estimate homography via USAC-MAGSAC and compute all pairwise metrics.

    Args:
        mkpts0: (N, 2) matched keypoints in image 0.
        mkpts1: (N, 2) matched keypoints in image 1.
        real_H: (3, 3) ground-truth homography.
        shape0: (H, W) or (H, W, C) shape of image 0.
        shape1: optional shape of image 1 (defaults to shape0).
        raw_kpts0: optional (M0, 2) all detected keypoints in image 0 for repeatability.
        raw_kpts1: optional (M1, 2) all detected keypoints in image 1 for repeatability.
        ransac_thres: RANSAC reprojection threshold in pixels.
        h_direction: '0to1' if real_H maps img0 -> img1, or '1to0' if real_H maps img1 -> img0.
        precision_thr: pixel threshold for precision.
        repeatability_thr: pixel threshold for repeatability.
        acc_thresholds: pixel thresholds for matching accuracy.

    Returns:
        dict containing pairwise evaluation metrics.
    """
    if h_direction not in ('0to1', '1to0'):
        raise ValueError(f"Unsupported h_direction: {h_direction}. Expected '0to1' or '1to0'.")

    if shape1 is None:
        shape1 = shape0

    mkpts0 = np.asarray(mkpts0, dtype=np.float32).reshape(-1, 2)
    mkpts1 = np.asarray(mkpts1, dtype=np.float32).reshape(-1, 2)
    H0, W0 = shape0[:2]

    if h_direction == '0to1':
        src_pts, dst_pts = mkpts0, mkpts1
        rep_kpts_src = raw_kpts0 if (raw_kpts0 is not None and len(raw_kpts0) > 0) else mkpts0
        rep_kpts_dst = raw_kpts1 if (raw_kpts1 is not None and len(raw_kpts1) > 0) else mkpts1
        rep_shape_src, rep_shape_dst = shape0, shape1
        invert_h = False
    else:
        src_pts, dst_pts = mkpts1, mkpts0
        rep_kpts_src = raw_kpts1 if (raw_kpts1 is not None and len(raw_kpts1) > 0) else mkpts1
        rep_kpts_dst = raw_kpts0 if (raw_kpts0 is not None and len(raw_kpts0) > 0) else mkpts0
        rep_shape_src, rep_shape_dst = shape1, shape0
        invert_h = True

    # Homography estimation
    pred_H, inliers = None, None
    mean_dist = float('inf')
    if len(src_pts) >= 4:
        try:
            pred_H, inliers = cv2.findHomography(
                src_pts,
                dst_pts,
                cv2.USAC_MAGSAC,
                ransacReprojThreshold=ransac_thres,
                maxIters=10000,
                confidence=0.995,
            )
            if pred_H is not None:
                mean_dist = compute_mean_distance(real_H, pred_H, H0, W0, invert_h=invert_h)
        except Exception:
            pred_H = None
            inliers = None
            mean_dist = float('inf')

    # Precision and repeatability (independent of RANSAC failure)
    precision, n_correct_gt, n_matches = compute_precision(
        src_pts, dst_pts, real_H, threshold=precision_thr
    )
    repeatability, n_repeated, min_vis = compute_repeatability(
        rep_kpts_src, rep_kpts_dst, real_H, rep_shape_src, rep_shape_dst, threshold=repeatability_thr
    )

    if pred_H is None:
        matching_accuracy = [0.0 for _ in acc_thresholds]
        n_valid_matches = 0
        reprojection_error = float('nan')
        failed = True
    else:
        matching_accuracy, n_valid_matches = compute_matching_accuracy(
            src_pts, dst_pts, real_H, thresholds=acc_thresholds
        )
        reprojection_error = compute_reprojection_error(src_pts, dst_pts, real_H, inliers)
        failed = False

    return {
        'pred_H': pred_H,
        'failed': failed,
        'mean_dist': mean_dist,
        'matching_accuracy': matching_accuracy,
        'n_valid_matches': n_valid_matches,
        'reprojection_error': reprojection_error,
        'precision': precision,
        'n_correct_gt': n_correct_gt,
        'n_matches': n_matches,
        'repeatability': repeatability,
        'n_repeated': n_repeated,
        'min_vis': min_vis,
    }


def aggregate_pair_metrics(
    pair_results,
    auc_thresholds=(1, 3, 5, 7, 10, 15, 20),
    acc_thresholds=(1, 3, 5),
):
    """Aggregate pairwise homography metrics across a scene or dataset."""
    num_pairs = len(pair_results)
    if num_pairs == 0:
        return {}

    mean_dist_all = np.array([r['mean_dist'] for r in pair_results], dtype=np.float64)
    auc_dict = error_auc(mean_dist_all, thresholds=auc_thresholds)
    homography_auc = {k: v * 100.0 for k, v in auc_dict.items()}

    finite_dist = mean_dist_all[np.isfinite(mean_dist_all)]
    average_mean_dist = float(np.mean(finite_dist)) if len(finite_dist) > 0 else float('nan')

    total_correct_matches = np.zeros(len(acc_thresholds), dtype=np.float64)
    all_accuracies_sum = np.zeros(len(acc_thresholds), dtype=np.float64)
    total_valid_matches = 0

    for r in pair_results:
        acc = np.asarray(r['matching_accuracy'], dtype=np.float64)
        n = r['n_valid_matches']
        total_correct_matches += acc * n
        total_valid_matches += n
        all_accuracies_sum += acc

    average_matching_accuracy = (
        (total_correct_matches / total_valid_matches).tolist()
        if total_valid_matches > 0
        else [0.0 for _ in acc_thresholds]
    )
    average_matching_nums = float(total_valid_matches / num_pairs)
    average_accuracies_array = (all_accuracies_sum / num_pairs).tolist()
    average_matching_accuracy_nums = (total_correct_matches / num_pairs).tolist()

    precisions = [r['precision'] for r in pair_results]
    repeatabilities = [r['repeatability'] for r in pair_results]
    total_correct_gt = sum(r['n_correct_gt'] for r in pair_results)
    total_matches = sum(r['n_matches'] for r in pair_results)

    precision_macro = float(np.mean(precisions))
    precision_micro = float(total_correct_gt / total_matches) if total_matches > 0 else 0.0
    repeatability_macro = float(np.mean(repeatabilities))

    reproj_err_all = np.array([r['reprojection_error'] for r in pair_results], dtype=np.float64)
    valid_reproj_err = reproj_err_all[np.isfinite(reproj_err_all)]
    average_reprojection_error = (
        float(np.mean(valid_reproj_err)) if len(valid_reproj_err) > 0 else float('nan')
    )

    return {
        'total_samples': num_pairs,
        'failed_count': sum(1 for r in pair_results if r['failed']),
        'homography_auc': homography_auc,
        'average_mean_dist': average_mean_dist,
        'average_matching_accuracy': average_matching_accuracy,
        'average_matching_nums': average_matching_nums,
        'average_accuracies_array': average_accuracies_array,
        'average_matching_accuracy_nums': average_matching_accuracy_nums,
        'precision_macro': precision_macro,
        'precision_micro': precision_micro,
        'repeatability_macro': repeatability_macro,
        'average_reprojection_error': average_reprojection_error,
    }


def evaluate_homography_scenes(
    matcher_fn,
    scene_pairs,
    ransac_thres=3.0,
    h_direction='0to1',
    auc_thresholds=(1, 3, 5, 7, 10, 15, 20),
    acc_thresholds=(1, 3, 5),
    precision_thr=3.0,
    repeatability_thr=3.0,
    scene_group_fn=None,
):
    """
    Evaluate a matcher across pre-loaded multi-scene image pairs.

    Args:
        matcher_fn: callable(img0, img1) -> (mkpts0, mkpts1) or (mkpts0, mkpts1, raw_kpts0, raw_kpts1).
        scene_pairs: dict mapping scene_name -> list of pair dicts, each containing:
            'im0': np.ndarray (H, W, C) or image file path,
            'im1': np.ndarray (H, W, C) or image file path,
            'H': (3, 3) ground-truth homography matrix.
        ransac_thres: RANSAC reprojection threshold in pixels.
        h_direction: '0to1' (H maps im0 -> im1) or '1to0' (H maps im1 -> im0).
        auc_thresholds: pixel thresholds for Homography AUC.
        acc_thresholds: pixel thresholds for matching accuracy.
        precision_thr: pixel threshold for precision.
        repeatability_thr: pixel threshold for repeatability.
        scene_group_fn: optional callable(scene_name) -> group_name to average AUC across scene groups.

    Returns:
        dict with 'scenes', 'grouped_auc' (if scene_group_fn provided), and 'overall'.
    """
    scene_metrics = {}
    all_pair_results = []

    for scene_name, pairs in scene_pairs.items():
        pair_results = []
        for pair in tqdm(pairs, desc=f"Evaluating {scene_name}", smoothing=0.1):
            im0 = cv2.imread(pair['im0']) if isinstance(pair['im0'], str) else pair['im0']
            im1 = cv2.imread(pair['im1']) if isinstance(pair['im1'], str) else pair['im1']
            if im0 is None or im1 is None:
                raise FileNotFoundError(f"Failed to load image pair in scene '{scene_name}'.")

            match_out = matcher_fn(im0, im1)
            if len(match_out) == 4:
                mkpts0, mkpts1, raw_kpts0, raw_kpts1 = match_out
            else:
                mkpts0, mkpts1 = match_out
                raw_kpts0, raw_kpts1 = None, None

            result = evaluate_homography_pair(
                mkpts0=mkpts0,
                mkpts1=mkpts1,
                real_H=pair['H'],
                shape0=im0.shape,
                shape1=im1.shape,
                raw_kpts0=raw_kpts0,
                raw_kpts1=raw_kpts1,
                ransac_thres=ransac_thres,
                h_direction=h_direction,
                precision_thr=precision_thr,
                repeatability_thr=repeatability_thr,
                acc_thresholds=acc_thresholds,
            )
            pair_results.append(result)

        scene_metrics[scene_name] = aggregate_pair_metrics(
            pair_results,
            auc_thresholds=auc_thresholds,
            acc_thresholds=acc_thresholds,
        )
        all_pair_results.extend(pair_results)

    grouped_auc = {}
    if scene_group_fn is not None:
        groups = defaultdict(list)
        for scene_name, metrics in scene_metrics.items():
            group_name = scene_group_fn(scene_name)
            auc_vec = np.array([metrics['homography_auc'][f'auc@{t}'] for t in auc_thresholds])
            groups[group_name].append(auc_vec)
        for group_name, vecs in groups.items():
            mean_vec = np.mean(vecs, axis=0)
            grouped_auc[group_name] = {
                f'auc@{t}': float(val) for t, val in zip(auc_thresholds, mean_vec)
            }

    overall = aggregate_pair_metrics(
        all_pair_results,
        auc_thresholds=auc_thresholds,
        acc_thresholds=acc_thresholds,
    )

    return {
        'scenes': scene_metrics,
        'grouped_auc': grouped_auc,
        'overall': overall,
    }
