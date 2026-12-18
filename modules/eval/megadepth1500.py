"""
MegaDepth-1500 relative pose estimation benchmark for MMFeat.
"""

import argparse
import copy
import csv
import json
import os
import time

import cv2
import numpy as np
import poselib
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from modules.dataset.megadepth.megadepth import find_image_file_case_insensitive
from modules.mmfeat import MMFeat

np.set_printoptions(suppress=True)

_TRAPZ = getattr(np, 'trapezoid', np.trapz)


class MegaDepth1500(Dataset):
    """
    MegaDepth-1500 dataloader with pre-formatted camera poses and metadata JSON.
    """

    def __init__(self, json_file, root_dir, image_type, max_length=None):
        with open(json_file, 'r') as f:
            self.data = json.load(f)

        self.root_dir = root_dir
        self.image_type = image_type

        if not os.path.exists(self.root_dir):
            raise RuntimeError(f"Dataset directory does not exist: {self.root_dir}")

        if max_length is not None:
            self.data = self.data[:max_length]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data = copy.deepcopy(self.data[idx])

        h1, w1 = data['size0_hw']
        h2, w2 = data['size1_hw']

        image0_path = find_image_file_case_insensitive(
            os.path.join(self.root_dir, 'zl548', data['pair_names'][0])
        )
        image1_path = find_image_file_case_insensitive(
            os.path.join(self.root_dir, self.image_type, data['pair_names'][1])
        )

        raw0 = cv2.imread(image0_path)
        raw1 = cv2.imread(image1_path)
        if raw0 is None:
            raise FileNotFoundError(f"Failed to load image: {image0_path}")
        if raw1 is None:
            raise FileNotFoundError(f"Failed to load image: {image1_path}")

        image0 = cv2.resize(raw0, (w1, h1))
        image1 = cv2.resize(raw1, (w2, h2))

        data['image0'] = torch.tensor(image0.astype(np.float32) / 255.0).permute(2, 0, 1)
        data['image1'] = torch.tensor(image1.astype(np.float32) / 255.0).permute(2, 0, 1)

        skip_keys = (
            'dataset_name', 'scene_id', 'pair_id', 'pair_names',
            'size0_hw', 'size1_hw', 'image0', 'image1',
        )
        for k, v in data.items():
            if k not in skip_keys:
                data[k] = torch.tensor(np.array(v, dtype=np.float32))

        return data


def relative_pose_error(T_0to1, R, t, ignore_gt_t_thr=0.0):
    """Compute translation and rotation angular errors in degrees."""
    t_gt = T_0to1[:3, 3]
    n = np.linalg.norm(t) * np.linalg.norm(t_gt)

    if np.linalg.norm(t_gt) < ignore_gt_t_thr or n < 1e-10:
        t_err = 0.0
    else:
        t_err = np.rad2deg(np.arccos(np.clip(np.dot(t, t_gt) / n, -1.0, 1.0)))
        t_err = np.minimum(t_err, 180.0 - t_err)

    R_gt = T_0to1[:3, :3]
    cos = (np.trace(np.dot(R.T, R_gt)) - 1.0) / 2.0
    cos = np.clip(cos, -1.0, 1.0)
    R_err = np.rad2deg(np.abs(np.arccos(cos)))

    return t_err, R_err


def intrinsics_to_camera(K):
    px, py = K[0, 2], K[1, 2]
    fx, fy = K[0, 0], K[1, 1]
    return {
        "model": "PINHOLE",
        "width": int(2 * px),
        "height": int(2 * py),
        "params": [fx, fy, px, py],
    }


def estimate_pose_poselib(kpts0, kpts1, K0, K1, thresh, conf=0.99999):
    """Estimate relative camera pose using PoseLib LO-RANSAC."""
    M, info = poselib.estimate_relative_pose(
        kpts0,
        kpts1,
        intrinsics_to_camera(K0),
        intrinsics_to_camera(K1),
        {
            "max_epipolar_error": thresh,
            "success_prob": conf,
            "min_iterations": 20,
            "max_iterations": 1_000,
        },
    )

    R, t, inl = M.R, M.t, np.array(info["inliers"])
    return (R, t, inl), (kpts0, kpts1)


def tensor2bgr(t):
    return (t.cpu()[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def compute_pose_error(pair):
    """Compute pose errors for an evaluated image pair dictionary."""
    pixel_thr = pair.get('ransac_thr', 1.0)
    conf = 0.99999
    pair.update({'R_err': np.inf, 't_err': np.inf, 'inliers': []})

    pts0 = pair['pts0']
    pts1 = pair['pts1']
    K0 = pair['K0'].cpu().numpy()[0]
    K1 = pair['K1'].cpu().numpy()[0]
    T_0to1 = pair['T_0to1'].cpu().numpy()[0]

    ret, _ = estimate_pose_poselib(pts0, pts1, K0, K1, pixel_thr, conf=conf)
    if ret is not None:
        R, t, inliers = ret
        t_err, R_err = relative_pose_error(T_0to1, R, t, ignore_gt_t_thr=0.0)
        pair['R_err'] = R_err
        pair['t_err'] = t_err
        pair['inliers'] = inliers


def error_auc(errors, thresholds=(5, 10, 20)):
    """Compute Area Under the Recall Curve (AUC) at specified angular error thresholds."""
    errors = [0] + sorted(list(errors))
    recall = list(np.linspace(0, 1, len(errors)))

    aucs = []
    for thr in thresholds:
        last_index = np.searchsorted(errors, thr)
        y = recall[:last_index] + [recall[last_index - 1]]
        x = errors[:last_index] + [thr]
        aucs.append(_TRAPZ(y, x) / thr)

    return {f'auc@{t}': auc for t, auc in zip(thresholds, aucs)}


def compute_maa(pairs, save_path, thresholds=(5, 10, 20), iter=0, image_type="zl548"):
    """Aggregate AUC and mean accuracy, and append results to CSV."""
    print(f"AUC / mAcc on {len(pairs)} pairs")
    errors = [max(p['t_err'], p['R_err']) for p in pairs]

    d_err_auc = error_auc(errors, thresholds=thresholds)

    csv_data = {
        'iter': iter,
        'dataset': image_type,
        'num_pairs': len(pairs),
    }

    for k, v in d_err_auc.items():
        print(f"{k}: {v * 100:.1f}")
        csv_data[k] = v * 100

    errors_np = np.array(errors)
    for t in thresholds:
        acc = (errors_np <= t).sum() / len(errors_np)
        print(f"mAcc@{t}: {acc * 100:.1f}")
        csv_data[f'mAcc@{t}'] = acc * 100

    if save_path:
        os.makedirs(save_path, exist_ok=True)
        csv_filename = os.path.join(save_path, 'pose_evaluation_results.csv')
    else:
        csv_filename = 'pose_evaluation_results.csv'

    file_exists = os.path.isfile(csv_filename)
    fieldnames = (
        ['iter', 'dataset', 'num_pairs']
        + list(d_err_auc.keys())
        + [f'mAcc@{t}' for t in thresholds]
    )

    with open(csv_filename, 'a', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(csv_data)

    print(f"Results saved to {csv_filename}")


def save_match_image(img1, img2, src_pts, dst_pts, pair_names, matcher_name, save_path, image_type):
    """Save side-by-side visualization of matched keypoints."""
    if len(src_pts) == 0 or len(dst_pts) == 0:
        return

    kp1 = [cv2.KeyPoint(x=float(pt[0]), y=float(pt[1]), size=1) for pt in src_pts]
    kp2 = [cv2.KeyPoint(x=float(pt[0]), y=float(pt[1]), size=1) for pt in dst_pts]
    matches = [cv2.DMatch(i, i, 0) for i in range(min(len(kp1), len(kp2)))]

    matched_image = cv2.drawMatches(
        img1,
        kp1,
        img2,
        kp2,
        matches,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(0, 255, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    label = f"Matches: {len(src_pts)}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    overlay = matched_image.copy()
    cv2.rectangle(
        overlay,
        (0, 0),
        (text_width + 10, text_height + 10 + baseline),
        (0, 0, 0),
        -1,
    )
    cv2.addWeighted(overlay, 0.6, matched_image, 0.4, 0, matched_image)
    cv2.putText(
        matched_image,
        label,
        (5, text_height + 5),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
    )

    output_dir = os.path.join(save_path, matcher_name, image_type)
    os.makedirs(output_dir, exist_ok=True)

    name1_source = pair_names[0][0] if isinstance(pair_names[0], (tuple, list)) else pair_names[0]
    name2_source = pair_names[1][0] if isinstance(pair_names[1], (tuple, list)) else pair_names[1]
    name1 = os.path.splitext(os.path.basename(name1_source))[0]
    name2 = os.path.splitext(os.path.basename(name2_source))[0]
    filename = f"{name1}_{name2}.jpg"

    cv2.imwrite(os.path.join(output_dir, filename), matched_image)


@torch.inference_mode()
def run_pose_benchmark(
    matcher_fn,
    loader,
    ransac_thr=3.0,
    iter=0,
    image_type="zl548",
    save_path="",
    save_matches=False,
    matcher_name="mmfeat",
):
    """
    Run relative pose estimation benchmark on MegaDepth-1500.

    Args:
        matcher_fn: callable accepting two BGR images (H, W, 3) and returning (mkpts0, mkpts1).
        loader: DataLoader yielding MegaDepth-1500 pairs.
        ransac_thr: RANSAC epipolar error threshold in pixels.
        iter: training iteration (0 for standalone evaluation).
        image_type: target modality name.
        save_path: directory for CSV results and optional match visualizations.
        save_matches: whether to save inlier match visualization images.
        matcher_name: output subfolder name for visualizations.
    """
    pairs = []
    total_time = 0.0
    num_pairs = 0

    use_pbar = iter == 0
    if use_pbar:
        pbar = tqdm(total=len(loader), ncols=100, leave=True, smoothing=0.1)
        pbar.set_description("Matching")
    else:
        print("Validating...")
        pbar = None

    for d in loader:
        img1 = tensor2bgr(d['image0'])
        img2 = tensor2bgr(d['image1'])

        start_time = time.time()
        src_pts, dst_pts = matcher_fn(img1, img2)
        match_time = time.time() - start_time
        total_time += match_time
        num_pairs += 1

        if pbar is not None and match_time > 0:
            pbar.set_postfix({'FPS': f'{1.0 / match_time:.2f}'})

        # Release image tensors early to keep memory usage low
        del d['image0']
        del d['image1']

        scale0 = d['scale0'].numpy()
        scale1 = d['scale1'].numpy()
        src_pts_scaled = src_pts * scale0
        dst_pts_scaled = dst_pts * scale1

        d.update({"pts0": src_pts_scaled, "pts1": dst_pts_scaled, 'ransac_thr': ransac_thr})
        compute_pose_error(d)

        if save_matches:
            inliers = d.get('inliers', [])
            if len(inliers) > 0:
                vis_src = src_pts_scaled[inliers] / scale0
                vis_dst = dst_pts_scaled[inliers] / scale1
            else:
                vis_src, vis_dst = src_pts, dst_pts
            save_match_image(
                img1, img2, vis_src, vis_dst, d['pair_names'], matcher_name, save_path, image_type
            )

        pairs.append(d)
        if pbar is not None:
            pbar.update(1)

    if pbar is not None:
        pbar.close()

    if num_pairs > 0:
        avg_time = total_time / num_pairs
        print(f"Average matching time: {avg_time:.4f} seconds per pair")
        print(f"Average FPS: {1.0 / avg_time:.2f}")

    compute_maa(pairs, save_path, iter=iter, image_type=image_type)


def val_in_train(
    model,
    dataset_dir,
    json_file='assets/megadepth_1500.json',
    image_type='Infrared',
    ransac_thr=3.0,
    iter=0,
    save_path="",
    save_matches=False,
    matcher_name="mmfeat",
    num_workers=16,
):
    """Run MegaDepth-1500 validation during training."""
    print(f"Running MegaDepth-1500 validation on modality: {image_type}")
    dataset = MegaDepth1500(
        json_file=json_file,
        root_dir=dataset_dir,
        image_type=image_type,
        max_length=None,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=num_workers)
    matcher = MMFeat(model=model)
    run_pose_benchmark(
        matcher_fn=matcher.match_mmfeat,
        loader=loader,
        ransac_thr=ransac_thr,
        iter=iter,
        image_type=image_type,
        save_path=save_path,
        save_matches=save_matches,
        matcher_name=matcher_name,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Run MegaDepth-1500 pose benchmark with MMFeat.")
    parser.add_argument(
        '--dataset_dir', '--dataset-dir',
        dest='dataset_dir',
        type=str,
        default='./datasets/megadepth_test_1500',
        help="Path to the MegaDepth-1500 test set root directory.",
    )
    parser.add_argument(
        '--json_file', '--json-file',
        dest='json_file',
        type=str,
        default='assets/megadepth_1500.json',
        help="Path to MegaDepth-1500 metadata JSON file.",
    )
    parser.add_argument(
        '--image_type',
        type=str,
        default='Infrared',
        help='Target modality (e.g., zl548, Infrared, Depth, Event, Normal, Paint, Sketch).',
    )
    parser.add_argument(
        '--weights',
        type=str,
        default='weights/mmfeat_final.pth',
        help="Path to pretrained MMFeat weights (.pth).",
    )
    parser.add_argument(
        '--top_k',
        type=int,
        default=10000,
        help="Maximum number of keypoints to extract.",
    )
    parser.add_argument(
        '--detection_threshold',
        type=float,
        default=0.02,
        help="Keypoint NMS detection threshold.",
    )
    parser.add_argument(
        '--ransac_thr', '--ransac-thr',
        dest='ransac_thr',
        type=float,
        default=3.0,
        help="RANSAC epipolar threshold in pixels (default: 3.0).",
    )
    parser.add_argument(
        '--save_path',
        type=str,
        default='./eval_results',
        help="Directory to save evaluation CSV and optional match visualizations.",
    )
    parser.add_argument(
        '--save_matches', '--save-matches',
        dest='save_matches',
        action='store_true',
        help="Save inlier match visualization images.",
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=4,
        help="Number of DataLoader worker processes.",
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    dataset = MegaDepth1500(
        json_file=args.json_file,
        root_dir=args.dataset_dir,
        image_type=args.image_type,
        max_length=None,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)

    print("Running MegaDepth-1500 benchmark for MMFeat...")
    mmfeat = MMFeat(
        weights=args.weights,
        top_k=args.top_k,
        detection_threshold=args.detection_threshold,
    )
    run_pose_benchmark(
        matcher_fn=mmfeat.match_mmfeat,
        loader=loader,
        ransac_thr=args.ransac_thr,
        image_type=args.image_type,
        save_path=args.save_path,
        save_matches=args.save_matches,
        matcher_name='mmfeat',
    )
