"""
Multi-modal MegaDepth dataset loader for MMFeat training.
"""

import os.path as osp

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from modules.dataset.megadepth.utils import (
    fix_path_from_d2net,
    read_megadepth_depth,
    read_megadepth_gray,
)


def find_image_file_case_insensitive(base_path):
    """
    Find image file with case-insensitive extension matching.
    Supports common image extensions: jpg, jpeg, png, bmp, tiff, tif.
    """
    if osp.exists(base_path):
        return base_path

    dir_name = osp.dirname(base_path)
    file_name = osp.basename(base_path)
    name_part, _ = osp.splitext(file_name)

    extensions = [
        '.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif',
        '.JPG', '.JPEG', '.PNG', '.BMP', '.TIFF', '.TIF',
    ]

    for ext in extensions:
        candidate_path = osp.join(dir_name, name_part + ext)
        if osp.exists(candidate_path):
            return candidate_path

    return base_path


def _scene_folder_of_path(path):
    """
    Extract scene folder ID (e.g., '0015', '0022') from a MegaDepth image path.
    Supports both raw D2-Net format ('Undistorted_SfM/{scene}/images/...')
    and normalized format ('{scene}/dense0/imgs/...').
    """
    if not path:
        return None
    parts = str(path).split('/')
    if parts[0] == 'Undistorted_SfM':
        return parts[1] if len(parts) > 1 else None
    return parts[0]


class MegaDepthDataset(Dataset):
    def __init__(
        self,
        root_dir,
        other_dir,
        npz_path,
        mode='train',
        min_overlap_score=0.3,
        max_overlap_score=1.0,
        load_depth=True,
        img_resize=(800, 608),
        df=32,
        img_padding=False,
        depth_padding=True,
        augment_fn=None,
        **kwargs,
    ):
        """
        Manage one scene (.npz) of the multi-modal MegaDepth dataset.

        Args:
            root_dir (str): RGB MegaDepth root directory.
            other_dir (List[str]): List of target modality root directories.
            npz_path (str): Path to scene metadata .npz file.
            mode (str): One of ['train', 'val', 'test'].
            min_overlap_score (float): Minimum pair overlap score in [0, 1].
            max_overlap_score (float): Maximum pair overlap score in [0, 1].
            load_depth (bool): Whether to load depth maps.
            img_resize (tuple or int): Target image size (W, H) or longer edge.
            df (int): Spatial divisibility factor.
            img_padding (bool): Zero-pad images to square if True.
            depth_padding (bool): Zero-pad depth maps to (2000, 2000) if True.
            augment_fn (callable, optional): Optional augmentation function.
        """
        super().__init__()
        self.root_dir = root_dir
        self.other_dir = other_dir
        self.mode = mode
        self.scene_id = npz_path.split('.')[0]
        self.load_depth = load_depth

        if mode == 'test' and min_overlap_score != 0:
            min_overlap_score = 0

        self.scene_info = np.load(npz_path, allow_pickle=True)
        self.pair_infos = self.scene_info['pair_infos'].copy()
        del self.scene_info['pair_infos']
        self.pair_infos = [
            pair_info
            for pair_info in self.pair_infos
            if min_overlap_score < pair_info[1] < max_overlap_score
        ]

        # Exclude MegaDepth-1500 test scenes from training pairs
        test_scene_ids = {'0015', '0022'}
        image_paths = self.scene_info['image_paths']

        def _is_test_pair(pair_info):
            idx0, idx1 = pair_info[0]
            s0 = _scene_folder_of_path(image_paths[idx0])
            s1 = _scene_folder_of_path(image_paths[idx1])
            return s0 in test_scene_ids and s1 in test_scene_ids

        self.pair_infos = [p for p in self.pair_infos if not _is_test_pair(p)]

        if mode == 'train':
            assert img_resize is not None

        self.img_resize = img_resize
        self.df = df
        self.img_padding = img_padding
        self.depth_max_size = 2000 if depth_padding else None
        self.augment_fn = augment_fn if mode == 'train' else None
        self.coarse_scale = kwargs.get('coarse_scale', 0.125)

        for idx in range(len(self.scene_info['image_paths'])):
            self.scene_info['image_paths'][idx] = fix_path_from_d2net(
                self.scene_info['image_paths'][idx]
            )

        for idx in range(len(self.scene_info['depth_paths'])):
            self.scene_info['depth_paths'][idx] = fix_path_from_d2net(
                self.scene_info['depth_paths'][idx]
            )

    def __len__(self):
        return len(self.pair_infos)

    def __getitem__(self, idx):
        (idx0, idx1), _, _ = self.pair_infos[idx % len(self)]

        img_name0 = find_image_file_case_insensitive(
            osp.join(self.root_dir, self.scene_info['image_paths'][idx0])
        )
        chosen_other_dir = np.random.choice(self.other_dir)
        img_name1 = find_image_file_case_insensitive(
            osp.join(chosen_other_dir, self.scene_info['image_paths'][idx1])
        )

        image0, mask0, scale0 = read_megadepth_gray(
            img_name0, self.img_resize, self.df, self.img_padding, None
        )
        image1, mask1, scale1 = read_megadepth_gray(
            img_name1, self.img_resize, self.df, self.img_padding, None
        )

        K_0 = torch.tensor(self.scene_info['intrinsics'][idx0].copy(), dtype=torch.float).reshape(3, 3)
        K_1 = torch.tensor(self.scene_info['intrinsics'][idx1].copy(), dtype=torch.float).reshape(3, 3)

        T0 = self.scene_info['poses'][idx0]
        T1 = self.scene_info['poses'][idx1]
        T_0to1 = torch.tensor(np.matmul(T1, np.linalg.inv(T0)), dtype=torch.float)[:4, :4]
        T_1to0 = T_0to1.inverse()

        data = {
            'image0': image0,
            'image1': image1,
            'T_0to1': T_0to1,
            'T_1to0': T_1to0,
            'K0': K_0,
            'K1': K_1,
            'scale0': scale0,
            'scale1': scale1,
            'dataset_name': 'MegaDepth',
            'scene_id': self.scene_id,
            'pair_id': idx,
            'pair_names': (
                self.scene_info['image_paths'][idx0],
                self.scene_info['image_paths'][idx1],
            ),
        }

        if self.load_depth:
            if self.mode in ['train', 'val']:
                depth0 = read_megadepth_depth(
                    osp.join(self.root_dir, self.scene_info['depth_paths'][idx0]),
                    pad_to=self.depth_max_size,
                )
                depth1 = read_megadepth_depth(
                    osp.join(self.root_dir, self.scene_info['depth_paths'][idx1]),
                    pad_to=self.depth_max_size,
                )
            else:
                depth0 = depth1 = torch.tensor([])

            data['depth0'] = depth0
            data['depth1'] = depth1

            if mask0 is not None and self.coarse_scale:
                ts_mask_0, ts_mask_1 = F.interpolate(
                    torch.stack([mask0, mask1], dim=0)[None].float(),
                    scale_factor=self.coarse_scale,
                    mode='nearest',
                    recompute_scale_factor=False,
                )[0].bool()
                data.update({'mask0': ts_mask_0, 'mask1': ts_mask_1})

        return data
