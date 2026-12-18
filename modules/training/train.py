"""
MMFeat Training Script.
Supports multi-modal MegaDepth training, synthetic warp training, and joint training.
"""

import argparse
import glob
import os
import time
import warnings

import numpy as np
import torch
from torch import optim
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import tqdm

from modules.dataset.augmentation import AugmentationPipe
from modules.dataset.megadepth import megadepth_warper
from modules.dataset.megadepth.megadepth import MegaDepthDataset
from modules.eval.megadepth1500 import val_in_train
from modules.model import MMFeatModel
from modules.training.losses import (
    alike_distill_loss,
    coordinate_classification_loss,
    dual_softmax_loss,
    keypoint_loss,
)
from modules.training.utils import check_accuracy, get_corresponding_pts, make_batch

warnings.filterwarnings("ignore")


def parse_arguments():
    parser = argparse.ArgumentParser(description="MMFeat training script.")

    parser.add_argument(
        '--megadepth_root_path',
        type=str,
        default='./datasets/megadepth',
        help='Path to the MegaDepth dataset root directory (containing megadepth_indices and MegaDepth_v1).',
    )
    parser.add_argument(
        '--synthetic_root_path',
        type=str,
        default='./datasets/coco_20k',
        help='Path to the synthetic dataset root directory.',
    )
    parser.add_argument(
        '--image_type',
        nargs='+',
        type=str,
        default=["Infrared", "Depth", "Event", "Normal", "Paint", "Sketch"],
        help='Target modalities for multi-modal training (e.g., Infrared, Depth, Event, Normal, Paint, Sketch).',
    )
    parser.add_argument(
        '--training_type',
        type=str,
        default='mmfeat_megadepth',
        choices=['mmfeat_default', 'mmfeat_synthetic', 'mmfeat_megadepth'],
        help='Training scheme. mmfeat_default uses both MegaDepth and synthetic warps.',
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=8,
        help='Batch size for training.',
    )
    parser.add_argument(
        '--n_steps',
        type=int,
        default=160_000,
        help='Total number of training steps.',
    )
    parser.add_argument(
        '--ckpt_save_path',
        type=str,
        default='./checkpoints',
        help='Directory to save checkpoints and TensorBoard logs.',
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=1e-4,
        help='Initial learning rate.',
    )
    parser.add_argument(
        '--gamma_steplr',
        type=float,
        default=0.5,
        help='Gamma decay factor for StepLR scheduler.',
    )
    parser.add_argument(
        '--training_res',
        type=lambda s: tuple(map(int, s.split(','))),
        default=(800, 608),
        help='Training resolution as width,height. Default is (800, 608).',
    )
    parser.add_argument(
        '--device_num',
        type=str,
        default='0',
        help='CUDA device ID to use for training.',
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=16,
        help='Number of DataLoader worker processes.',
    )
    parser.add_argument(
        '--dry_run',
        action='store_true',
        help='Perform a dry-run training loop on a single mini-batch for sanity checking.',
    )
    parser.add_argument(
        '--save_ckpt_every',
        type=int,
        default=1000,
        help='Save checkpoints (and optionally validate) every N steps.',
    )
    parser.add_argument(
        '--resume_from',
        type=str,
        default=None,
        help='Path to a checkpoint (.pth) to resume training from.',
    )
    parser.add_argument(
        '--megadepth_1500_root',
        type=str,
        default=None,
        help='Path to MegaDepth-1500 validation directory. Defaults to <megadepth_root_path>/megadepth_test_1500.',
    )
    parser.add_argument(
        '--megadepth_1500_json',
        type=str,
        default='assets/megadepth_1500.json',
        help='Path to MegaDepth-1500 evaluation metadata JSON.',
    )
    parser.add_argument(
        '--val_ransac_thr',
        type=float,
        default=3.0,
        help='RANSAC epipolar threshold (pixels) for MegaDepth-1500 validation.',
    )
    parser.add_argument(
        '--skip_val',
        action='store_true',
        help='Disable periodic MegaDepth-1500 validation during training.',
    )
    return parser.parse_args()


class Trainer:
    def __init__(
        self,
        megadepth_root_path,
        synthetic_root_path,
        image_type,
        ckpt_save_path,
        model_name='mmfeat_megadepth',
        batch_size=8,
        n_steps=160_000,
        lr=1e-4,
        gamma_steplr=0.5,
        training_res=(800, 608),
        num_workers=16,
        dry_run=False,
        save_ckpt_every=1000,
        resume_from=None,
        megadepth_1500_root=None,
        megadepth_1500_json='assets/megadepth_1500.json',
        val_ransac_thr=3.0,
        skip_val=False,
    ):
        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.image_type = image_type
        self.net = MMFeatModel().to(self.dev)

        self.batch_size = batch_size
        self.steps = n_steps

        self.opt = optim.Adam(filter(lambda x: x.requires_grad, self.net.parameters()), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.opt, step_size=30_000, gamma=gamma_steplr)

        self.start_step = 0
        self.resume_from = resume_from
        if self.resume_from is not None:
            self._load_checkpoint()

        # Synthetic COCO augmentation initialization
        if model_name in ('mmfeat_default', 'mmfeat_synthetic'):
            synth_batch = int(self.batch_size * 0.4) if model_name == 'mmfeat_default' else batch_size
            self.augmentor = AugmentationPipe(
                img_dir=synthetic_root_path,
                device=self.dev,
                load_dataset=True,
                batch_size=synth_batch,
                out_resolution=training_res,
                warp_resolution=training_res,
                sides_crop=0.1,
                max_num_imgs=3_000,
                num_test_imgs=5,
                photometric=True,
                geometric=True,
                reload_step=4000,
            )
        else:
            self.augmentor = None

        # Multi-modal MegaDepth dataset initialization
        if model_name in ('mmfeat_default', 'mmfeat_megadepth'):
            train_base_path = os.path.join(megadepth_root_path, 'megadepth_indices')
            trainval_data_source = os.path.join(
                megadepth_root_path, 'MegaDepth_v1', 'phoenix', 'S6', 'zl548', 'MegaDepth_v1'
            )
            trainval_data_other = [
                os.path.join(megadepth_root_path, 'MegaDepth_v1', 'phoenix', 'S6', modality, 'MegaDepth_v1')
                for modality in self.image_type
            ]
            train_npz_root = os.path.join(train_base_path, 'scene_info_0.1_0.7')

            npz_paths = sorted(glob.glob(os.path.join(train_npz_root, '*.npz')))
            if len(npz_paths) == 0:
                raise FileNotFoundError(f"No MegaDepth scene .npz files found in: {train_npz_root}")

            data = ConcatDataset([
                MegaDepthDataset(
                    root_dir=trainval_data_source,
                    other_dir=trainval_data_other,
                    npz_path=path,
                    img_resize=training_res,
                )
                for path in tqdm.tqdm(npz_paths, desc="[MegaDepth] Loading metadata")
            ])

            md_batch = int(self.batch_size * 0.6) if model_name == 'mmfeat_default' else batch_size
            self.data_loader = DataLoader(
                data,
                num_workers=num_workers,
                batch_size=md_batch,
                shuffle=True,
            )
            self.data_iter = iter(self.data_loader)
        else:
            self.data_iter = None

        os.makedirs(ckpt_save_path, exist_ok=True)
        log_dir = os.path.join(ckpt_save_path, 'logdir')
        os.makedirs(log_dir, exist_ok=True)

        self.dry_run = dry_run
        self.save_ckpt_every = save_ckpt_every
        self.ckpt_save_path = ckpt_save_path
        self.model_name = model_name
        self.num_workers = num_workers
        self.megadepth_1500_root = (
            megadepth_1500_root
            if megadepth_1500_root is not None
            else os.path.join(megadepth_root_path, 'megadepth_test_1500')
        )
        self.megadepth_1500_json = megadepth_1500_json
        self.val_ransac_thr = val_ransac_thr
        self.skip_val = skip_val
        self.writer = SummaryWriter(
            os.path.join(log_dir, f"{model_name}_{time.strftime('%Y_%m_%d-%H_%M_%S')}")
        )

    def _load_checkpoint(self):
        """Load model (and optional optimizer) checkpoint for resuming training."""
        if os.path.isfile(self.resume_from):
            print(f"Loading checkpoint from {self.resume_from}")
            checkpoint = torch.load(self.resume_from, map_location=self.dev)
            self.net.load_state_dict(checkpoint, strict=True)

            ckpt_name = os.path.basename(self.resume_from)
            if '_' in ckpt_name and ckpt_name.endswith('.pth') and not ckpt_name.endswith('_opt.pth'):
                try:
                    self.start_step = int(ckpt_name.split('_')[-1].replace('.pth', ''))
                    print(f"Resuming from step {self.start_step}")
                except ValueError:
                    print("Could not parse step number from checkpoint name, starting from step 0")
                    self.start_step = 0
            else:
                self.start_step = 0

            opt_path = self.resume_from.replace('.pth', '_opt.pth')
            if os.path.isfile(opt_path):
                opt_checkpoint = torch.load(opt_path, map_location=self.dev)
                self.opt.load_state_dict(opt_checkpoint)
                print("Optimizer state loaded successfully.")

            print("Checkpoint loaded successfully.")
        else:
            print(f"No checkpoint found at {self.resume_from}, starting from scratch.")
            self.start_step = 0

    def train(self):
        difficulty = 0.10
        p1s, p2s, H1, H2 = None, None, None, None
        d = None

        if self.augmentor is not None:
            p1s, p2s, H1, H2 = make_batch(self.augmentor, difficulty)
        if self.data_iter is not None:
            d = next(self.data_iter)

        with tqdm.tqdm(total=self.steps, initial=self.start_step) as pbar:
            for i in range(self.start_step, self.steps):
                self.net.train()

                if not self.dry_run:
                    if self.data_iter is not None:
                        try:
                            d = next(self.data_iter)
                        except StopIteration:
                            self.data_iter = iter(self.data_loader)
                            d = next(self.data_iter)
                    if self.augmentor is not None:
                        p1s, p2s, H1, H2 = make_batch(self.augmentor, difficulty)

                if d is not None:
                    for k in d.keys():
                        if isinstance(d[k], torch.Tensor):
                            d[k] = d[k].to(self.dev)
                    p1, p2 = d['image0'], d['image1']
                    positives_md_coarse = megadepth_warper.spvs_coarse(d, 8)

                if self.augmentor is not None:
                    h_coarse, w_coarse = p1s[0].shape[-2] // 8, p1s[0].shape[-1] // 8
                    _, positives_s_coarse = get_corresponding_pts(
                        p1s, p2s, H1, H2, self.augmentor, h_coarse, w_coarse
                    )

                with torch.inference_mode():
                    if d is not None:
                        p1 = p1.mean(1, keepdim=True)
                        p2 = p2.mean(1, keepdim=True)
                    if self.augmentor is not None:
                        p1s = p1s.mean(1, keepdim=True)
                        p2s = p2s.mean(1, keepdim=True)

                    if self.model_name == 'mmfeat_default':
                        p1 = torch.cat([p1s, p1], dim=0)
                        p2 = torch.cat([p2s, p2], dim=0)
                        positives_c = positives_s_coarse + positives_md_coarse
                    elif self.model_name == 'mmfeat_synthetic':
                        p1, p2 = p1s, p2s
                        positives_c = positives_s_coarse
                    else:
                        positives_c = positives_md_coarse

                if any(len(p) < 30 for p in positives_c):
                    continue

                # Forward pass
                feats1, kpts1, hmap1 = self.net(p1)
                feats2, kpts2, hmap2 = self.net(p2)

                loss_items = []
                acc_coarse_0 = 0.0

                for b in range(len(positives_c)):
                    pts1, pts2 = positives_c[b][:, :2], positives_c[b][:, 2:]

                    # Gather descriptors and reliability scores at ground-truth correspondences
                    m1 = feats1[b, :, pts1[:, 1].long(), pts1[:, 0].long()].permute(1, 0)
                    m2 = feats2[b, :, pts2[:, 1].long(), pts2[:, 0].long()].permute(1, 0)
                    h1 = hmap1[b, 0, pts1[:, 1].long(), pts1[:, 0].long()]
                    h2 = hmap2[b, 0, pts2[:, 1].long(), pts2[:, 0].long()]
                    coords1 = self.net.fine_matcher(torch.cat([m1, m2], dim=-1))

                    # Compute training losses
                    loss_ds, conf = dual_softmax_loss(m1, m2)
                    loss_coords, acc_coords = coordinate_classification_loss(coords1, pts1, conf)

                    loss_kp_pos1, acc_pos1 = alike_distill_loss(kpts1[b], p1[b])
                    loss_kp_pos2, acc_pos2 = alike_distill_loss(kpts2[b], p2[b])
                    loss_kp_pos = (loss_kp_pos1 + loss_kp_pos2) * 2.0
                    acc_pos = (acc_pos1 + acc_pos2) / 2.0

                    loss_kp = keypoint_loss(h1, conf) + keypoint_loss(h2, conf)

                    loss_items.append(loss_ds.unsqueeze(0))
                    loss_items.append(loss_coords.unsqueeze(0))
                    loss_items.append(loss_kp.unsqueeze(0))
                    loss_items.append(loss_kp_pos.unsqueeze(0))

                    if b == 0:
                        acc_coarse_0 = check_accuracy(
                            F.normalize(m1, dim=-1), F.normalize(m2, dim=-1)
                        )

                nb_coarse = len(m1)
                acc_coarse = check_accuracy(F.normalize(m1, dim=-1), F.normalize(m2, dim=-1))
                loss = torch.cat(loss_items, -1).mean()
                loss_coarse = loss_ds.item()
                loss_coord = loss_coords.item() if isinstance(loss_coords, torch.Tensor) else loss_coords
                loss_kp_pos_val = loss_kp_pos.item() if isinstance(loss_kp_pos, torch.Tensor) else loss_kp_pos
                loss_l1 = loss_kp.item() if isinstance(loss_kp, torch.Tensor) else loss_kp

                # Backward and optimization step
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.opt.step()
                self.opt.zero_grad()
                self.scheduler.step()

                pbar.set_description(
                    'Loss: {:.4f} acc_c0 {:.3f} acc_c1 {:.3f} acc_f: {:.3f} '
                    'loss_c: {:.3f} loss_f: {:.3f} loss_kp: {:.3f} #matches_c: {:d} '
                    'loss_kp_pos: {:.3f} acc_kp_pos: {:.3f}'.format(
                        loss.item(),
                        acc_coarse_0,
                        acc_coarse,
                        acc_coords,
                        loss_coarse,
                        loss_coord,
                        loss_l1,
                        nb_coarse,
                        loss_kp_pos_val,
                        acc_pos,
                    )
                )
                pbar.update(1)

                if (i + 1) % self.save_ckpt_every == 0:
                    print(f'Saving checkpoint at step {i + 1}')
                    self.net.eval()
                    torch.save(
                        self.net.state_dict(),
                        os.path.join(self.ckpt_save_path, f'{self.model_name}_{i + 1}.pth'),
                    )
                    torch.save(
                        self.opt.state_dict(),
                        os.path.join(self.ckpt_save_path, f'{self.model_name}_{i + 1}_opt.pth'),
                    )

                    if (
                        not self.skip_val
                        and os.path.isdir(self.megadepth_1500_root)
                        and os.path.isfile(self.megadepth_1500_json)
                    ):
                        val_in_train(
                            model=self.net,
                            dataset_dir=self.megadepth_1500_root,
                            json_file=self.megadepth_1500_json,
                            image_type=str(np.random.choice(self.image_type)),
                            ransac_thr=self.val_ransac_thr,
                            iter=i + 1,
                            save_path=self.ckpt_save_path,
                            num_workers=self.num_workers,
                        )

                # TensorBoard logging
                self.writer.add_scalar('Loss/total', loss.item(), i)
                self.writer.add_scalar('Accuracy/coarse_synth', acc_coarse_0, i)
                self.writer.add_scalar('Accuracy/coarse_mdepth', acc_coarse, i)
                self.writer.add_scalar('Accuracy/fine_mdepth', acc_coords, i)
                self.writer.add_scalar('Accuracy/kp_position', acc_pos, i)
                self.writer.add_scalar('Loss/coarse', loss_coarse, i)
                self.writer.add_scalar('Loss/fine', loss_coord, i)
                self.writer.add_scalar('Loss/reliability', loss_l1, i)
                self.writer.add_scalar('Loss/keypoint_pos', loss_kp_pos_val, i)
                self.writer.add_scalar('Count/matches_coarse', nb_coarse, i)


if __name__ == '__main__':
    args = parse_arguments()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device_num

    trainer = Trainer(
        megadepth_root_path=args.megadepth_root_path,
        synthetic_root_path=args.synthetic_root_path,
        image_type=args.image_type,
        ckpt_save_path=args.ckpt_save_path,
        model_name=args.training_type,
        batch_size=args.batch_size,
        n_steps=args.n_steps,
        lr=args.lr,
        gamma_steplr=args.gamma_steplr,
        training_res=args.training_res,
        num_workers=args.num_workers,
        dry_run=args.dry_run,
        save_ckpt_every=args.save_ckpt_every,
        resume_from=args.resume_from,
        megadepth_1500_root=args.megadepth_1500_root,
        megadepth_1500_json=args.megadepth_1500_json,
        val_ransac_thr=args.val_ransac_thr,
        skip_val=args.skip_val,
    )
    trainer.train()
