"""
Wrapper around ALIKE for keypoint distillation during training.
"""

import os
import sys

import torch

ALIKE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), 'ALIKE'))
if ALIKE_PATH not in sys.path:
    sys.path.append(ALIKE_PATH)

from alike import ALike

_DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

_ALIKE_L_CONFIG = {
    'c1': 32,
    'c2': 64,
    'c3': 128,
    'c4': 128,
    'dim': 128,
    'single_head': False,
    'radius': 2,
    'model_path': os.path.join(ALIKE_PATH, 'models', 'alike-l.pth'),
}

_MODEL = None


def _get_alike_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = ALike(
            **_ALIKE_L_CONFIG,
            device=_DEV,
            top_k=10000,
            scores_th=0.1,
            n_limit=8000,
        )
    return _MODEL


def extract_alike_kpts(img):
    """Extract sub-pixel keypoints using pretrained ALIKE-L."""
    model = _get_alike_model()
    pred = model(img, sub_pixel=True)
    return pred['keypoints']
