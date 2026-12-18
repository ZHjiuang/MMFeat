# MMFeat

Lightweight multi-modal image matching.

## Installation

```bash
pip install -r requirements.txt
```

## Demo

Run the image matching and homography estimation demo:

```bash
python3 demo.py \
    --weight weights/mmfeat_final.pth \
    --query img/SO1a.png \
    --gallery img/SO1b.png
```

## Training

`modules/training/train.py` supports three training modes via `--training_type`:
- `mmfeat_megadepth`: Multi-modal MegaDepth training (default).
- `mmfeat_synthetic`: Synthetic geometric/photometric warp training (COCO).
- `mmfeat_default`: Joint MegaDepth + synthetic training.

Example command:

```bash
python3 -m modules.training.train \
    --training_type mmfeat_megadepth \
    --megadepth_root_path /path/to/megadepth_root \
    --image_type Infrared Depth Event Normal Paint Sketch \
    --batch_size 8 \
    --n_steps 160000 \
    --ckpt_save_path ./checkpoints
```

For `mmfeat_default` or `mmfeat_synthetic`, also specify `--synthetic_root_path /path/to/coco_20k`.

## Evaluation (MegaDepth-1500)

Evaluate relative camera pose estimation on MegaDepth-1500:

```bash
python3 -m modules.eval.megadepth1500 \
    --dataset_dir /path/to/megadepth_test_1500 \
    --json_file assets/megadepth_1500.json \
    --image_type Infrared \
    --weights weights/mmfeat_final.pth \
    --save_path ./eval_results
```

## Homography Evaluation Metrics

Dataset-agnostic homography metrics (Homography AUC, Matching Accuracy, Precision, Repeatability, and Mean Reprojection Error) are provided in `modules/eval/homography.py`:

