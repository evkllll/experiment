# SwinT Variants + FGVC Training

This folder contains:

- `swin_tiny.py`
- `swin_small.py`
- `swin_base.py`
- `datasets.py`: data importers for CUB / Stanford Cars / FGVC-Aircraft
- `train.py`: unified training entrypoint for 3 SwinT variants

## Dependencies

- Python 3.8+
- `torch`
- `torchvision`
- `timm`
- `tqdm`

Install:

```bash
pip install torch torchvision timm tqdm
```

## Dataset Import

Supported datasets:

- `cub`: CUB-200-2011 (200 classes)
- `cars`: Stanford Cars (196 classes)
- `aircraft`: FGVC-Aircraft (100 classes, `variant` label)

### Expected Data Roots

1. CUB-200-2011

The script will look for:

- `<data-root>/CUB_200_2011/images.txt`
- `<data-root>/CUB_200_2011/image_class_labels.txt`
- `<data-root>/CUB_200_2011/train_test_split.txt`

or directly under `<data-root>` (if you extracted files there).

2. Stanford Cars

Use `--download` to auto-download via `torchvision`, or pre-place dataset under `<data-root>` in torchvision's default format.

3. FGVC-Aircraft

Use `--download` to auto-download via `torchvision`, or pre-place dataset under `<data-root>` in torchvision's default format.

## Train

Run from this folder:

```bash
python train.py --model swin_tiny  --dataset cub      --data-root D:/datasets
python train.py --model swin_small --dataset cars     --data-root D:/datasets --download
python train.py --model swin_base  --dataset aircraft --data-root D:/datasets --download
```

Common options:

- `--epochs 30`
- `--batch-size 32`
- `--image-size 224`
- `--pretrained` (use ImageNet pretrained weights)
- `--output-dir ./checkpoints`

## Quick model sanity test

```bash
python swin_tiny.py
python swin_small.py
python swin_base.py
```
