# Arctic thaw slump segmentation

An editable PyTorch experiment for the [2026 GeoAI Arctic Challenge](https://cyber2a.github.io/challenge/). The goal is to find individual retrogressive thaw slumps in eight-band satellite and terrain imagery and draw a separate mask for each one.

[Open the notebook](Arctic.ipynb) · [Model sources and adaptations](outputs/arctic/vendor/README.md) · [Official dataset](https://huggingface.co/datasets/cyber2a/2026GeoAIArcticChallengeDataset)

## Start with one experiment

1. Install Python 3.12 and create a virtual environment. The versions below were tested on Apple Silicon.
2. Obtain the official dataset from the organisers and extract it under `work/data/competition_release/`. This folder should contain `metadata/train_manifest.csv`, `train/`, `test/` and `tools/evaluate_coco.py`. Keep the release and its evaluation tools together.
3. From the project root, install the environment and start Jupyter.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r outputs/arctic/requirements-instances.txt jupyterlab
python -m jupyter lab Arctic.ipynb
```

Run sections 01–14 in order. The first run trains a compact U-Net. For a quick check, choose a fresh run name and set `STAGES = [(1, 0.002)]` at the end of the controls in section 08. Section 15 optionally creates and validates a local candidate. Nothing is submitted automatically.

## What is compared?

| Experiment | Architectures | Prediction method |
| --- | --- | --- |
| Convolutional references | U-Net, narrow U-Net, compact U-Net++, compact DeepLabV3+ | Group foreground pixels into candidate masks |
| Transformer experiments | SegFormer-B0, terrain-adapted DepthMatch, SAM ViT-B | Automatic mask prediction followed by instance extraction |
| Native instance models | RF-DETR-Seg Nano, YOLO11x-seg, YOLOv8x-seg, YOLO26x-seg | Predict separate masks and suppress duplicates across views |

All models start from random weights. The first two groups use 128-pixel crops. Native instance models train on complete chips resized to 192 × 192, with a separate target for each annotation. All groups receive the eight original bands plus eight local contrast channels. The experiments compare training recipes with different losses, geometry and learning rates.

The three YOLO variants led the WHU building mask AP column in [Table 2 of the 2026 remote sensing study](https://www.mdpi.com/1424-8220/26/12/3686). Performance on thaw slumps is a separate empirical question. The native instance code uses [Roboflow RF-DETR](https://github.com/roboflow/rf-detr) and [Ultralytics](https://github.com/ultralytics/ultralytics) as dependencies. See their respective project licences.

## Validation

The notebook finds exact translated overlaps in the eight supplied bands and keeps connected chips together. The grouped seed-42 split has 605 training and 151 validation images. This check can miss resampled overlaps and cannot establish generalisation to entirely new regions.

The primary metric is COCO mask AP over IoU 0.50–0.95 with at most ten detections per chip. Section 13 checks the results against the official evaluator when detections exist. Use the same split, view count and postprocessing configuration when making comparisons. The hidden test set is excluded from training and tuning.

## Serial training on macOS

The optional background workers require MPS and AC power. The first command prepares a reproducible snapshot of the notebook definitions and recomputes the grouped split from the release. Use the default settings and run the commands below from the root, with the virtual environment active. Keep the terminal session alive and the lid open.

```sh
python outputs/arctic/overnight.py --prepare
python outputs/arctic/overnight.py --run
python outputs/arctic/instance_queue.py
```

The first queue trains U-Net++, DeepLabV3+, SegFormer-B0, DepthMatch and SAM. The second runs the four native instance models. Each trains for 100 epochs and records single-view AP and checkpoints every ten epochs, then evaluates eight views at epoch 100. Rerun section 16 to refresh status. Section 17 displays the native models’ saved predictions. Partial run directories are preserved and skipped on restart.

## Tests

```sh
python -m unittest discover -s outputs/arctic
```

The public copy contains source and configuration only. Notebook outputs, downloaded data, local run history, weights and submission files stay outside the repository. Clear notebook outputs before sharing edits.
