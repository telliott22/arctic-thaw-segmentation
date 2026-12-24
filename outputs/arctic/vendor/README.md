# Network sources

These are local copies of the network definitions. They require PyTorch and NumPy. The workspace notebook provides the Arctic experiment, training and scoring code. There are no external training images or pretrained weights here.

## DepthMatch

[Authors’ repository at adbda4d](https://github.com/jianxinhuang3/DepthMatch/tree/adbda4d36560ffd318e7bba563e9500af6e031c6) · [Paper](https://arxiv.org/abs/2505.20041)

The model directory contains the DINOv2 backbone with depth injection, DPT segmentation head and supporting modules. The upstream MIT licence is in `depthmatch/LICENSE`. The DINOv2 source carries Meta’s Apache 2.0 notices, with the Apache text in `depthmatch/model/backbone/LICENSE`.

Local changes are marked in the source files.

- `dpt_dprompt.py` imports the backbone and fusion blocks with relative paths.
- `block_dpl.py` uses the bundled DropPath and removes a redundant timm import.
- `patch_embed.py` uses the identical 14 × 14 weights in a linear projection of non-overlapping patches to accelerate MPS training. The original state dictionary layout is retained.

The notebook uses the small backbone and one output channel. It treats elevation and shaded relief as terrain cues. The separate consistency pass uses the same labelled training crops without their labels. The student sees swapped stream patches and a differentiable terrain boundary penalty. The paper's separate unlabelled pool, pretrained initialization and KITTI training schedule are outside this experiment.

## Segment Anything

[Meta’s repository at dca509f](https://github.com/facebookresearch/segment-anything/tree/dca509fe793f601edb92606367a655c15ac00fdf) · [Model paper](https://arxiv.org/abs/2304.02643)

The builder and modelling modules are copied from `segment_anything` under the Apache 2.0 licence in `sam/LICENSE`.

- `image_encoder.py` interpolates absolute position embeddings for rectangular images.
- `mask_decoder.py` pairs each chip with its own prompt set for training. A single image can still be paired with multiple prompts.

The notebook builds ViT-B from scratch, uses local 8 × 8 attention windows and learns a three-channel projection of the supplied features. Its point exercise uses a labelled training chip. All scored masks come from the single-mask path without clicks, boxes or ground truth.
