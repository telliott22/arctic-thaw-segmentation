"""One mask per object, using the original instance heads and losses."""
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pycocotools import mask as rle

# No telemetry, online model lookup or external training weights.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_CONFIG_DIR"] = str(Path(__file__).resolve().parent / "runs/yolo_config")

RF = "rf_detr_seg_nano"
YOLO = {
    "yolo11x_seg": "yolo11x-seg.yaml",
    "yolo26x_seg": "yolo26x-seg.yaml",
    "yolov8x_seg": "yolov8x-seg.yaml",
}
SIZE = 192


def build(name, device):
    if name == RF:
        from rfdetr.config import RFDETRSegNanoConfig, SegmentationTrainConfig
        from rfdetr.models._defaults import ModelDefaults
        from rfdetr.models.lwdetr import build_model_from_config, build_criterion_from_config
        # Both the detector AND its DINOv2 backbone start from random weights.
        defaults = ModelDefaults(force_no_pretrain=True)
        config = RFDETRSegNanoConfig(
            pretrain_weights=None, num_classes=1, device=device, resolution=SIZE,
            positional_encoding_size=SIZE // 12, group_detr=1, num_select=30,
        )
        training = SegmentationTrainConfig(dataset_dir=".", output_dir=".")
        detector = build_model_from_config(config, training, defaults)
        criterion, postprocess = build_criterion_from_config(config, training, defaults)
        model = nn.Sequential(nn.Conv2d(16, 3, 1), detector)
        return model.to(device), criterion.to(device), postprocess

    from ultralytics.nn.tasks import SegmentationModel
    from ultralytics.cfg import get_cfg
    model = SegmentationModel(YOLO[name], ch=16, nc=1, verbose=False).to(device)
    model.args = get_cfg(overrides={"overlap_mask": False, "epochs": 100})
    assert model.yaml["scale"] == "x"
    return model, model.init_criterion(), None


def target(masks):
    # Both model families take normalized centre coordinates, width and height.
    boxes = []
    for mask in masks:
        y, x = np.where(mask)
        left, top, right, bottom = x.min(), y.min(), x.max() + 1, y.max() + 1
        boxes.append([(left + right) / 2, (top + bottom) / 2, right - left, bottom - top])
    return dict(
        boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4) / SIZE,
        labels=torch.zeros(len(boxes), dtype=torch.long),
        masks=torch.from_numpy(np.ascontiguousarray(masks)).float(),
    )


def loss_for_batch(model, criterion, images, targets, name):
    targets = [{k: v.to(images.device) for k, v in t.items()} for t in targets]
    output = model(images)
    if name == RF:
        losses = criterion(output, targets)
        return sum(losses[k] * w for k, w in criterion.weight_dict.items() if k in losses)
    labels = torch.cat([t["labels"] for t in targets])
    batch = dict(
        img=images,
        cls=labels[:, None].float(),
        bboxes=torch.cat([t["boxes"] for t in targets]),
        batch_idx=torch.cat([torch.full_like(t["labels"], i) for i, t in enumerate(targets)]),
        masks=torch.cat([t["masks"] for t in targets]),
        sem_masks=images.new_zeros((len(images), SIZE, SIZE)),
    )
    loss, _ = criterion(output, batch)
    return loss.sum() / len(images)


@torch.inference_mode()
def decode(model, postprocess, images, name):
    """Return scores and independent binary masks on the input grid."""
    model.eval()
    output = model(images)
    if name == RF:
        sizes = torch.full((len(images), 2), SIZE, device=images.device)
        results = postprocess(output, sizes)
        return [(r["scores"][r["labels"] == 0].cpu(),
                 r["masks"][r["labels"] == 0].cpu().reshape(-1, SIZE, SIZE)) for r in results]

    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import process_mask
    (predictions, prototypes), _ = output
    rows = non_max_suppression(predictions.cpu(), conf_thres=0.001, iou_thres=0.6,
                               nc=1, max_det=30, end2end=model.end2end)
    results = []
    for row, proto in zip(rows, prototypes.cpu()):
        masks = process_mask(proto, row[:, 6:], row[:, :4], (SIZE, SIZE), upsample=True) if len(row) else torch.empty(0, SIZE, SIZE)
        results.append((row[:, 4], masks))
    return results


def chip(ctx, image_id, labelled):
    """Resize the full chip to a common grid. Keep the COCO objects separate."""
    raw = ctx["load_pixels"](ctx["train_rows"][image_id])
    features = torch.from_numpy(ctx["prepare_features"](raw)).permute(2, 0, 1)
    image = F.interpolate(features[None], (SIZE, SIZE), mode="bilinear",
                          align_corners=False, antialias=True)[0]
    if not labelled:
        return image, raw.shape[:2]

    encoded = ctx["masks_by_image"][image_id]
    if not encoded:
        return image, np.empty((0, SIZE, SIZE), dtype=np.uint8)
    original = torch.from_numpy(rle.decode(encoded)).permute(2, 0, 1)
    masks = F.interpolate(original[:, None].float(), (SIZE, SIZE), mode="nearest-exact")[:, 0]
    masks = masks[masks.flatten(1).any(1)]
    return image, masks.byte().numpy()


def augment(sample, rng):
    image, masks = sample
    turns = int(rng.integers(4))
    if rng.random() < 0.5:
        image, masks = image.flip(2), np.flip(masks, 2)
    return image.rot90(turns, (1, 2)), target(np.rot90(masks, turns, (1, 2)))


def keep_instances(candidates):
    """Suppress duplicate masks across views, keeping at most ten per chip."""
    kept = []
    for item in sorted(candidates, key=lambda p: p["score"], reverse=True):
        if kept:
            previous = [p["segmentation"] for p in kept]
            overlap = rle.iou([item["segmentation"]], previous, [0] * len(kept))
            if overlap.max() > 0.6:
                continue
        kept.append(item)
        if len(kept) == 10:
            break
    return kept


def predict(ctx, model, postprocess, name, samples, views):
    """Undo each test-time transform before returning masks to original dimensions."""
    device = next(model.parameters()).device
    ids = list(samples)
    output = []
    for start in range(0, len(ids), 12):
        batch_ids = ids[start:start + 12]
        batch = torch.stack([samples[i][0] for i in batch_ids]).to(device)
        proposals = {i: [] for i in batch_ids}
        for view in range(views):
            turns = view % 4
            transformed = batch.flip(-1) if view >= 4 else batch
            transformed = transformed.rot90(turns, (-2, -1))
            predictions = decode(model, postprocess, transformed, name)
            for image_id, (scores, masks) in zip(batch_ids, predictions):
                if not len(masks):
                    continue
                masks = masks.rot90(-turns, (-2, -1))
                if view >= 4:
                    masks = masks.flip(-1)
                shape = samples[image_id][1]
                restored = F.interpolate(masks[:, None].float(), shape, mode="nearest-exact")
                for score, mask in zip(scores, restored[:, 0].numpy()):
                    binary = mask > 0.5
                    if binary.sum() >= 10 and float(score) > 0:
                        detection = ctx["encode_detection"](image_id, binary, score)
                        proposals[image_id].append(detection)
        for items in proposals.values():
            output.extend(keep_instances(items))
    return output
