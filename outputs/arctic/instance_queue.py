"""Run four instance segmentation experiments after the semantic queue finishes."""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import fcntl
import math
from pathlib import Path
import subprocess
import sys
import time

import overnight as q

NAMES = ["rf_detr_seg_nano", "yolo11x_seg", "yolov8x_seg", "yolo26x_seg"]
FOLDER = q.PROJECT / "runs/instances_01"
EPOCHS = 100
BATCH = 16


def status(state, model=None, epoch=0):
    record = dict(state=state, model=model, epoch=epoch, updated=time.strftime("%F %T"))
    q.save(FOLDER / "status.json", record)
    print(record, flush=True)


def power(name, epoch=0):
    if not q.on_power():
        status("Waiting for AC power", name, epoch)
        while not q.on_power():
            time.sleep(20)


def load_context():
    # Reuse the frozen split, feature transforms, COCO encoding and evaluator.
    # This loads definitions only. No U-Net or other network is constructed.
    return q.experiment("unet_plus_plus")


def train(name):
    import random
    import numpy as np
    import torch
    import native_instances as native

    power(name)
    status("Loading", name)
    ctx = load_context()
    device = ctx["device"]
    if device != "mps":
        raise RuntimeError("The overnight queue requires the Mac GPU.")
    run = q.FOLIO / f"overnight_01--{name}"
    run.mkdir(parents=True, exist_ok=False)
    split = ctx["split"]
    lr = 0.0001 if name == native.RF else 0.0008
    config = dict(model_name=name, seed=42, split="grouped", input_channels=16,
                  contrast=True, size=native.SIZE, batch=BATCH, epochs=EPOCHS,
                  pretrained=False, optimizer="AdamW", lr=lr, augmentation="rot90 and flip",
                  loss="native instance loss", geometry="resize whole chip to square")
    q.save(run / "config.json", config)
    q.save(run / "split.json", split)
    truth = run / "validation_truth.json"
    q.save(truth, ctx["validation_truth"](split["val"]))
    random.seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    model, criterion, postprocess = native.build(name, device)
    training = [native.chip(ctx, i, True) for i in split["train"]]
    validation = {i: native.chip(ctx, i, False) for i in split["val"]}
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=lr / 10)
    history, checks = [], []
    best = -1
    for epoch in range(1, EPOCHS + 1):
        power(name, epoch - 1)
        status("Training", name, epoch)
        start = time.monotonic()
        model.train()
        order = rng.permutation(len(training))
        total = 0.0
        for offset in range(0, len(order), BATCH):
            indices = order[offset:offset + BATCH]
            batch = [native.augment(training[i], rng) for i in indices]
            images, targets = zip(*batch)
            optimizer.zero_grad(set_to_none=True)
            loss = native.loss_for_batch(model, criterion, torch.stack(images).to(device), targets, name)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(indices)
        if not math.isfinite(total):
            raise ValueError(f"Nonfinite loss at epoch {epoch}")
        history.append(dict(epoch=epoch, loss=total / len(order), lr=optimizer.param_groups[0]["lr"],
                            seconds=time.monotonic() - start))
        q.save(run / "history.json", history)
        schedule.step()
        if hasattr(criterion, "update"):
            criterion.update()
        if epoch % 10:
            continue
        checkpoint = run / f"epoch{epoch}.pt"
        q.checkpoint(checkpoint, dict(weights=model.state_dict(), model_name=name, epoch=epoch, input_channels=16))
        power(name, epoch)
        status("Checking single-view AP", name, epoch)
        detections = native.predict(ctx, model, postprocess, name, validation, 1)
        scores = ctx["evaluate"](truth, detections)
        checks.append(dict(epoch=epoch, views=1, **scores))
        q.save(run / "checks.json", checks)
        if scores["AP"] > best:
            best = scores["AP"]
            q.save(run / "best.json", dict(epoch=epoch, checkpoint=checkpoint.name, views=1, scores=scores))

    digest = ctx["fingerprint"](checkpoint)
    info = dict(model_name=name, input_channels=16, parameters=sum(p.numel() for p in model.parameters()),
                checkpoint=str(checkpoint.relative_to(q.PROJECT)), sha256=digest, torch=str(torch.__version__), device=device)
    power(name, EPOCHS)
    status("Scoring eight views", name, EPOCHS)
    detections = native.predict(ctx, model, postprocess, name, validation, 8)
    ctx.update(run=run, model_info=info, settings=dict(mask_nms=0.6, area=10, max_dets=10),
               total_epochs=EPOCHS, detections=detections, detection_info=(info, 8), VIEWS=8)
    exec((q.QUEUE / "score.py").read_text(), ctx)
    q.save(run / "complete.json", info)
    q.save(FOLDER / f"{name}.json", ctx["result"])


def run_queue():
    FOLDER.mkdir(exist_ok=True)
    with (FOLDER / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        q.save(FOLDER / "plan.json", dict(models=NAMES, epochs=EPOCHS, seed=42, check_every=10))
        status("Waiting for first five models")
        while not q.read(q.QUEUE / "status.json")["state"].startswith("Finished"):
            time.sleep(20)
        errors = {}
        for name in NAMES:
            if (FOLDER / f"{name}.json").exists():
                continue
            if (q.FOLIO / f"overnight_01--{name}").exists():
                errors[name] = "Existing incomplete run preserved"
                continue
            power(name)
            cmd = ["/usr/bin/caffeinate", "-s", sys.executable, "-u", str(Path(__file__).resolve()), "--worker", name]
            if subprocess.run(cmd, cwd=q.ROOT).returncode:
                errors[name] = "See instance worker log"
                q.save(FOLDER / "errors.json", errors)
        q.save(FOLDER / "errors.json", errors)
        status("Finished with errors" if errors else "Finished")


if __name__ == "__main__":
    os.chdir(q.ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=NAMES)
    args = parser.parse_args()
    if args.worker:
        train(args.worker)
    else:
        run_queue()
