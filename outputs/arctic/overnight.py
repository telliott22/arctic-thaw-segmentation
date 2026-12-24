"""One local, serial, AC-powered run of the model definitions saved from Folio."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parents[1]
FOLIO = PROJECT / "runs/folio"
NAME = "overnight_01"
QUEUE = PROJECT / "runs" / NAME
MODELS = ["unet_plus_plus", "deeplab_v3_plus", "segformer_b0", "depthmatch", "sam"]


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def status(state, model=None, epoch=0):
    record = dict(state=state, model=model, epoch=epoch, updated=time.strftime("%F %T"))
    save(QUEUE / "status.json", record)
    print(record, flush=True)


def on_power():
    # Fail closed if power status is unavailable.
    try:
        battery = subprocess.check_output(
            ["/usr/bin/pmset", "-g", "batt"], text=True, timeout=10
        )
        return "'AC Power'" in battery.splitlines()[0]
    except (OSError, IndexError, subprocess.SubprocessError):
        return False


def wait_for_power(model, epoch=0):
    if not on_power():
        status("Waiting for AC power", model, epoch)
        while not on_power():
            time.sleep(20)


def prepare():
    """Freeze just the cells used for this run, excluding previews and exports."""
    import nbformat

    notebook, = ROOT.glob("*.ipynb")
    cells = {c.id: c.source for c in nbformat.read(notebook, 4).cells}

    def snippets(ids):
        return "\n\n".join(cells[key] for key in ids.split())

    parts = [
        snippets("5cc71d69 9b97ed23 5dbf3a2e 680173dc 9eeeb295 c03cbfc8"),
        cells["020bb4fb"].split("example_features =")[0],
        snippets("b0f79106 ca3a9c59"),
        "def overnight_schedule" + cells["a231515a"].split("def overnight_schedule")[1].split("\n\n\nif RUN_NAME")[0],
        snippets("d4701123 df0c3bb1 1994d0b0 220fc7d8 d1d11360"),
        snippets("cc7ef8a6 51a700d6 fcefb7c2 d3926ad7 ccdcd732"),
        cells["86b888cf"].split("demo_inputs, demo_targets =")[0],
        cells["e8a31df7"].split("pixel_loss, dice_loss = losses(demo_logits")[0],
        snippets("3816359e 758444e0 94cc92a6 3df9fd25"),
        "STAGES = overnight_schedule(MODEL_NAME)\ninput_channels = 16 if CONTRAST else 8",
        snippets("10c648c7 44338aab cd66484c 9e626e29 0f7e4a60"),
        snippets("58110e16 748a96f3 e1403adf 61ee1564 fbcf812c"),
    ]
    code = "\n\n".join(parts).replace("from outputs.arctic.vendor.", "from vendor.")
    final = cells["17dbeaa4"]
    compile(code, "experiment.py", "exec")
    compile(final, "score.py", "exec")
    # Rebuild the grouped split from the supplied data on a clean installation.
    setup = {}
    split_code = snippets("5cc71d69 9b97ed23 5dbf3a2e 680173dc 9eeeb295 c03cbfc8 60a98617 d6f4b142 8d1a3f7c 8b39a1fc")
    exec(compile(split_code, "grouped_split.py", "exec"), setup)
    split = setup["grouped"]
    assert setup["SPLIT"] == "grouped" and setup["SEED"] == 42
    assert len(split["train"]) == 605 and len(split["val"]) == 151
    assert not set(split["train"]).intersection(split["val"])
    if any((FOLIO / f"{NAME}--{name}").exists() for name in MODELS):
        raise FileExistsError("These run names are already in use.")
    QUEUE.mkdir(parents=True, exist_ok=False)
    (QUEUE / "experiment.py").write_text(code)
    (QUEUE / "score.py").write_text(final)
    shutil.copytree(PROJECT / "vendor", QUEUE / "vendor", ignore=shutil.ignore_patterns("__pycache__"))
    save(QUEUE / "split.json", split)
    save(QUEUE / "plan.json", dict(models=MODELS, epochs=100, check_every=10, seed=42))
    status("Prepared")


def experiment(name):
    context = dict(MODEL_NAME=name, RUN_NAME=NAME, split=read(QUEUE / "split.json"))
    path = QUEUE / "experiment.py"
    sys.path.insert(0, str(QUEUE))
    exec(compile(path.read_text(), str(path), "exec"), context)
    assert context["SPLIT"] == "grouped" and context["SEED"] == 42
    assert context["total_epochs"] == 100 and context["VIEWS"] == 8
    assert set(context["train_rows"]) == set(context["split"]["train"] + context["split"]["val"])
    return context


def checkpoint(path, state):
    import torch

    temporary = path.with_suffix(".partial")
    torch.save(state, temporary)
    temporary.replace(path)


def train(name):
    import numpy as np
    import torch
    from copy import deepcopy

    wait_for_power(name)
    status("Loading", name)
    ctx = experiment(name)
    if ctx["device"] != "mps":
        raise RuntimeError("The overnight queue requires the local Mac GPU.")
    run = ctx["run"]
    assert run == FOLIO / f"{NAME}--{name}"
    run.mkdir(parents=True, exist_ok=False)
    split = ctx["split"]
    save(run / "config.json", ctx["training_config"])
    save(run / "split.json", split)
    truth = run / "validation_truth.json"
    save(truth, ctx["validation_truth"](split["val"]))
    settings = dict(threshold=ctx["THRESHOLD"], area=ctx["MIN_AREA"], rank="margin", extra=ctx["EXTRA_CUTS"])
    torch.manual_seed(ctx["SEED"])
    rng = np.random.default_rng(ctx["SEED"])
    model = ctx["build_model"](name, ctx["input_channels"]).to("mps")
    ctx["model"] = model
    teacher = deepcopy(model).eval().requires_grad_(False) if name == "depthmatch" else None
    samples = [ctx["prepare_training_chip"](i) for i in split["train"]]
    (epochs, rate), = ctx["STAGES"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=rate / 10)
    history, checks = [], []
    best = -1
    for epoch in range(1, epochs + 1):
        wait_for_power(name, epoch - 1)
        status("Training", name, epoch)
        started = time.monotonic()
        loss = ctx["train_one_epoch"](model, samples, optimizer, rng, teacher, epoch - 1)
        if not math.isfinite(loss):
            raise ValueError(f"Nonfinite loss at epoch {epoch}")
        history.append(dict(epoch=epoch, stage=1, loss=loss, lr=optimizer.param_groups[0]["lr"],
                            seconds=time.monotonic() - started))
        save(run / "history.json", history)
        schedule.step()
        if epoch % 10:
            continue
        state = dict(weights=model.state_dict(), model_name=name, epoch=epoch, input_channels=ctx["input_channels"])
        path = run / f"epoch{epoch}.pt"
        checkpoint(path, state)
        wait_for_power(name, epoch)
        status("Checking single-view AP", name, epoch)
        model.eval()
        maps = ctx["infer"](ctx["train_rows"], split["val"], 1)
        scores = ctx["evaluate"](truth, ctx["predict"](maps, settings))
        checks.append(dict(epoch=epoch, views=1, **scores))
        save(run / "checks.json", checks)
        if scores["AP"] > best:
            best = scores["AP"]
            save(run / "best.json", dict(epoch=epoch, checkpoint=path.name, views=1, scores=scores))

    digest = ctx["fingerprint"](path)
    save(run / "complete.json", dict(sha256=digest, torch=str(torch.__version__), device="mps"))
    wait_for_power(name, epochs)
    status("Scoring eight views", name, epochs)
    info = dict(model_name=name, input_channels=ctx["input_channels"],
                parameters=sum(p.numel() for p in model.parameters()),
                checkpoint=str(path.relative_to(PROJECT)), sha256=digest,
                torch=str(torch.__version__), device="mps")
    maps = ctx["infer"](ctx["train_rows"], split["val"], ctx["VIEWS"])
    ctx.update(model_info=info, settings=settings, detections=ctx["predict"](maps, settings),
               detection_info=(info, ctx["VIEWS"]))
    # Section 13 checks the six metrics against the official CLI.
    exec((QUEUE / "score.py").read_text(), ctx)
    save(QUEUE / f"{name}.json", ctx["result"])


def run_queue():
    with (QUEUE / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        errors = {}
        for name in MODELS:
            if (QUEUE / f"{name}.json").exists():
                continue
            if (FOLIO / f"{NAME}--{name}").exists():
                errors[name] = "Existing incomplete run preserved. See the queue log."
                continue
            wait_for_power(name)
            # -s prevents idle system sleep only while on AC. The display can sleep.
            command = ["/usr/bin/caffeinate", "-s", sys.executable, "-u", str(Path(__file__).resolve()), "--worker", name]
            result = subprocess.run(command, cwd=ROOT)
            if result.returncode:
                errors[name] = f"Worker exited with code {result.returncode}. See the queue log."
                save(QUEUE / "errors.json", errors)
        save(QUEUE / "errors.json", errors)
        status("Finished with errors" if errors else "Finished")


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--run", action="store_true")
    action.add_argument("--worker", choices=MODELS)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.worker:
        train(args.worker)
    else:
        run_queue()
