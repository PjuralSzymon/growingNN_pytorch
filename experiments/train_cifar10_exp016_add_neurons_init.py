"""Experiment 016: how should AddNeurons initialize the grown layer?

Two ways to grow a dense layer are compared on the same trained checkpoints:

- ``rescale``  : what AddNeurons does. Old weights are blended into the wider matrix
                 (`resize_layer_output`, quasi-identity rescaling), also in the layers that read it.
- ``preserve`` : function-preserving growth, as WidenConv does it. Old weights keep their values
                 and positions, new neurons get random incoming weights, and the layers that read
                 them start from zero weights (`grow_layer_output` below), so the network's output
                 does not change. It is not in the library: AddNeurons kept the rescaling.

Design (paired): for each seed one base network is trained, then every arm starts from that same
checkpoint, sees the same batches in the same order, and gets a fresh optimizer at every growth
point (as `train_generations` does). The arms differ only in the growth step. ``none`` never grows.

Each finished unit (seed, arm) is written to ``units/``; ``progress.json`` and ``summary.json`` are
rewritten after every unit, so a partial report can be generated while the run is going.

Run:  python -u experiments/train_cifar10_exp016_add_neurons_init.py
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
import torchvision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from growingnn.actions.utils.layer_resize import (  # noqa: E402
    _keep_old_weights_and_zero_new_inputs,
    resize_layer_output,
)
from growingnn.core.config import PASSTHROUGH_MODULES_TO_UPDATE  # noqa: E402

DATA_DIR = ROOT / "experiments/data/cifar10"
DEFAULT_OUT = ROOT / "experiments/output/train_cifar10/runs/exp016_add_neurons_init"
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
GROWN_LAYERS = ("linear", "linear_mid")


def grow_layer_output(gm: fx.GraphModule, layer_id: str, new_width: int) -> fx.GraphModule:
    """Widen a Linear layer's output, propagate the width, and keep the network's function.

    As in `resize_conv_output`: old weights keep their values and positions, new neurons get the
    default random incoming weights, and every layer that reads them starts from zero weights.
    """
    layer = gm.get_submodule(layer_id)
    if not isinstance(layer, nn.Linear) or new_width <= layer.out_features:
        raise ValueError(f"{layer_id} must be a Linear layer that grows")
    before = {name: copy.deepcopy(module) for name, module in gm.named_modules()
              if isinstance(module, (nn.Conv2d, nn.Linear, *PASSTHROUGH_MODULES_TO_UPDATE))}
    resize_layer_output(gm, layer_id, new_width)
    _keep_old_weights_and_zero_new_inputs(gm, before)
    return gm


METHODS = {"rescale": resize_layer_output, "preserve": grow_layer_output}
PROBE_SIZE = 5000


class Net(nn.Module):
    """Small conv stem and two dense hidden layers of the same width (the layers that grow)."""

    def __init__(self, width: int):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.linear = nn.Linear(32 * 8 * 8, width)
        self.linear_mid = nn.Linear(width, width)
        self.linear2 = nn.Linear(width, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.conv2(x)))
        x = F.relu(self.linear(torch.flatten(x, 1)))
        x = F.relu(self.linear_mid(x))
        return self.linear2(x)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_data(device: torch.device, limit: int | None):
    def tensors(train: bool):
        ds = torchvision.datasets.CIFAR10(str(DATA_DIR), train=train, download=False)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div(255)
        x = (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
        y = torch.tensor(ds.targets)
        if limit:
            x, y = x[:limit], y[:limit]
        return x.to(device), y.to(device)

    return tensors(True), tensors(False)


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    """(mean loss, accuracy in %) in evaluation mode."""
    model.eval()
    loss, correct = 0.0, 0
    for i in range(0, len(x), 2000):
        out = model(x[i:i + 2000])
        loss += F.cross_entropy(out, y[i:i + 2000], reduction="sum").item()
        correct += (out.argmax(1) == y[i:i + 2000]).sum().item()
    return loss / len(x), 100.0 * correct / len(x)


def train_epoch(model, optimizer, x, y, batch_size: int, seed: int, epoch: int) -> tuple[float, float]:
    """One epoch. Batch order and flips depend only on (seed, epoch), so every arm sees the same data."""
    generator = torch.Generator().manual_seed(1_000_003 * seed + epoch)
    order = torch.randperm(len(x), generator=generator).to(x.device)
    flips = (torch.rand(len(x), generator=generator) < 0.5).to(x.device)
    model.train()
    loss_sum, correct = 0.0, 0
    for i in range(0, len(x), batch_size):
        idx = order[i:i + batch_size]
        xb = torch.where(flips[idx].view(-1, 1, 1, 1), x[idx].flip(3), x[idx])
        out = model(xb)
        loss = F.cross_entropy(out, y[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(idx)
        correct += (out.argmax(1) == y[idx]).sum().item()
    return loss_sum / len(x), 100.0 * correct / len(x)


def new_optimizer(model: nn.Module, args) -> torch.optim.Optimizer:
    return torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)


def epoch_row(epoch, model, train_stats, test) -> dict:
    test_loss, test_acc = evaluate(model, *test)
    return {"epoch": epoch, "train_loss": train_stats[0], "train_acc": train_stats[1],
            "test_loss": test_loss, "test_acc": test_acc}


def train_base(seed: int, args, train, test, device, out: Path) -> dict:
    """Train (or load) the base network of a seed: the shared starting point of all its arms."""
    path = out / "base" / f"seed_{seed}.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    torch.manual_seed(seed)
    model = Net(args.width).to(device)
    optimizer = new_optimizer(model, args)
    rows = []
    for epoch in range(args.base_epochs):
        stats = train_epoch(model, optimizer, *train, args.batch_size, seed, epoch)
        rows.append(epoch_row(epoch, model, stats, test))
    base = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "epochs": rows}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(base, path)
    return base


def grow(model: fx.GraphModule, method: str, ratio: float, seed: int, growth: int) -> dict:
    """Grow both dense hidden layers by *ratio* with *method*. Same random numbers for every arm."""
    torch.manual_seed(7919 * seed + growth)
    widths = {}
    for layer in GROWN_LAYERS:
        old = getattr(model, layer).out_features
        new = int(old * ratio)
        METHODS[method](model, layer, new)
        widths[layer] = [old, getattr(model, layer).out_features]
    return widths


def run_unit(seed: int, arm: dict, base: dict, args, train, test, device) -> dict:
    started = time.time()
    net = Net(args.width)
    net.load_state_dict(base["state_dict"])
    model = fx.symbolic_trace(net).to(device)
    probe_x, probe_y = train[0][:PROBE_SIZE], train[1][:PROBE_SIZE]
    rows = [dict(row) for row in base["epochs"]]
    growths = []
    epoch = args.base_epochs
    for growth in range(args.growths):
        event = {"growth": growth, "epoch": epoch}
        if arm["method"] != "none":
            model.eval()
            with torch.no_grad():
                logits_before = model(probe_x)
            test_before = evaluate(model, *test)
            probe_before = evaluate(model, probe_x, probe_y)
            event["widths"] = grow(model, arm["method"], arm["ratio"], seed, growth)
            model.to(device)
            model.eval()
            with torch.no_grad():
                event["mean_abs_logit_change"] = (model(probe_x) - logits_before).abs().mean().item()
                event["mean_abs_logit"] = logits_before.abs().mean().item()
            test_after = evaluate(model, *test)
            probe_after = evaluate(model, probe_x, probe_y)
            event.update(
                test_loss_before=test_before[0], test_acc_before=test_before[1],
                test_loss_after=test_after[0], test_acc_after=test_after[1],
                train_probe_loss_before=probe_before[0], train_probe_loss_after=probe_after[0],
            )
        else:
            event["test_acc_before"] = rows[-1]["test_acc"]
        event["params"] = sum(p.numel() for p in model.parameters())
        optimizer = new_optimizer(model, args)  # fresh at every growth point, also for `none`
        segment = []
        for _ in range(args.epochs_per_growth):
            stats = train_epoch(model, optimizer, *train, args.batch_size, seed, epoch)
            segment.append(epoch_row(epoch, model, stats, test))
            epoch += 1
        rows.extend(segment)
        event["test_acc_after_1_epoch"] = segment[0]["test_acc"]
        event["train_loss_first_epoch"] = segment[0]["train_loss"]
        event["epochs_to_recover"] = next(
            (i + 1 for i, row in enumerate(segment) if row["test_acc"] >= event["test_acc_before"]), None)
        growths.append(event)
    after = rows[args.base_epochs:]
    return {
        "seed": seed, "arm": arm["name"], "method": arm["method"], "ratio": arm["ratio"],
        "growths": growths, "epochs": rows,
        "final_test_acc": rows[-1]["test_acc"],
        "best_test_acc": max(row["test_acc"] for row in after),
        "mean_test_acc_after_base": statistics.fmean(row["test_acc"] for row in after),
        "final_train_loss": rows[-1]["train_loss"],
        "final_params": growths[-1]["params"],
        "seconds": round(time.time() - started, 1),
    }


# ---------------------------------------------------------------- summary

UNIT_METRICS = {
    "final_test_acc": lambda u: u["final_test_acc"],
    "best_test_acc": lambda u: u["best_test_acc"],
    "mean_test_acc_after_base": lambda u: u["mean_test_acc_after_base"],
    "final_train_loss": lambda u: u["final_train_loss"],
    "test_acc_change_at_growth": lambda u: _mean_growth(u, lambda g: g["test_acc_after"] - g["test_acc_before"]),
    "test_acc_after_1_epoch_vs_before": lambda u: _mean_growth(
        u, lambda g: g["test_acc_after_1_epoch"] - g["test_acc_before"]),
    "train_loss_first_epoch": lambda u: statistics.fmean(g["train_loss_first_epoch"] for g in u["growths"]),
    "relative_logit_change": lambda u: _mean_growth(u, lambda g: g["mean_abs_logit_change"] / g["mean_abs_logit"]),
}


def _mean_growth(unit: dict, value) -> float | None:
    if unit["method"] == "none":
        return None
    return statistics.fmean(value(g) for g in unit["growths"])


def _stats(values: list[float]) -> dict | None:
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values) if len(values) > 1 else None,
            "n": len(values), "values": values}


def build_summary(units: list[dict], arms: list[dict], args, status: str, done: int, total: int) -> dict:
    by_arm = {arm["name"]: sorted((u for u in units if u["arm"] == arm["name"]), key=lambda u: u["seed"])
              for arm in arms}
    arm_rows = []
    for arm in arms:
        rows = by_arm[arm["name"]]
        row = {"arm": arm["name"], "method": arm["method"], "ratio": arm["ratio"], "seeds": [u["seed"] for u in rows],
               "final_params": rows[0]["final_params"] if rows else None}
        for name, metric in UNIT_METRICS.items():
            row[name] = _stats([metric(u) for u in rows])
        recover = [g["epochs_to_recover"] for u in rows for g in u["growths"]]
        row["growths_recovered_within_segment"] = [sum(r is not None for r in recover), len(recover)]
        if rows:
            length = len(rows[0]["epochs"])
            row["mean_test_acc_by_epoch"] = [statistics.fmean(u["epochs"][i]["test_acc"] for u in rows)
                                             for i in range(length)]
            row["mean_train_loss_by_epoch"] = [statistics.fmean(u["epochs"][i]["train_loss"] for u in rows)
                                               for i in range(length)]
        arm_rows.append(row)

    paired = []  # preserve minus rescale, per ratio, on seeds that finished both
    for ratio in args.ratios:
        new = {u["seed"]: u for u in by_arm.get(f"preserve_x{ratio}", [])}
        old = {u["seed"]: u for u in by_arm.get(f"rescale_x{ratio}", [])}
        seeds = sorted(set(new) & set(old))
        entry = {"ratio": ratio, "seeds": seeds, "metrics": {}}
        for name, metric in UNIT_METRICS.items():
            diffs = [metric(new[s]) - metric(old[s]) for s in seeds]
            stats = _stats(diffs)
            if stats:
                stats["preserve_higher"] = sum(d > 0 for d in diffs)
            entry["metrics"][name] = stats
        paired.append(entry)

    return {
        "experiment": "016-add-neurons-initialization", "status": status, "done": done, "total": total,
        "updated_at": now(),
        "settings": {k: getattr(args, k) for k in (
            "seeds", "ratios", "width", "base_epochs", "growths", "epochs_per_growth", "batch_size", "lr",
            "train_limit")},
        "arms": arm_rows, "paired_preserve_minus_rescale": paired,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--ratios", type=float, nargs="+", default=[1.1, 1.5, 2.0])
    parser.add_argument("--width", type=int, default=32, help="starting width of both dense hidden layers")
    parser.add_argument("--base-epochs", type=int, default=10)
    parser.add_argument("--growths", type=int, default=3)
    parser.add_argument("--epochs-per-growth", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--train-limit", type=int, default=None, help="use only the first N images (smoke test)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.out
    arms = [{"name": "none", "method": "none", "ratio": None}]
    for ratio in args.ratios:
        for method in METHODS:
            arms.append({"name": f"{method}_x{ratio}", "method": method, "ratio": ratio})
    plan = [(seed, arm) for seed in args.seeds for arm in arms]
    train, test = load_data(device, args.train_limit)
    started_at, started = now(), time.time()

    def unit_path(seed, arm):
        return out / "units" / f"seed_{seed}__{arm['name']}.json"

    def publish(status: str, current: str | None) -> None:
        units = [json.loads(unit_path(s, a).read_text(encoding="utf-8")) for s, a in plan if unit_path(s, a).exists()]
        write_json(out / "summary.json", build_summary(units, arms, args, status, len(units), len(plan)))
        write_json(out / "progress.json", {
            "status": status, "done": len(units), "total": len(plan), "current": current,
            "started_at": started_at, "updated_at": now(), "elapsed_seconds": round(time.time() - started, 1)})

    try:
        for seed, arm in plan:
            name = f"seed {seed} {arm['name']}"
            if unit_path(seed, arm).exists():
                continue
            publish("running", name)
            print(f"START {name}", flush=True)
            base = train_base(seed, args, train, test, device, out)
            unit = run_unit(seed, arm, base, args, train, test, device)
            write_json(unit_path(seed, arm), unit)
            jump = UNIT_METRICS["test_acc_change_at_growth"](unit)
            print(f"DONE {name}: final test {unit['final_test_acc']:.2f}%, "
                  f"change at growth {'n/a' if jump is None else f'{jump:+.2f} pp'}, {unit['seconds']} s", flush=True)
        publish("complete", None)
    except BaseException:
        publish("failed", None)
        raise


if __name__ == "__main__":
    main()
