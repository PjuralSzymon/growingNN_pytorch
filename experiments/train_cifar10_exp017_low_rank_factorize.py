"""Experiment 017: how LowRankFactorize should split a layer, and how much.

Record of a finished run (2026-11-26); it does not run on the current library. It compared the
truncated SVD with a data-aware decomposition and a measured amount rule (`Projection`,
`output_moments`, `principal_directions`, `growingnn/actions/utils/amount.py`). After three epochs
of training both decompositions ended equal, and both extras did weight math while listing
candidates, so they were removed from the library by 2026-12-01 and LowRankFactorize kept the
truncated SVD. The report's numbers come from the run's saved unit files.

All measurements use trained CIFAR-10 networks and the code in growingnn/actions.

Networks: two VGG-style networks trained here (4 convolutions with BatchNorm, two hidden dense
layers; seeds 1 and 2; a network file already in `networks/` is loaded instead of trained) and three grown networks from Experiment 011
(`exp011_grown_arch_standard_train/{starter_deep,top01,top05}`, a large dense layer after two
convolutions).

Data: calibration = 1000 training images (seed 0); held-out calibration = 1000 of the first 5000
test images; evaluation = the last 5000 test images, used for nothing else.

Phases (each unit is written to `units/` as soon as it ends; `summary.json` and `progress.json`
are rewritten after every unit):

- `decomposition`, unit = (network, layer): for layer savings 20-90%, the accuracy change of the
  truncated SVD and of the data-aware decomposition (with and without the BatchNorm weighting),
  and for the SVD and the data-aware one the measures a selection rule could use: relative loss
  rise, KL from the original predictions and share of changed predictions, on training and on
  held-out calibration images.
- `rule`, unit = network: the candidates the action code generates with its defaults
  (LowRankFactorize and DelNeurons), executed one at a time: parameters removed, accuracy change.
- `finetune`, unit = (network, layer, arm): after the change, 3 epochs of SGD (learning rate 0.02,
  cosine to 0, momentum 0.9, weight decay 5e-4, fresh optimizer, same batches for every arm);
  test accuracy after each epoch. Arms: no change; truncated SVD and data-aware at 50% layer
  saving; data-aware unbalanced split at 50%; data-aware at 70% and 85%.

Run:  python -u experiments/train_cifar10_exp017_low_rank_factorize.py [--phases decomposition rule finetune]
"""

from __future__ import annotations

import argparse
import copy
import json
import os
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

from growingnn.actions.delete_neurons import DelNeurons  # noqa: E402
from growingnn.actions.low_rank_factorize import (  # noqa: E402
    LowRankFactorize,
    Projection,
    factorization_targets,
    factorize_layer,
    find_target,
    output_moments,
    principal_directions,
)
from growingnn.actions.utils.amount import Calibration, layer_statistics  # noqa: E402
from growingnn.core.traced_model import TracedModel  # noqa: E402

DATA_DIR = ROOT / "experiments/data/cifar10"
OUT = ROOT / "experiments/output/train_cifar10/runs/exp017_low_rank_factorize"
EXP011 = ROOT / "experiments/output/train_cifar10/runs/exp011_grown_arch_standard_train"
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
SAVINGS = (0.2, 0.35, 0.5, 0.65, 0.8, 0.9)
FINETUNE = (("vgg_s1", "conv4"), ("top05", "linear"))
FINETUNE_ARMS = (("none", None, None), ("svd_50", "svd", 0.5), ("data_50", "data", 0.5),
                 ("data_50_unbalanced", "data_unbalanced", 0.5), ("data_70", "data", 0.7),
                 ("data_85", "data", 0.85))
EPOCHS, LR = 3, 0.02
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- files


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------------- data and networks


def load_tensors(train: bool):
    ds = torchvision.datasets.CIFAR10(str(DATA_DIR), train=train, download=False)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div(255)
    x = (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
    return x, torch.tensor(ds.targets)


class Data:
    def __init__(self):
        self.x_train, self.y_train = (t.to(device) for t in load_tensors(True))  # 614 MB on the GPU
        x_test, y_test = (t.to(device) for t in load_tensors(False))
        self.x_held, self.y_held = x_test[:5000], y_test[:5000]
        self.x_eval, self.y_eval = x_test[5000:], y_test[5000:]
        idx = torch.randperm(len(self.x_train), generator=torch.Generator().manual_seed(0))[:1000]
        self.calibration = Calibration(self.x_train[idx.to(device)], self.y_train[idx.to(device)],
                                       nn.CrossEntropyLoss())
        idx = torch.randperm(5000, generator=torch.Generator().manual_seed(0))[:1000].to(device)
        self.held_calibration = Calibration(self.x_held[idx], self.y_held[idx], nn.CrossEntropyLoss())


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    loss, correct = 0.0, 0
    for i in range(0, len(x), 500):
        out = model(x[i:i + 500])
        loss += F.cross_entropy(out, y[i:i + 500], reduction="sum").item()
        correct += (out.argmax(1) == y[i:i + 500]).sum().item()
    return loss / len(x), 100.0 * correct / len(x)


def train_epoch(model, optimizer, data: Data, seed: int, epoch: int, scheduler=None) -> float:
    generator = torch.Generator().manual_seed(1_000_003 * seed + epoch)
    order = torch.randperm(len(data.x_train), generator=generator).to(device)
    flips = (torch.rand(len(data.x_train), generator=generator) < 0.5).to(device)
    model.train()
    total = 0.0
    for i in range(0, len(order), 128):
        idx = order[i:i + 128]
        xb = data.x_train[idx]
        xb = torch.where(flips[idx].view(-1, 1, 1, 1), xb.flip(3), xb)
        loss = F.cross_entropy(model(xb), data.y_train[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += loss.item() * len(idx)
    return total / len(order)


class Vgg(nn.Module):
    def __init__(self, widths=(32, 64, 128, 128), hidden=256):
        super().__init__()
        a, b, c, d = widths
        self.conv1 = nn.Conv2d(3, a, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(a)
        self.conv2 = nn.Conv2d(a, b, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(b)
        self.conv3 = nn.Conv2d(b, c, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(c)
        self.conv4 = nn.Conv2d(c, d, 3, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(d)
        self.pool = nn.MaxPool2d(2)
        self.linear = nn.Linear(d * 16, hidden)
        self.linear2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = F.relu(self.linear(torch.flatten(x, 1)))
        x = F.relu(self.linear2(x))
        return self.head(x)


class Exp011Net(nn.Module):
    """The grown Experiment 011 architecture (conv1 -> bn1 -> relu -> pool -> conv2 -> relu -> linear -> linear2)."""

    def __init__(self, state):
        super().__init__()
        c1, c2 = state["conv1.weight"].shape[0], state["conv2.weight"].shape[0]
        hidden = state["linear.weight"].shape[0]
        self.conv1 = nn.Conv2d(3, c1, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c1)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1, bias=False)
        self.linear = nn.Linear(c2 * 256, hidden)
        self.linear2 = nn.Linear(hidden, 10)
        self.load_state_dict(state)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = F.relu(self.conv2(x))
        return self.linear2(F.relu(self.linear(torch.flatten(x, 1))))


def vgg(seed: int, data: Data) -> nn.Module:
    path = OUT / "networks" / f"vgg_s{seed}.pt"
    model = Vgg()
    if path.exists():
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model.to(device)
    print(f"START train vgg_s{seed}", flush=True)
    torch.manual_seed(seed)
    model = model.to(device)
    epochs = 20
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 0.1, total_steps=epochs * ((len(data.x_train) + 127) // 128))
    for epoch in range(epochs):
        loss = train_epoch(model, optimizer, data, seed, epoch, scheduler)
        print(f"   vgg_s{seed} epoch {epoch + 1}/{epochs}: training loss {loss:.3f}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"DONE train vgg_s{seed}: test {evaluate(model, data.x_eval, data.y_eval)[1]:.2f}%", flush=True)
    return model


def networks(data: Data, only: list[str] | None = None) -> dict[str, fx.GraphModule]:
    wanted = only or ["vgg_s1", "vgg_s2", "starter_deep", "top01", "top05"]
    out = {f"vgg_s{s}": vgg(s, data) for s in (1, 2) if f"vgg_s{s}" in wanted}
    for name in ("starter_deep", "top01", "top05"):
        if name not in wanted:
            continue
        state = torch.load(EXP011 / name / "architecture.pt", map_location="cpu", weights_only=True)
        out[name] = Exp011Net(state).to(device)
    return {name: fx.symbolic_trace(model).eval() for name, model in out.items()}


def traced(gm: fx.GraphModule) -> TracedModel:
    return TracedModel.create(copy.deepcopy(gm), (1, 3, 32, 32))


def params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- decompositions


def rank_for_saving(target, saving: float) -> int:
    rows, cols = target.shape
    return max(1, int((1 - saving) * rows * cols / (rows + cols)))


def projection(gm, target, data: Data, weighted: bool = True) -> Projection:
    m = output_moments(gm, [target], data.calibration)[target.layer_id]
    if not weighted:
        m.scale = torch.ones_like(m.scale)
    return Projection(principal_directions(m), m.scale, m.mean)


def factorized(gm, layer, rank, how: str, data: Data, full: Projection | None = None) -> fx.GraphModule:
    """A copy of *gm* with *layer* factorized at *rank* by method *how*."""
    out = copy.deepcopy(gm)
    if how == "svd":
        factorize_layer(out, layer, rank)
        return out
    if full is None:
        full = projection(out, find_target(out, layer), data, weighted=(how != "data_unweighted"))
    factorize_layer(out, layer, rank, Projection(full.directions[:, :rank].contiguous(), full.scale, full.mean))
    if how == "data_unbalanced":
        # Same product, all of the scale in the first layer, orthonormal directions in the second.
        second_id = find_target(out, layer).second_id
        first_mod, second_mod = out.get_submodule(layer), out.get_submodule(second_id)
        u = full.directions[:, :rank].to(first_mod.weight)
        d = full.scale.to(first_mod.weight)
        product = (second_mod.weight.reshape(second_mod.weight.shape[0], -1)
                   @ first_mod.weight.reshape(rank, -1))
        with torch.no_grad():
            first_mod.weight.copy_((u.T @ (d[:, None] * product)).reshape(first_mod.weight.shape))
            second_mod.weight.copy_((u / d[:, None]).reshape(second_mod.weight.shape))
    return out


@torch.no_grad()
def outputs(model, x):
    model.eval()
    return torch.cat([model(x[i:i + 500]) for i in range(0, len(x), 500)])


def change_measures(reference: torch.Tensor, model, calibration: Calibration) -> dict[str, float]:
    out = outputs(model, calibration.inputs)
    p, q = F.log_softmax(reference, 1), F.log_softmax(out, 1)
    before = F.cross_entropy(reference, calibration.targets).item()
    return {"rel_loss": F.cross_entropy(out, calibration.targets).item() / before - 1,
            "kl": (p.exp() * (p - q)).sum(1).mean().item(),
            "changed": (out.argmax(1) != reference.argmax(1)).float().mean().item()}


def decomposition_unit(net: str, gm, layer: str, data: Data) -> dict:
    base_acc = evaluate(gm, data.x_eval, data.y_eval)[1]
    total = params(gm)
    target = find_target(gm, layer)
    layer_params = target.params
    reference = {"train": outputs(gm, data.calibration.inputs), "held": outputs(gm, data.held_calibration.inputs)}
    full = {"data": projection(gm, target, data), "data_unweighted": projection(gm, target, data, weighted=False)}
    rows = []
    for saving in SAVINGS:
        rank = rank_for_saving(target, saving)
        row = {"saving": saving, "rank": rank}
        for how in ("svd", "data_unweighted", "data"):
            cut = factorized(gm, layer, rank, how, data, full.get(how))
            row[f"{how}_d_acc"] = evaluate(cut, data.x_eval, data.y_eval)[1] - base_acc
            if how == "data":
                row["model_saving"] = (total - params(cut)) / total
            if how in ("data", "svd"):
                prefix = "" if how == "data" else "svd_"
                for source, cal in (("train", data.calibration), ("held", data.held_calibration)):
                    for key, value in change_measures(reference[source], cut, cal).items():
                        row[f"{prefix}{source}_{key}"] = value
        rows.append(row)
    calibration_loss, calibration_acc = evaluate(gm, data.calibration.inputs, data.calibration.targets)
    return {"net": net, "layer": layer, "shape": list(target.shape), "layer_params": layer_params,
            "model_params": total, "base_acc": base_acc, "calibration_loss": calibration_loss,
            "calibration_acc": calibration_acc, "rows": rows}


def rule_unit(net: str, gm, data: Data) -> dict:
    t = traced(gm)
    base_acc = evaluate(t.gm, data.x_eval, data.y_eval)[1]
    total = params(t.gm)
    started = time.time()
    lowrank = LowRankFactorize.generate_all_actions(t, calibration=data.calibration)
    lowrank_seconds = time.time() - started
    started = time.time()
    stats = layer_statistics(t.gm, data.calibration)
    delete = DelNeurons.generate_all_actions(t, calibration=data.calibration, statistics=stats)
    delete_seconds = time.time() - started
    actions = []
    for action in lowrank + delete:
        trial = traced(t.gm)
        action.execute(trial)
        entry = {"action": type(action).__name__, "layer": action.params[0],
                 "model_saving": (total - params(trial.gm)) / total,
                 "d_acc": evaluate(trial.gm, data.x_eval, data.y_eval)[1] - base_acc}
        if isinstance(action, LowRankFactorize):
            target = find_target(t.gm, action.params[0])
            entry.update(rank=action.params[1], width=min(target.shape))
        else:
            entry.update(kept=len(action.params[2]), width=t.gm.get_submodule(action.params[0]).out_features)
        actions.append(entry)
    return {"net": net, "base_acc": base_acc, "model_params": total, "actions": actions,
            "generation_seconds": {"LowRankFactorize": lowrank_seconds, "DelNeurons": delete_seconds}}


def finetune_unit(net: str, gm, layer: str, arm: tuple, data: Data) -> dict:
    name, how, saving = arm
    model = copy.deepcopy(gm)
    rank = None
    if how is not None:
        rank = rank_for_saving(find_target(gm, layer), saving)
        model = factorized(gm, layer, rank, how, data)
    torch.manual_seed(1)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
    steps = EPOCHS * ((len(data.x_train) + 127) // 128)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    accs = [evaluate(model, data.x_eval, data.y_eval)[1]]
    for epoch in range(EPOCHS):
        train_epoch(model, optimizer, data, 1, 100 + epoch, scheduler)
        accs.append(evaluate(model, data.x_eval, data.y_eval)[1])
    return {"net": net, "layer": layer, "arm": name, "method": how, "layer_saving": saving, "rank": rank,
            "params": params(model), "test_acc_by_epoch": accs}


# ----------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--phases", nargs="+", default=["decomposition", "rule", "finetune"])
    parser.add_argument("--nets", nargs="+", default=None, help="only these networks (smoke test)")
    parser.add_argument("--out", type=Path, default=None, help="run folder (default: the experiment's)")
    args = parser.parse_args()
    global OUT
    OUT = args.out or OUT
    data = Data()
    nets = networks(data, args.nets)

    plan = []
    if "decomposition" in args.phases:
        for net, gm in nets.items():
            for target in factorization_targets(gm):
                plan.append(("decomposition", net, target.layer_id, None))
    if "rule" in args.phases:
        plan += [("rule", net, None, None) for net in nets]
    if "finetune" in args.phases:
        plan += [("finetune", net, layer, arm) for net, layer in FINETUNE if net in nets for arm in FINETUNE_ARMS]

    def unit_path(phase, net, layer, arm):
        parts = [phase, net] + ([layer] if layer else []) + ([arm[0]] if arm else [])
        return OUT / "units" / ("__".join(parts) + ".json")

    started_at, started = now(), time.time()

    def publish(status: str, current: str | None) -> None:
        units = [json.loads(unit_path(*u).read_text(encoding="utf-8")) for u in plan if unit_path(*u).exists()]
        summary = {"experiment": "017-low-rank-factorize", "status": status, "done": len(units), "total": len(plan),
                   "updated_at": now(), "savings": SAVINGS, "finetune_epochs": EPOCHS, "finetune_lr": LR,
                   "decomposition": [u for u in units if u.get("phase") == "decomposition"],
                   "rule": [u for u in units if u.get("phase") == "rule"],
                   "finetune": [u for u in units if u.get("phase") == "finetune"]}
        write_json(OUT / "summary.json", summary)
        write_json(OUT / "progress.json", {"status": status, "done": len(units), "total": len(plan), "current": current,
                                           "started_at": started_at, "updated_at": now(),
                                           "elapsed_seconds": round(time.time() - started, 1)})

    try:
        for unit in plan:
            phase, net, layer, arm = unit
            label = " ".join(str(p if not isinstance(p, tuple) else p[0]) for p in unit if p is not None)
            if unit_path(*unit).exists():
                continue
            publish("running", label)
            print(f"START {label}", flush=True)
            t0 = time.time()
            if phase == "decomposition":
                result = decomposition_unit(net, nets[net], layer, data)
                key = f"{len(result['rows'])} savings"
            elif phase == "rule":
                result = rule_unit(net, nets[net], data)
                key = f"{len(result['actions'])} candidates"
            else:
                result = finetune_unit(net, nets[net], layer, arm, data)
                key = " ".join(f"{a:.2f}" for a in result["test_acc_by_epoch"])
            result.update(phase=phase, seconds=round(time.time() - t0, 1))
            write_json(unit_path(*unit), result)
            print(f"DONE {label}: {key}, {result['seconds']} s", flush=True)
        publish("complete", None)
    except BaseException:
        publish("failed", None)
        raise


if __name__ == "__main__":
    main()
