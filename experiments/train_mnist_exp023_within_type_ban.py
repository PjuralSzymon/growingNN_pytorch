"""
Experiment 023: the group ban ranked inside each action type, on MNIST with many seeds, on the CPU.

Question: Experiment 022 ranked all type-and-place groups together. That filter cut 42% of the root
actions, but in most searches a whole action type was out (for example every action that adds a conv
layer), and two of its 16 runs never added a conv layer and stayed under 60% test accuracy. Does the
GroupBanFilter default, which ranks the places inside each action type and never bans a type as a whole,
grow a model as accurate as the unfiltered search, while measuring fewer root actions?

Setup: exactly the Experiment 022 recipe, seeds and CPU settings, so its three arms are the baselines.

Arms (same starter, data order and seeds; only the filter differs):
- mc2: Monte Carlo 2, every root action searched. Reused from Experiment 022.
- mc2_group_ban_50: the first filter (action types, worst 50%, one search). Reused from Experiment 022.
- mc2_place_ban: all type-and-place groups ranked together (worst 40%, 3 searches, at most 60% banned).
  Reused from Experiment 022.
- mc2_within_type: GroupBanFilter() with its defaults: the worst 50% of each action type's places banned
  for 3 searches, at most 60% of a type's places banned at once. Run here.

Reused runs: before the first unit, the finished Experiment 022 v1 results are copied into this output
folder (their result.json, marked "reused_from"), so they are skipped and reported beside the new arm.

CPU only, like Experiment 022 (the GPU is hidden from this process and its workers). One unit is one
(arm, seed) run; after every unit the script writes <arm>/seed_<seed>/result.json and rewrites
progress.json and summary.json, and a rerun skips finished units.

Run:  python -u experiments/train_mnist_exp023_within_type_ban.py
Output: experiments/output/train_mnist/runs/exp023_within_type_ban/v1/
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments import train_mnist
from experiments import train_mnist_exp019_group_ban_filter as exp019
from experiments import train_mnist_exp022_place_ban_many_seeds as exp022
from growingnn.simulation.sim_action_filters import GroupBanFilter

OUTPUT = train_mnist.RUNS_DIR / "exp023_within_type_ban" / "v1"
EXPERIMENT = "023_within_type_ban"
SEEDS = exp022.SEEDS

# Each arm builds a fresh filter for every run, so no state leaks between runs.
ARMS = {**exp022.ARMS, "mc2_within_type": lambda: GroupBanFilter()}

SETTINGS = {
    **exp022.SETTINGS,
    "arms": {
        **exp022.SETTINGS["arms"],
        "mc2_within_type": "GroupBanFilter(): groups by action type and place, ranked inside each action type, "
                           "ban_fraction=0.5, ban_searches=3, max_banned_fraction=0.6, aggregate='mean'",
    },
    "reused_runs": "mc2, mc2_group_ban_50 and mc2_place_ban are the finished Experiment 022 v1 runs "
                   "(same recipe, seeds and CPU settings)",
}

_data: train_mnist.MNISTData | None = None  # one per process


def run_unit(arm: str, seed: int, run_dir: str) -> dict[str, Any]:
    """Train one (arm, seed) run in this process."""
    global _data
    torch.set_num_threads(exp022.THREADS)
    if _data is None:
        _data = train_mnist.MNISTData(train_mnist.DATA_DIR)
        _data.prepare()
    return exp019.train_one(arm, seed, Path(run_dir), _data, torch.device(exp019.DEVICE),
                            ARMS, exp022.GENERATIONS, EXPERIMENT)


def adopt_exp022_runs(output: Path, source: Path = exp022.OUTPUT, seeds=SEEDS) -> list[str]:
    """Copy the finished Experiment 022 results into *output*; return the adopted unit names."""
    adopted = []
    for arm in exp022.ARMS:
        for seed in seeds:
            src = source / arm / f"seed_{seed}" / "result.json"
            dst = output / arm / f"seed_{seed}" / "result.json"
            if src.exists() and not dst.exists():
                result = json.loads(src.read_text(encoding="utf-8"))
                exp019.write_json(dst, {**result, "reused_from": "Experiment 022 v1"})
                adopted.append(f"{arm} seed={seed}")
    return adopted


def main() -> None:
    # Hide the GPU from this process and its workers ("-1": an empty value is not enough on Windows).
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    print(f"Exp 023 output: {OUTPUT}", flush=True)
    print(f"REUSED {len(adopt_exp022_runs(OUTPUT))} runs from Experiment 022", flush=True)
    summary = exp022.run_experiment(OUTPUT, seeds=SEEDS, arms=tuple(ARMS), run_one=run_unit,
                                    settings=SETTINGS, experiment=EXPERIMENT)
    for arm, row in summary["arms"].items():
        print(f"{arm}: {json.dumps(row)}", flush=True)


if __name__ == "__main__":
    main()
