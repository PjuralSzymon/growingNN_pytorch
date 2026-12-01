"""
Experiment 025: 16 more seeds for the unfiltered search and the within-type group ban, on MNIST, on the CPU.

Question: in Experiment 023 the within-type filter ended 10.8 points below the unfiltered search over 16
seeds (5 runs under 60% test accuracy against 1). Every weak run is a run that never added a conv layer.
A replay of the filter on the 16 unfiltered runs shows it would not have banned the conv-adding action
any of them chose, so the difference may be run-to-run luck. Do 16 new seeds show the same gap?

Setup: exactly the Experiment 022 and 023 recipe and CPU settings; only the seeds are new (16 to 31).

Arms (same starter, data order and seeds; only the filter differs):
- mc2: Monte Carlo 2, every root action searched.
- mc2_within_type: GroupBanFilter() with its defaults: the worst 50% of each action type's places banned
  for 3 searches, at most 60% of a type's places banned at once.

CPU only (the GPU is hidden from this process and its workers). One unit is one (arm, seed) run; the two
arms of a seed run side by side. After every unit the script writes <arm>/seed_<seed>/result.json and
rewrites progress.json and summary.json, and a rerun skips finished units.

Run:  python -u experiments/train_mnist_exp025_within_type_more_seeds.py
Output: experiments/output/train_mnist/runs/exp025_within_type_more_seeds/v1/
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
from experiments import train_mnist_exp023_within_type_ban as exp023

OUTPUT = train_mnist.RUNS_DIR / "exp025_within_type_more_seeds" / "v1"
EXPERIMENT = "025_within_type_more_seeds"
SEEDS = tuple(range(16, 32))

# Each arm builds a fresh filter for every run, so no state leaks between runs.
ARMS = {arm: exp023.ARMS[arm] for arm in ("mc2", "mc2_within_type")}

SETTINGS = {
    **exp023.SETTINGS, "seeds": list(SEEDS),
    "arms": {arm: exp023.SETTINGS["arms"][arm] for arm in ARMS},
    "reused_runs": "none",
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


def main() -> None:
    # Hide the GPU from this process and its workers ("-1": an empty value is not enough on Windows).
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    print(f"Exp 025 output: {OUTPUT}", flush=True)
    summary = exp022.run_experiment(OUTPUT, seeds=SEEDS, arms=tuple(ARMS), run_one=run_unit,
                                    settings=SETTINGS, experiment=EXPERIMENT)
    for arm, row in summary["arms"].items():
        print(f"{arm}: {json.dumps(row)}", flush=True)


if __name__ == "__main__":
    main()
