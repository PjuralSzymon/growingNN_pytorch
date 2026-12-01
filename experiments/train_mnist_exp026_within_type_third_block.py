"""
Experiment 026: a third block of 16 seeds for the unfiltered search and the within-type group ban, on MNIST, on the CPU.

Question: Experiment 023 (seeds 0 to 15) put the within-type filter 10.8 points below the unfiltered search;
Experiment 025 (seeds 16 to 31) put it 2.3 points above. Pooled over the 32 seeds the difference is -4.3
points with a wide interval (-11.2 to +2.6). Do 16 more seeds narrow it?

Setup: exactly the Experiment 025 recipe, arms and CPU settings; only the seeds are new (32 to 47).
This is the last block: no more seeds are added after it, whatever it shows.

CPU only (the GPU is hidden from this process and its workers). One unit is one (arm, seed) run; the two
arms of a seed run side by side. After every unit the script writes <arm>/seed_<seed>/result.json and
rewrites progress.json and summary.json, and a rerun skips finished units.

Run:  python -u experiments/train_mnist_exp026_within_type_third_block.py
Output: experiments/output/train_mnist/runs/exp026_within_type_third_block/v1/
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
from experiments import train_mnist_exp025_within_type_more_seeds as exp025

OUTPUT = train_mnist.RUNS_DIR / "exp026_within_type_third_block" / "v1"
EXPERIMENT = "026_within_type_third_block"
SEEDS = tuple(range(32, 48))
ARMS = exp025.ARMS
SETTINGS = {**exp025.SETTINGS, "seeds": list(SEEDS)}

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
    print(f"Exp 026 output: {OUTPUT}", flush=True)
    summary = exp022.run_experiment(OUTPUT, seeds=SEEDS, arms=tuple(ARMS), run_one=run_unit,
                                    settings=SETTINGS, experiment=EXPERIMENT)
    for arm, row in summary["arms"].items():
        print(f"{arm}: {json.dumps(row)}", flush=True)


if __name__ == "__main__":
    main()
