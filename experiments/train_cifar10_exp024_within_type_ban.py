"""
Experiment 024: the group ban ranked inside each action type, on long CIFAR-10 growth runs, on the CPU.

Question: the place-level ban of Experiments 021 and 022 ranked all groups together, and in most searches
a whole action type was out of the search. Does the GroupBanFilter default, which ranks the places inside
each action type and never bans a type as a whole, cut the long root-action lists of CIFAR-10 growth runs
without making the grown model worse?

Setup: exactly the Experiment 020 recipe and seeds, so its two arms are the baselines.

Arms (same starter, data and seeds; only the filter differs):
- mc2: Monte Carlo 2, every root action searched. Reused from Experiment 020.
- mc2_group_ban_50: the Experiment 020 filter (action types, worst 50%, one search). Reused from Experiment 020.
- mc2_within_type: GroupBanFilter() with its defaults: the worst 50% of each action type's places banned
  for 3 searches, at most 60% of a type's places banned at once. Run here.

The place-level ban with one ranking (Experiment 021, arm mc2_place_ban) has one finished run, seed 1, in
the Experiment 021 output; it is not repeated here.

Reused runs: before the first unit, the finished Experiment 020 v1 runs of the two baseline arms are copied
into this output folder (their result.json, marked "reused_from"), so they are skipped and reported beside
the new arm.

CPU only (v2): the GPU is hidden from this process, so the run never shares the GPU with other jobs, and
torch uses TORCH_THREADS threads. v1 was the same run on the GPU, stopped on 29 November with no new result.
The reused baselines ran on the GPU. The search budget is wall time (30 s per searched action), so on the
CPU a search can measure fewer rollouts than on the GPU; each search's rollout count is in the result. One unit is one (arm, seed) run; after every unit the
script writes <arm>/seed_<seed>/result.json and rewrites progress.json and summary.json, and a rerun
skips finished units.

Run:  python -u experiments/train_cifar10_exp024_within_type_ban.py
Output: experiments/output/train_cifar10/runs/exp024_within_type_ban/v2_cpu/
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

if __name__ == "__main__":  # hide the GPU before torch starts CUDA, so every tensor stays on the CPU
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments import train_cifar10_exp020_group_ban_filter as exp020
from experiments import train_cifar10_exp021_place_ban_filter as exp021
from experiments.train_cifar10_exp009_best_reference import get_datasets
from growingnn.simulation.sim_action_filters import GroupBanFilter

OUTPUT = _REPO_ROOT / "experiments/output/train_cifar10/runs/exp024_within_type_ban/v2_cpu"
EXPERIMENT = "024_within_type_ban"
SEEDS = exp020.SEEDS
TORCH_THREADS = 8

# Each arm builds a fresh filter for every run, so no state leaks between runs.
ARMS = {**exp020.ARMS, "mc2_within_type": lambda: GroupBanFilter()}

SETTINGS = {
    **exp020.SETTINGS,
    "device": "cpu", "torch_threads": TORCH_THREADS,
    "arms": {
        **exp020.SETTINGS["arms"],
        "mc2_within_type": "GroupBanFilter(): groups by action type and place, ranked inside each action type, "
                           "ban_fraction=0.5, ban_searches=3, max_banned_fraction=0.6, aggregate='mean'",
    },
    "reused_runs": "mc2 and mc2_group_ban_50 are the finished Experiment 020 v1 runs (same recipe and seeds, on the GPU)",
}


def main() -> None:
    if torch.cuda.is_available():
        print("STOPPED: the GPU is still visible; this experiment runs on the CPU only", flush=True)
        sys.exit(2)
    exp020.require_gpu_memory = lambda *args, **kwargs: None  # the Experiment 020 GPU memory check
    torch.set_num_threads(TORCH_THREADS)
    print(f"Exp 024 output: {OUTPUT}", flush=True)
    print(f"CPU only, {torch.get_num_threads()} threads", flush=True)
    for name in exp021.adopt_exp020_runs(OUTPUT):
        print(f"REUSED {name} from Experiment 020", flush=True)
    data = get_datasets("cifar10")
    try:
        summary = exp020.run_experiment(
            OUTPUT, seeds=SEEDS, arms=tuple(ARMS), settings=SETTINGS, experiment=EXPERIMENT,
            run_one=lambda arm, seed, run_dir: exp020.train_one(arm, seed, run_dir, data, ARMS, EXPERIMENT))
    except exp020.GpuMemoryError as error:
        print(f"STOPPED (GPU memory): {error}. Finished runs are kept; rerun to continue.", flush=True)
        sys.exit(2)
    for arm, row in summary["arms"].items():
        print(f"{arm}: {json.dumps(row)}", flush=True)


if __name__ == "__main__":
    main()
