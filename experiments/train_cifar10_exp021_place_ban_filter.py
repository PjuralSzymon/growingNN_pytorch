"""
Experiment 021: the place-level group ban on long CIFAR-10 growth runs, on the GPU.

Question: Experiment 020 banned whole action types for one search. Does the place-level group ban
(groups of one action type at one place, the worst 40% of the measured groups banned for 3 searches, at
most 60% of all groups banned at once) cut more root actions, more steadily, without making the grown
model worse?

Setup: exactly the Experiment 020 recipe and seeds, so its two arms are the baselines.

Arms (same starter, data and seeds; only the filter differs):
- mc2: Monte Carlo 2, every root action searched. Reused from Experiment 020.
- mc2_group_ban_50: the Experiment 020 filter (action types, worst 50%, one search). Reused from Experiment 020.
- mc2_place_ban: Monte Carlo 2 with GroupBanFilter(ban_fraction=0.4, rank_within=None), the filter's defaults
  when this ran: all groups ranked together. Run here.

Reused runs: before the first unit, the finished Experiment 020 v1 runs of the two baseline arms are copied
into this output folder (their result.json, marked "reused_from"), so they are skipped and reported beside
the new arm. A baseline run that Experiment 020 has not finished is run here instead.

GPU only, with the Experiment 020 memory check. One unit is one (arm, seed) run; after every unit the
script writes <arm>/seed_<seed>/result.json and rewrites progress.json and summary.json, and a rerun
skips finished units.

Run:  python -u experiments/train_cifar10_exp021_place_ban_filter.py
Output: experiments/output/train_cifar10/runs/exp021_place_ban_filter/v1/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments import train_cifar10_exp020_group_ban_filter as exp020
from experiments.train_cifar10_exp009_best_reference import get_datasets
from growingnn.simulation.sim_action_filters import GroupBanFilter

OUTPUT = _REPO_ROOT / "experiments/output/train_cifar10/runs/exp021_place_ban_filter/v1"
EXPERIMENT = "021_place_ban_filter"
SEEDS = exp020.SEEDS

# Each arm builds a fresh filter for every run, so no state leaks between runs.
ARMS = {**exp020.ARMS, "mc2_place_ban": lambda: GroupBanFilter(ban_fraction=0.4, rank_within=None)}

SETTINGS = {
    **exp020.SETTINGS,
    "arms": {
        **exp020.SETTINGS["arms"],
        "mc2_place_ban": "GroupBanFilter(): groups by action type and place, ban_fraction=0.4, "
                         "ban_searches=3, max_banned_fraction=0.6, aggregate='mean'",
    },
    "reused_runs": "mc2 and mc2_group_ban_50 are the finished Experiment 020 v1 runs (same recipe and seeds)",
}


def adopt_exp020_runs(output: Path, source: Path = exp020.OUTPUT, seeds=SEEDS) -> list[str]:
    """Copy the finished Experiment 020 baseline results into *output*; return the adopted unit names."""
    adopted = []
    for arm in exp020.ARMS:
        for seed in seeds:
            src = source / arm / f"seed_{seed}" / "result.json"
            dst = output / arm / f"seed_{seed}" / "result.json"
            if src.exists() and not dst.exists():
                result = json.loads(src.read_text(encoding="utf-8"))
                exp020.write_json(dst, {**result, "reused_from": "Experiment 020 v1"})
                adopted.append(f"{arm} seed={seed}")
    return adopted


def main() -> None:
    if not torch.cuda.is_available():
        print("STOPPED: no CUDA GPU available; this experiment runs on the GPU only", flush=True)
        sys.exit(2)
    print(f"Exp 021 output: {OUTPUT}", flush=True)
    print(f"GPU {torch.cuda.get_device_name(0)}: {exp020.free_gpu_mb():.0f} MiB free, "
          f"stops below {exp020.MIN_FREE_GPU_MB} MiB", flush=True)
    for name in adopt_exp020_runs(OUTPUT):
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
