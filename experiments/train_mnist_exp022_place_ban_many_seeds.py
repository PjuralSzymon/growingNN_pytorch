"""
Experiment 022: a many-seed MNIST check of the place-level group ban, on the CPU.

Question: over many seeds, does Monte Carlo 2 with the place-level group ban (groups of one action type
at one place, the worst 40% of the measured groups banned for 3 searches, at most 60% of all groups
banned at once) grow a model as accurate as the unfiltered search, while measuring fewer root actions?
The two long CIFAR-10 runs per arm of Experiment 021 are too few to compare accuracy.

Setup: the Experiment 019 recipe (small starter, every action type, 30 s searches), with 10 generations
instead of 5, so a 3-search ban runs out and its groups return within a run, and with 16 seeds.

Arms (same starter, data order and seeds; only the filter differs):
- mc2: Monte Carlo 2, every root action searched.
- mc2_group_ban_50: the first filter (action types, worst 50%, banned for one search).
- mc2_place_ban: GroupBanFilter(ban_fraction=0.4, rank_within=None), the filter's defaults when this ran:
  all groups ranked together.

CPU only: the GPU is hidden from this process and its workers (CUDA_VISIBLE_DEVICES=-1), so it holds no
GPU memory and can run beside a GPU experiment. WORKERS runs train at the same time in separate
processes, each with THREADS CPU threads.

One unit is one (arm, seed) run. After every unit the script writes <arm>/seed_<seed>/result.json and
rewrites progress.json and summary.json, and a rerun skips units whose result.json exists.

Run:  python -u experiments/train_mnist_exp022_place_ban_many_seeds.py
Output: experiments/output/train_mnist/runs/exp022_place_ban_many_seeds/v1/
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments import train_mnist
from experiments import train_mnist_exp019_group_ban_filter as exp019
from growingnn.simulation.sim_action_filters import GroupBanFilter

OUTPUT = train_mnist.RUNS_DIR / "exp022_place_ban_many_seeds" / "v1"
EXPERIMENT = "022_place_ban_many_seeds"

SEEDS = tuple(range(16))
GENERATIONS = 10
WORKERS = 2
THREADS = 3

# Each arm builds a fresh filter for every run, so no state leaks between runs.
ARMS = {**exp019.ARMS, "mc2_place_ban": lambda: GroupBanFilter(ban_fraction=0.4, rank_within=None)}

SETTINGS = {
    **exp019.SETTINGS, "seeds": list(SEEDS), "generations": GENERATIONS, "workers": WORKERS,
    "threads_per_run": THREADS,
    "arms": {
        "mc2": "no filter",
        "mc2_group_ban_50": "GroupBanFilter by action type, ban_fraction=0.5, ban_searches=1, no cap",
        "mc2_place_ban": "GroupBanFilter(): groups by action type and place, ban_fraction=0.4, "
                         "ban_searches=3, max_banned_fraction=0.6, aggregate='mean'",
    },
}

_data: train_mnist.MNISTData | None = None  # one per process


def run_unit(arm: str, seed: int, run_dir: str) -> dict[str, Any]:
    """Train one (arm, seed) run in this process."""
    global _data
    torch.set_num_threads(THREADS)
    if _data is None:
        _data = train_mnist.MNISTData(train_mnist.DATA_DIR)
        _data.prepare()
    return exp019.train_one(arm, seed, Path(run_dir), _data, torch.device(exp019.DEVICE),
                            ARMS, GENERATIONS, EXPERIMENT)


def run_experiment(output: Path, seeds=SEEDS, arms=tuple(ARMS), run_one=run_unit, workers: int = WORKERS,
                   settings=SETTINGS, experiment: str = EXPERIMENT) -> dict[str, Any]:
    """Run every missing (arm, seed), *workers* at a time; publish progress and summary after each one."""
    units = [(arm, seed) for seed in seeds for arm in arms]  # arms alternate, so partial results compare
    manifest = output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != settings:
        raise ValueError(f"Settings differ from {manifest}; use a new output directory")
    exp019.write_json(manifest, settings)
    started, t0 = exp019._now(), time.time()

    def result_path(arm: str, seed: int) -> Path:
        return output / arm / f"seed_{seed}" / "result.json"

    def publish(status: str, current: str | None) -> dict[str, Any]:
        results = [json.loads(p.read_text(encoding="utf-8"))
                   for arm, seed in units if (p := result_path(arm, seed)).exists()]
        exp019.write_json(output / "progress.json", {
            "status": status, "done": len(results), "total": len(units), "current": current,
            "started_at": started, "updated_at": exp019._now(), "elapsed_sec": round(time.time() - t0, 1)})
        summary = exp019.build_summary(results, status, len(units), arms, settings, experiment)
        exp019.write_json(output / "summary.json", summary)
        return summary

    def finish(arm: str, seed: int, result: dict[str, Any]) -> None:
        exp019.write_json(result_path(arm, seed), result)
        print(f"DONE {arm} seed={seed}: best_val={result['best_val_acc']:.4f} test={result['final_test_acc']} "
              f"search={result['search_seconds']}s searched {result['actions_searched']}/"
              f"{result['actions_generated']} actions", flush=True)

    todo = [(arm, seed) for arm, seed in units if not result_path(arm, seed).exists()]
    current = f"{workers} runs at a time" if workers > 1 else None
    publish("running", current)
    try:
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(run_one, arm, seed, str(result_path(arm, seed).parent)): (arm, seed)
                           for arm, seed in todo}
                print(f"START {len(futures)} runs, {workers} at a time", flush=True)
                try:
                    for future in as_completed(futures):
                        finish(*futures[future], future.result())
                        publish("running", current)
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
        else:
            for arm, seed in todo:
                print(f"START {arm} seed={seed}", flush=True)
                publish("running", f"{arm} seed={seed}")
                finish(arm, seed, run_one(arm, seed, str(result_path(arm, seed).parent)))
                publish("running", None)
    except Exception:
        publish("failed", current)
        raise
    return publish("complete", None)


def main() -> None:
    # Hide the GPU from this process and its workers. An empty value is not enough on Windows:
    # torch.cuda.is_available() stays true and the loaders' pinned memory opens a GPU context.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    print(f"Exp 022 output: {OUTPUT}", flush=True)
    summary = run_experiment(OUTPUT)
    for arm, row in summary["arms"].items():
        print(f"{arm}: {json.dumps(row)}", flush=True)


if __name__ == "__main__":
    main()
