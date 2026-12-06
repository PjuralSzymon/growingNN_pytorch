"""Experiment 019: regression check of the torch.export capture on MNIST and CIFAR-10.

Branch ``work/generalization`` replaced ``fx.symbolic_trace`` with ``torch.export`` and rewrote how
actions find layers and widths. This experiment reruns the newest MNIST and CIFAR-10 setups with
several seeds, once with the new code (this branch) and once with the old code (``main`` before the
merge, in its own worktree), with the same code paths, generations, epochs and searches:

* CIFAR-10: Experiment 014 version 2 (``train_cifar10_exp014_bigger_datasets.py``), both arms:
  Monte Carlo 2 growth and the random-growth control. 10 generations x 30 epochs, 8 searches, CCS 10%
  simulation set.
* MNIST: Experiment 012_2 (``train_cifar10_exp012_2_residual_block_multidataset.py``), both arms:
  residual-block actions on and off. Up to 30 generations x 10 epochs, stops at 90% validation
  accuracy. That run used the stratified random simulation set, which was the default then (Moderate
  became the default on 2026-12-04), so it is set explicitly here.

The experiment scripts it calls are identical on both branches; only ``growingnn`` differs. The old
code runs the copy of this script placed in the ``main`` worktree, which imports that worktree's
``growingnn``, and writes to this checkout's output folder with ``--code old --output <folder>``.

Results are not expected to be identical. The candidate lists match main's on these networks, but
random draws happen in a different order, and AddNeurons keeps the network's output instead of
rescaling the weights with quasi-identity. A regression is a clearly worse result, not a different
one: the new code's mean over the seeds below the old code's by more than the spread between seeds.

Every finished run is written as it ends; ``comparison.json`` is rewritten after every run.

Run one training at a time on the GPU. The Monte Carlo 2 search has a wall-clock budget (75 s per
candidate, at most 2,700 s), so a second training on the same GPU makes every search measure fewer
candidates and the run is no longer the Experiment 014 setup. Random growth does no search and is
not affected.

    pipenv run python -u experiments/train_exp019_export_regression.py --seeds 2 3 4
    <venv python> -u <main worktree>/experiments/train_exp019_export_regression.py --code old \\
        --output <this checkout>/experiments/output/train_cifar10/runs/exp019_export_regression/v1 --seeds 2 3 4 1
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import statistics
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import train_cifar10_exp012_2_residual_block_multidataset as exp012_2  # noqa: E402
from experiments import train_cifar10_exp013_action_replay as exp013  # noqa: E402
from experiments import train_cifar10_exp014_bigger_datasets as exp014  # noqa: E402
from experiments.train_cifar10_exp009_best_reference import get_datasets  # noqa: E402
from growingnn.simulation.simulation_set import sample_loaders  # noqa: E402

DEFAULT_OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp019_export_regression/v1"
CODES = ("new", "old")
DEFAULT_SEEDS = (1, 2, 3, 4)

# Seed-1 results of the same setups made earlier with the old code, read from their run files. They
# are shown for context; the comparison uses only runs of this experiment.
EARLIER_RUNS = {
    "cifar10/mc2": {
        "source": "Experiment 014 v2, mc2/cifar10/seed_1/run.json (checkout growingNN_pytorch-2)",
        "final_validation_accuracy": 0.7956, "best_validation_accuracy": 0.7986, "final_test_accuracy": 0.7979,
    },
    "cifar10/random": {
        "source": "Experiment 014 v2, random/cifar10/seed_1/run.json (checkout growingNN_pytorch-2)",
        "final_validation_accuracy": 0.7220, "best_validation_accuracy": 0.7264, "final_test_accuracy": 0.7192,
    },
    "mnist/block_actions_on": {
        "source": "Experiment 012_2, exp012_residual_block_multidataset/mnist/block_actions_on/seed_1/metadata.json",
        "final_validation_accuracy": 0.9063, "generations_completed": 1, "epochs_completed": 10,
    },
    "mnist/block_actions_off": {
        "source": "Experiment 012_2, exp012_residual_block_multidataset/mnist/block_actions_off/seed_1/metadata.json",
        "final_validation_accuracy": 0.9230, "generations_completed": 2, "epochs_completed": 16,
    },
}
# Short runs first: MNIST takes minutes, random growth about an hour, Monte Carlo 2 about 5.5 hours.
UNITS = ("mnist/block_actions_on", "mnist/block_actions_off", "cifar10/random", "cifar10/mc2")
METRICS = ("final_validation_accuracy", "final_test_accuracy")


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")  # the two codes run in parallel
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def log(message: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


def runs_dir(output: Path, code: str) -> Path:
    return output / "runs" / code


def run_mnist(output: Path, code: str, arm: str, seed: int) -> None:
    """Experiment 012_2's training for one MNIST arm, written to this experiment's folder."""
    exp012_2.RUNS_DIR = runs_dir(output, code)
    exp012_2.sample_loaders = functools.partial(sample_loaders, method="stratified_random")
    exp012_2._train_one(get_datasets("mnist"), "mnist", arm, seed, exp012_2.DEFAULT_GENERATIONS,
                        exp012_2.DEFAULT_EPOCHS)


def run_cifar10(output: Path, code: str, arm: str, seed: int) -> None:
    """Experiment 014 version 2's training for one CIFAR-10 arm, written to this experiment's folder."""
    exp013.run_full_growth(runs_dir(output, code), [seed], spec=exp014.spec("cifar10", arm))


def result(output: Path, code: str, unit: str, seed: int) -> dict | None:
    """The finished run's numbers, or None if it has not finished."""
    dataset, arm = unit.split("/")
    if dataset == "mnist":
        path = runs_dir(output, code) / "mnist" / arm / f"seed_{seed}" / "metadata.json"
        keys = ("final_validation_accuracy", "generations_completed", "epochs_completed")
    else:
        path = runs_dir(output, code) / arm / "cifar10" / f"seed_{seed}" / "run.json"
        keys = ("final_validation_accuracy", "best_validation_accuracy", "final_test_accuracy")
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {key: data[key] for key in keys if key in data}


def finished_seeds(output: Path, code: str, unit: str) -> list[int]:
    folder = runs_dir(output, code) / ("mnist/" + unit.split("/")[1] if unit.startswith("mnist")
                                       else unit.split("/")[1] + "/cifar10")
    seeds = sorted(int(path.name.split("_")[1]) for path in folder.glob("seed_*") if path.is_dir())
    return [seed for seed in seeds if result(output, code, unit, seed) is not None]


def mean_and_spread(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"mean": round(statistics.mean(values), 4),
            "stdev": round(statistics.stdev(values), 4) if len(values) > 1 else None,
            "min": min(values), "max": max(values), "count": len(values)}


def compare(output: Path) -> dict:
    """Per-seed results of both codes, their means and the difference of the means."""
    units = {}
    for unit in UNITS:
        row = {"earlier_old_seed_1": EARLIER_RUNS[unit], "seeds": {}, "summary": {}}
        for code in CODES:
            for seed in finished_seeds(output, code, unit):
                row["seeds"].setdefault(str(seed), {})[code] = result(output, code, unit, seed)
        for code in CODES:
            row["summary"][code] = {
                metric: mean_and_spread([runs[code][metric] for runs in row["seeds"].values()
                                         if code in runs and metric in runs[code]])
                for metric in METRICS}
        # The difference is taken over the seeds both codes have finished, so it compares like with like.
        both = {seed: runs for seed, runs in row["seeds"].items() if all(code in runs for code in CODES)}
        row["compared_seeds"] = sorted(int(seed) for seed in both)
        row["mean_difference_pp"] = {
            metric: round(100 * statistics.mean(runs["new"][metric] - runs["old"][metric] for runs in both.values()), 2)
            for metric in METRICS if both and all(metric in runs[code] for runs in both.values() for code in CODES)}
        units[unit] = row
    summary = {"updated_at": datetime.now().isoformat(timespec="seconds"), "units": units}
    write_json(output / "comparison.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--units", nargs="+", choices=UNITS, default=list(UNITS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--code", choices=CODES, default="new",
                        help="label of the growingnn code this copy of the script imports")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    import growingnn
    log(f"code={args.code} growingnn={Path(growingnn.__file__).parent} output={args.output}")
    try:
        for unit in args.units:
            for seed in args.seeds:
                name = f"{args.code} {unit} seed {seed}"
                if result(args.output, args.code, unit, seed) is not None:
                    log(f"SKIP {name}: already finished")
                    continue
                log(f"START {name}")
                start = time.time()
                dataset, arm = unit.split("/")
                try:
                    run = run_mnist if dataset == "mnist" else run_cifar10
                    run(args.output, args.code, arm, seed)
                except Exception:
                    traceback.print_exc()
                    log(f"FAILED {name}")
                else:
                    compare(args.output)
                    new = result(args.output, args.code, unit, seed)
                    log(f"DONE {name} in {(time.time() - start) / 3600:.2f} h: "
                        f"validation {new['final_validation_accuracy']:.4f}")
    finally:
        for unit, row in compare(args.output)["units"].items():
            parts = []
            for code in CODES:
                stats = row["summary"][code]["final_validation_accuracy"]
                parts.append(f"{code} {stats['mean']:.4f} (n={stats['count']})" if stats else f"{code} -")
            log(f"{unit}: validation mean " + ", ".join(parts))


if __name__ == "__main__":
    main()
