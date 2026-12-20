"""Charts of the Boltzmann search on the CIFAR-10 growth regression (Experiments 030 and 031), for the discussion until
a report is written.

``training``: the training history of the Boltzmann search with 4 rollouts per action (Experiment 031) next to Monte
Carlo 2 on the same seeds. The Monte Carlo 2 runs are those of report 017; their folders are in the checkout
D:/repos/growingNN_pytorch, not in this repository. So the curves of every run are copied to SNAPSHOT first, and the
chart is drawn from there; a run whose folder is missing keeps the curves the snapshot already has.

    python documentation/website/scripts/generate_boltzmann_search_charts.py training
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from generate_experiment_022_report import ASSETS, INK, MUTED, ROOT, SERIES, mark_generations, plt, read_json, save
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

SNAPSHOT = ROOT / "documentation/website/data/experiments/boltzmann-search-training.json"
TRAINING_CHART = "boltzmann-search-training.png"
RUNS = {  # the name of a search, and the folder of each of its seeds
    "Boltzmann search, 4 rollouts per action (Experiment 031)": {
        seed: ROOT / f"experiments/output/train_cifar10/runs/exp031_boltzmann_search_more_rollouts/seed_{seed}"
        for seed in (1, 2, 3)},
    "Monte Carlo 2 (report 017)": {
        seed: Path("D:/repos/growingNN_pytorch/experiments/output/train_cifar10/runs/exp019_export_regression/"
                   f"regression_after_widening_fix/seed_{seed}") for seed in (1, 2, 3)},
}
COLOR = dict(zip(RUNS, (SERIES[0], SERIES[1])))
EPOCHS_PER_GENERATION, GENERATIONS = 30, 10
LAST_EPOCHS = 10


def curves_of_run(folder: Path) -> dict:
    """Training and validation accuracy and parameters of every epoch, from the board of the run."""
    epochs = read_json(folder / "board/metrics/training.json")["epochs"]
    return {name: [epoch[key] for epoch in epochs]
            for name, key in (("train_acc", "trainAcc"), ("val_acc", "valAcc"), ("parameters", "paramCount"))}


def updated_snapshot() -> dict:
    """The curves of every run whose folder is here, and those the snapshot already had of the others."""
    snapshot = read_json(SNAPSHOT) if SNAPSHOT.is_file() else {}
    for search, folders in RUNS.items():
        for seed, folder in folders.items():
            if (folder / "board/metrics/training.json").is_file():
                snapshot.setdefault(search, {})[str(seed)] = {"folder": str(folder), **curves_of_run(folder)}
    SNAPSHOT.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    return snapshot


def chart_training(snapshot: dict) -> None:
    """One column per seed: accuracy above, parameters below; training bold, validation dotted."""
    seeds = sorted({seed for runs in snapshot.values() for seed in runs}, key=int)
    fig, axes = plt.subplots(2, len(seeds), figsize=(4.4 * len(seeds), 6.4), sharex=True, sharey="row",
                             height_ratios=(3, 1.6), squeeze=False)
    for column, seed in enumerate(seeds):
        accuracy, size = axes[0, column], axes[1, column]
        endings = []  # (where the run ends, its accuracy of the last epochs, its color, whether it ran to the end)
        for search, runs in snapshot.items():
            if seed not in runs:
                continue
            run, color = runs[seed], COLOR[search]
            epochs = range(1, len(run["val_acc"]) + 1)
            accuracy.plot(epochs, run["train_acc"], color=color, lw=2.2, zorder=4)
            accuracy.plot(epochs, run["val_acc"], color=color, lw=1, ls=":", alpha=.7, zorder=3)
            size.plot(epochs, run["parameters"], color=color, lw=2.2, drawstyle="steps-mid")
            last = statistics.fmean(run["val_acc"][-LAST_EPOCHS:])
            finished = len(run["val_acc"]) == EPOCHS_PER_GENERATION * GENERATIONS
            endings.append((len(run["val_acc"]), last, color, finished))
            print(f"{search}, seed {seed}: {len(run['val_acc'])} epochs, validation of the last {LAST_EPOCHS} epochs "
                  f"{last:.3f}, {run['parameters'][-1]:,} parameters{'' if finished else ' (stopped early)'}; "
                  f"parameters per generation {run['parameters'][::EPOCHS_PER_GENERATION]}")
        label_endings(accuracy, endings)
        accuracy.set_title(f"Seed {seed}", fontsize=10, color=INK, pad=22)
        size.set_yscale("log")
        size.set_xlabel(f"Epoch ({EPOCHS_PER_GENERATION} per generation)")
        mark_generations([accuracy, size], EPOCHS_PER_GENERATION, GENERATIONS)
    axes[0, 0].set_ylabel("Accuracy")
    axes[0, 0].set_ylim(.25, .95)
    axes[1, 0].set_ylabel("Parameters")
    axes[1, 0].set_ylim(600, 1_000_000)
    axes[1, 0].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    handles = [Line2D([], [], color=color, lw=2.2, label=search) for search, color in COLOR.items()] + [
        Line2D([], [], color=MUTED, lw=2.2, label="training accuracy"),
        Line2D([], [], color=MUTED, lw=1, ls=":", label="validation accuracy")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .02), ncol=2, fontsize=8)
    fig.tight_layout()
    save(fig, TRAINING_CHART)
    print(f"drawn: {ASSETS / TRAINING_CHART}")


def label_endings(axis, endings: list[tuple[int, float, str, bool]]) -> None:
    """The accuracy of the last epochs at the end of each run; the higher of two close labels moves up."""
    best_first = sorted(endings, key=lambda ending: -ending[1])
    for position, (epoch, last, color, finished) in enumerate(best_first):
        close = len(best_first) > 1 and abs(best_first[0][1] - best_first[-1][1]) < .03
        shift = (6 if position == 0 else -6) if close else 0
        axis.annotate(f"{last:.1%}" if finished else f"{last:.1%}, stopped", (epoch, last), xytext=(4, shift),
                      textcoords="offset points", color=color, fontsize=8, va="center")


CHARTS = {"training": chart_training}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("charts", nargs="*", choices=list(CHARTS), default=list(CHARTS))
    arguments = parser.parse_args()
    snapshot = updated_snapshot()
    for name in arguments.charts:
        CHARTS[name](snapshot)


if __name__ == "__main__":
    main()
