"""Build the Experiment 017 report: growing a small language model on TinyStories.

The small language model (script ``experiments/exp020_tinystories_lfm_growth.py``) and a CIFAR-10 check
that image classifiers still grow as well as before. It reads only run files, so it can be rerun while
the language model is still training: a running start is drawn up to its last epoch.

    pipenv run python documentation/website/scripts/generate_experiment_017_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-017-tinystories-growth.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-017-tinystories-growth.json"

# Growing a small language model: start name -> (description, planned generations).
TINY_LFM = ROOT / "experiments/output/llm/runs/exp020_tinystories_lfm_growth"
TINY_LFM_STARTS = {"v1": ("width 64", 10), "v3_width8": ("width 8, every width can grow", 20)}
# CIFAR-10 growth regression: the old code (Experiment 013 Phase 18, before the generalization) against the
# regression script on the code after the generalization (after the conv widening fix).
# Old code: every CIFAR-10 run of Monte Carlo 2 from the 904-parameter starter that reached 10 generations of
# 30 epochs before the generalization. Seed 2 of Phase 18 was stopped after 5 generations and is left out.
OLD_CODE_RUNS = {
    "Experiment 013 Phase 18": "experiments/output/train_cifar10/runs/exp013_action_replay/v1/mc_comparison_mc2/seed_1",
    "Experiment 014 Part 1": "experiments/output/train_cifar10/runs/exp014_bigger_datasets/v1/cifar10/seed_1",
    "Experiment 014 Part 2": "experiments/output/train_cifar10/runs/exp014_bigger_datasets/v2/mc2/cifar10/seed_1",
}
REGRESSION_SCRIPT = "tests/regression/training/cifar10_growth_regression.py"
NEW_CODE = ROOT / "experiments/output/train_cifar10/runs/exp019_export_regression/regression_after_widening_fix"

EPOCHS_PER_GENERATION = 30
CIFAR_GENERATIONS = 10
SEEDS = (1, 2, 3, 4)

# One fixed palette for every chart; checked with the dataviz validator (all checks pass, two colors
# below 3:1 contrast, so every chart has a legend and the numbers are also in a table).
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
INK, MUTED, GRID, LINE = "#0b0b0b", "#6b6a66", "#e4e3df", "#cccccc"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "font.size": 9, "legend.frameon": False,
})


# ---------------------------------------------------------------- reading run files

def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def epochs_of(run_dir: Path) -> list[dict]:
    return (read_json(run_dir / "board/metrics/training.json") or {}).get("epochs", [])


def tiny_lfm_runs() -> dict[str, dict]:
    runs = {}
    for start, (description, generations) in TINY_LFM_STARTS.items():
        summary = read_json(TINY_LFM / start / "summary.json") or {}
        finished = summary.get("runs") or []
        runs[start] = {"description": description, "generations": generations,
                       "status": summary.get("status", "pending"), "epochs": epochs_of(TINY_LFM / start / "seed_1"),
                       "result": finished[0] if finished else None}
    return runs


def cifar10_run(run_dir: Path) -> dict:
    limit = EPOCHS_PER_GENERATION * CIFAR_GENERATIONS
    epochs = [e for e in epochs_of(run_dir) if e["globalEpoch"] < limit]
    return {"epochs": epochs, "finished": len(epochs) == limit,
            "validation": epochs[-1]["valAcc"] if epochs else None,
            "params": epochs[-1]["paramCount"] if epochs else None}


def cifar10_runs() -> dict:
    """Old code: the full runs listed in OLD_CODE_RUNS, each with its test accuracy. New code: the regression script."""
    old = {}
    for name, relative in OLD_CODE_RUNS.items():
        run = cifar10_run(ROOT / relative)
        if run["finished"]:
            old[name] = {**run, "test": (read_json(ROOT / relative / "run.json") or {}).get("final_test_accuracy")}
    return {"old": old, "new": regression_runs(NEW_CODE)}


def regression_runs(folder: Path) -> dict:
    """One run of the regression script: its finished seeds, and how far each unfinished seed got."""
    summaries = {r["seed"]: r for r in (read_json(folder / "summary.json") or {}).get("runs", [])}
    finished, stopped = {}, {}
    for seed in SEEDS:
        run = cifar10_run(folder / f"seed_{seed}")
        if run["finished"]:
            summary = summaries.get(seed, {})
            finished[seed] = {**run, "test": summary.get("final_test_accuracy"), "actions": summary.get("actions", [])}
        elif run["epochs"]:
            stopped[seed] = len(run["epochs"]) // EPOCHS_PER_GENERATION
    return {"finished": finished, "stopped": stopped}


# ---------------------------------------------------------------- charts

def save(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def mark_generations(axes, generations: int, label_every: int = 1) -> None:
    total = EPOCHS_PER_GENERATION * generations
    for axis in axes:
        axis.set_xlim(0, total)
        axis.xaxis.set_major_locator(MultipleLocator(EPOCHS_PER_GENERATION * max(label_every, 2)))
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=.5)
        for boundary in range(EPOCHS_PER_GENERATION, total, EPOCHS_PER_GENERATION):
            axis.axvline(boundary + .5, color=LINE, lw=.8, zorder=0)
    top = axes[0].secondary_xaxis("top")
    shown = range(0, generations, label_every)
    top.set_xticks([EPOCHS_PER_GENERATION * (g + .5) for g in shown], [str(g) for g in shown])
    top.tick_params(length=0, labelsize=7, colors=MUTED)
    top.set_xlabel("Generation", fontsize=8, color=MUTED)


def chart_tiny_lfm(runs: dict, name: str) -> None:
    """One column per start (each its own number of generations); loss, token accuracy and parameters."""
    shown = {start: run for start, run in runs.items() if run["epochs"]}
    fig, axes = plt.subplots(3, len(shown), figsize=(5.4 * len(shown), 8), squeeze=False,
                             gridspec_kw={"height_ratios": [1.4, 1.4, 1]})
    for column, (start, run) in enumerate(shown.items()):
        loss, accuracy, parameters = axes[0][column], axes[1][column], axes[2][column]
        color, epochs, result = SERIES[column], run["epochs"], run["result"]
        x = [e["globalEpoch"] + 1 for e in epochs]
        title = run["description"] + ("" if run["status"] == "complete" else
                                      f"\nstill training: {len(x)} of {run['generations'] * EPOCHS_PER_GENERATION} epochs")
        loss.set_title(title, fontsize=9, pad=22)
        loss.plot(x, [e["trainLoss"] for e in epochs], color=color, lw=2.2, label="training")
        loss.plot(x, [e["valLoss"] for e in epochs], color=color, lw=1, ls=":", alpha=.7, label="validation")
        accuracy.plot(x, [100 * e["trainAcc"] for e in epochs], color=color, lw=2.2, label="training")
        accuracy.plot(x, [100 * e["valAcc"] for e in epochs], color=color, lw=1, ls=":", alpha=.7, label="validation")
        if result:
            loss.scatter([x[-1]], [result["final_test_loss"]], marker="D", s=26, color=INK, zorder=4, label="test")
            accuracy.scatter([x[-1]], [100 * result["final_test_token_accuracy"]], marker="D", s=26, color=INK,
                             zorder=4, label="test")
        parameters.step(x, [e["paramCount"] / 1000 for e in epochs], where="post", color=color, lw=1.6)
        parameters.set_ylim(bottom=0)
        mark_generations([loss, accuracy, parameters], run["generations"], label_every=1 if run["generations"] <= 10 else 2)
        loss.legend(fontsize=7, loc="upper right")
        parameters.set_xlabel("Epoch")
    axes[0][0].set_ylabel("Next-token loss")
    axes[1][0].set_ylabel("Tokens predicted right (%)")
    axes[2][0].set_ylabel("Parameters (thousands)")
    fig.tight_layout()
    save(fig, name)


def regression_stages(cifar10: dict) -> list[tuple[str, str, dict]]:
    """The two versions of the code the regression compares: (name, color, {seed: run})."""
    return [("before the generalization", INK, cifar10["old"]),
            ("after the generalization", SERIES[2], cifar10["new"]["finished"])]


def chart_regression(cifar10: dict, name: str) -> None:
    """One color per version of the code, one line per seed; the parameters are on a log scale because
    the runs differ 50 times in size."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for stage, color, runs in regression_stages(cifar10):
        for number, (seed, run) in enumerate(runs.items()):
            x = [e["globalEpoch"] + 1 for e in run["epochs"]]
            label = f"{stage} ({len(runs)} runs)" if number == 0 else None
            top.plot(x, [100 * e["trainAcc"] for e in run["epochs"]], color=color, lw=2.2, label=label)
            top.plot(x, [100 * e["valAcc"] for e in run["epochs"]], color=color, lw=1, ls=":", alpha=.7)
            bottom.step(x, [e["paramCount"] for e in run["epochs"]], where="post", color=color, lw=1.6)
    mark_generations([top, bottom], CIFAR_GENERATIONS)
    top.set_ylabel("Accuracy (%)")
    top.legend(fontsize=7, loc="lower right", title="bold: training, dotted: validation", title_fontsize=7)
    bottom.set_yscale("log")
    bottom.set_ylabel("Parameters (log scale)")
    bottom.set_xlabel("Epoch")
    save(fig, name)


# ---------------------------------------------------------------- text helpers

def pct(value, digits: int = 1) -> str:
    return "—" if value is None else f"{100 * value:.{digits}f}%"


def thousands(value) -> str:
    return "—" if value is None else f"{value / 1000:,.0f}k" if value < 1e6 else f"{value / 1e6:,.0f}M"


def table_tiny_lfm(runs: dict) -> str:
    rows = ["| Start | Generations | Parameters | Validation loss | Test loss | Test tokens right | Actions |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for run in runs.values():
        epochs, result = run["epochs"], run["result"]
        if not epochs:
            continue
        first_generation = [e for e in epochs if e["generation"] == 0][-1]
        done = epochs[-1]["generation"] + (epochs[-1]["epochInGeneration"] == EPOCHS_PER_GENERATION - 1)
        rows.append(f"| {run['description']} | {done} of {run['generations']} "
                    f"| {thousands(epochs[0]['paramCount'])} → {thousands(epochs[-1]['paramCount'])} "
                    f"| {first_generation['valLoss']:.3f} → {epochs[-1]['valLoss']:.3f} "
                    f"| {f'{result['final_test_loss']:.3f}' if result else 'still training'} "
                    f"| {pct(result['final_test_token_accuracy']) if result else '—'} "
                    f"| {len(result['actions']) if result else '—'} |")
    return "\n".join(rows)


def table_regression(cifar10: dict) -> str:
    rows = ["| Code | Run | Validation | Test | Parameters |", "| --- | --- | ---: | ---: | ---: |"]
    for stage, _, runs in regression_stages(cifar10):
        for name, run in runs.items():
            label = f"regression script, seed {name}" if isinstance(name, int) else f"{name}, seed 1"
            rows.append(f"| {stage} | {label} | {pct(run['validation'])} | {pct(run.get('test'))} "
                        f"| {thousands(run['params'])} |")
    return "\n".join(rows)


# ---------------------------------------------------------------- report

def report(tiny: dict, cifar10: dict) -> str:
    v1, v3 = tiny["v1"], tiny["v3_width8"]
    v1_epochs = v1["epochs"]
    v3_done = len(v3["epochs"]) // EPOCHS_PER_GENERATION
    if v3["status"] == "complete":
        v3_epochs, v3_result = v3["epochs"], v3["result"]
        v3_generation_ends = [e["valLoss"] for e in v3_epochs if e["epochInGeneration"] == EPOCHS_PER_GENERATION - 1]
        v3_added_neurons = sum(action.startswith("AddNeurons") for action in v3_result["actions"])
        v3_text = (f"The width-8 start grew from {thousands(v3_epochs[0]['paramCount'])} to "
                   f"{thousands(v3_epochs[-1]['paramCount'])} parameters with {len(v3_result['actions'])} actions "
                   f"({v3_added_neurons} of them more neurons, the rest new linear layers), and its loss also fell in "
                   f"every generation, to a test loss of {v3_result['final_test_loss']:.2f} (perplexity "
                   f"{v3_result['final_test_perplexity']:.1f}). The gains got small at the end: its last five generations "
                   f"lowered the validation loss by {v3_generation_ends[-6] - v3_generation_ends[-1]:.3f}, the five before "
                   f"by {v3_generation_ends[-11] - v3_generation_ends[-6]:.3f}. With "
                   f"{v1_epochs[-1]['paramCount'] / v3_epochs[-1]['paramCount']:.0f} times fewer parameters it stays "
                   f"behind the width-64 start.")
        v3_conclusion = (f"\n- **The width-8 start grew {v3_epochs[-1]['paramCount'] / v3_epochs[0]['paramCount']:.1f} "
                         f"times in {v3['generations']} generations** and kept improving, but slowly at the end; it did "
                         f"not catch up with the larger start.")
    else:
        v3_text = (f"The width-8 start can grow every width and is still training: {v3_done} of {v3['generations']} "
                   f"generations so far.")
        v3_conclusion = ""
    old, new = cifar10["old"].values(), cifar10["new"]["finished"].values()

    def spread(runs, key: str, show) -> str:
        values = [show(run[key]) for run in runs]
        return ", ".join(values[:-1]) + " and " + values[-1] if len(values) > 1 else "".join(values)

    return f"""# Experiment 017: growing a small language model on TinyStories

## Context

Experiment 016 showed that growingnn can read and change pretrained language models, but that their search has thousands of candidates. This experiment grows a language model small enough to search and train within a day, and checks that image classifiers still grow as well as before the changes that made growingnn work on any network.

## Setup

The experiment has two parts. Part 1 grows a small language model on TinyStories from two starts, one seed each. Part 2 runs the CIFAR-10 growth regression, the check every branch must pass before it is merged, on the code after the generalization, and compares it with the same setup on the code before it.

| Setting | Part 1: TinyStories | Part 2: CIFAR-10 |
| --- | --- | --- |
| Data | all of TinyStories, byte-level BPE with 1,024 tokens, windows of 256 tokens, 100,000 windows per epoch; the validation stories split in half into validation and test | CIFAR-10: 45,000 training images (random crop, flip, cutout), 5,000 validation, the 10,000 test images for reporting only |
| Start | a tiny LFM2-like language model: an embedding, one block with a gated short convolution and a SwiGLU feed-forward, an RMSNorm and an output layer; width 64 or width 8 | a residual network with 904 parameters |
| Training | generations of 30 epochs (10 for width 64, 20 for width 8), SGD with momentum 0.9, cosine learning rate from 0.3 to 0.003 | 10 generations of 30 epochs, SGD with momentum 0.9, cosine learning rate from 0.1 to 0.001 over 450 epochs |
| Search | Monte Carlo 2, 20 minutes, each candidate scored by its validation loss after 2 epochs on 20,000 windows of random stories | Monte Carlo 2 with growth actions only, each candidate trained 10 epochs on a CCS simulation set (10% of the training images); old code: 60 s per candidate within 5 to 25 minutes (Experiment 014 Part 2: 75 s within 5 to 45 minutes, with the finalist step), new code: 25 minutes |
| Runs | 1 seed for each start | old code: the three runs of this setup that reached 10 generations (Experiment 013 Phase 18, Experiment 014 Parts 1 and 2, seed 1 each); new code: seeds 1 and 2 |

> [!CAPTION] Table 1. Settings of both parts.

## Part 1: does a small language model learn while it grows?

**What we check: does the loss keep falling while the search grows the model, from a medium and from a very small start?**

![Small language model growing on TinyStories](/assets/experiments/017-tinystories-growth.png)

> [!CAPTION] Figure 1. One column per start. Top: next-token loss; middle: share of tokens predicted right; both for training (bold) and validation (dotted), and test (black diamond, measured once at the end). Bottom: parameters. Gray lines are generation boundaries (30 epochs per generation); an action follows each one.

{table_tiny_lfm(tiny)}

> [!CAPTION] Table 2. Each start, one seed: values at the start and at the end.

**Answer: yes.** The width-64 start grew from {thousands(v1_epochs[0]['paramCount'])} to {thousands(v1_epochs[-1]['paramCount'])} parameters with {len(v1['result']['actions'])} growth actions (residual linear layers and more neurons in the feed-forward), and its loss fell in every generation, to a test loss of {v1['result']['final_test_loss']:.2f} (perplexity {v1['result']['final_test_perplexity']:.1f}). {v3_text}

## Part 2: do image classifiers still grow as well?

**What we check: does the regression script on the new code reach the accuracy and size of the old code?**

![CIFAR-10 before and after the generalization](/assets/experiments/017-cifar10-regression-fix.png)

> [!CAPTION] Figure 2. CIFAR-10 growth with Monte Carlo 2 before the generalization (black) and after it (green); one line per seed. Top: training accuracy (bold) and validation accuracy (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (30 epochs per generation).

{table_regression(cifar10)}

> [!CAPTION] Table 3. Each run of Figure 2 after its last epoch.

**Answer: yes.** After the generalization both seeds grew to {spread(new, 'params', thousands)} parameters and reached {spread(new, 'validation', pct)} validation ({spread(new, 'test', pct)} test), within the range of the old code's three runs ({spread(old, 'validation', pct)} validation).

## Summary

- **On a small language model, growth works:** ten generations of growth lowered the loss steadily while the model grew {v1_epochs[-1]['paramCount'] / v1_epochs[0]['paramCount']:.1f} times.{v3_conclusion}
- **Image classifiers still grow as well:** on CIFAR-10 the code after the generalization reaches {spread(new, 'validation', pct)} validation, against {spread(old, 'validation', pct)} on the code before it.

Each start has one seed and each version of the code two or three runs, so how often a run stays small is not known.
"""


def main() -> None:
    tiny, cifar10 = tiny_lfm_runs(), cifar10_runs()
    chart_tiny_lfm(tiny, "017-tinystories-growth.png")
    chart_regression(cifar10, "017-cifar10-regression-fix.png")
    REPORT.write_text(report(tiny, cifar10), encoding="utf-8")

    def without_epochs(runs: dict) -> dict:
        return {seed: {k: v for k, v in run.items() if k != "epochs"} for seed, run in runs.items()}

    snapshot = {"tiny_lfm": {s: {k: v for k, v in r.items() if k != "epochs"} for s, r in tiny.items()},
                "cifar10": {"old": without_epochs(cifar10["old"]), "new": without_epochs(cifar10["new"]["finished"])}}
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
