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
# CIFAR-10 regression check: the new code on Experiment 013 Phase 18's settings.
CIFAR_RUNS = ROOT / "experiments/output/train_cifar10/runs/exp019_export_regression"
PHASE18_FIRST = CIFAR_RUNS / "phase18_rerun/mc2"
PHASE18_CHECK = CIFAR_RUNS / "phase18_rerun/regression_check"
PHASE18_OLD_RELATIVE = Path("experiments/output/train_cifar10/runs/exp013_action_replay/v1/mc_comparison_mc2/seed_1")
PHASE18_OLD = next((root / PHASE18_OLD_RELATIVE for root in (ROOT, ROOT.parent / "growingNN_pytorch-2")
                    if (root / PHASE18_OLD_RELATIVE).is_dir()), ROOT / PHASE18_OLD_RELATIVE)
REGRESSION_SCRIPT = "tests/regression/training/cifar10_growth_regression.py"
# The regression script on the final code: after the code review, and after the conv widening fix.
REGRESSION_AFTER_REVIEW = CIFAR_RUNS / "regression_after_review"
REGRESSION_AFTER_FIX = CIFAR_RUNS / "regression_after_widening_fix"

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


def phase18_run(run_dir: Path) -> dict:
    limit = EPOCHS_PER_GENERATION * CIFAR_GENERATIONS
    epochs = [e for e in epochs_of(run_dir) if e["globalEpoch"] < limit]
    return {"epochs": epochs, "finished": len(epochs) == limit,
            "validation": epochs[-1]["valAcc"] if epochs else None,
            "params": epochs[-1]["paramCount"] if epochs else None}


def phase18_runs() -> dict:
    """Old code: Phase 18's seed 1, its only complete run. New code: the finished seeds of the
    regression-check script, else of the first rerun script."""
    new = {}
    for seed in SEEDS:
        check = PHASE18_CHECK / f"seed_{seed}"
        run = phase18_run(check if epochs_of(check) else PHASE18_FIRST / f"seed_{seed}")
        if run["finished"]:
            new[seed] = run
    tests = {r["seed"]: r["final_test_accuracy"] for r in (read_json(PHASE18_CHECK / "summary.json") or {}).get("runs", [])}
    first = read_json(PHASE18_FIRST / "seed_1/run.json") or {}
    if first.get("final_test_accuracy") is not None:
        tests.setdefault(1, first["final_test_accuracy"])
    return {"old": phase18_run(PHASE18_OLD), "new": new, "test": tests,
            "after_review": regression_runs(REGRESSION_AFTER_REVIEW), "after_fix": regression_runs(REGRESSION_AFTER_FIX)}


def regression_runs(folder: Path) -> dict:
    """One run of the regression script: its finished seeds, and how far each unfinished seed got."""
    summaries = {r["seed"]: r for r in (read_json(folder / "summary.json") or {}).get("runs", [])}
    finished, stopped = {}, {}
    for seed in SEEDS:
        run = phase18_run(folder / f"seed_{seed}")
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


def regression_stages(phase18: dict) -> list[tuple[str, str, dict]]:
    """The three versions of the code that the regression compares: (name, color, {seed: run})."""
    return [("before the generalization", INK, {1: phase18["old"]}),
            ("after the code review", SERIES[1], phase18["after_review"]["finished"]),
            ("after the conv widening fix", SERIES[2], phase18["after_fix"]["finished"])]


def chart_regression(phase18: dict, name: str) -> None:
    """One color per version of the code, one line per seed; the parameters are on a log scale because
    the runs differ 50 times in size."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for stage, color, runs in regression_stages(phase18):
        for number, (seed, run) in enumerate(runs.items()):
            x = [e["globalEpoch"] + 1 for e in run["epochs"]]
            label = f"{stage} (seed {', '.join(str(s) for s in runs)})" if number == 0 else None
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


def table_phase18(phase18: dict) -> str:
    old = phase18["old"]
    rows = ["| Run | Validation after 10 generations | Test | Parameters |", "| --- | ---: | ---: | ---: |",
            f"| old code, seed 1 | {pct(old['validation'])} | — | {thousands(old['params'])} |"]
    for seed, run in phase18["new"].items():
        rows.append(f"| new code, seed {seed} | {pct(run['validation'])} | {pct(phase18['test'].get(seed))} "
                    f"| {thousands(run['params'])} |")
    return "\n".join(rows)


def channel_widenings(run: dict) -> str:
    """How many of the run's chosen actions widened a convolution's channels (the old run has no action list)."""
    if "actions" not in run:
        return "—"
    return str(sum(a.startswith("WidenConv") and not a.endswith(("kernel", "groups")) for a in run["actions"]))


def table_regression(phase18: dict) -> str:
    rows = ["| Code | Seed | Validation after 10 generations | Test | Parameters | Channel widenings chosen |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for stage, _, runs in regression_stages(phase18):
        for seed, run in runs.items():
            rows.append(f"| {stage} | {seed} | {pct(run['validation'])} | {pct(run.get('test'))} "
                        f"| {thousands(run['params'])} | {channel_widenings(run)} |")
    return "\n".join(rows)


# ---------------------------------------------------------------- report

def report(tiny: dict, phase18: dict) -> str:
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
        v3_conclusion = (f"\n- The width-8 start grew {v3_epochs[-1]['paramCount'] / v3_epochs[0]['paramCount']:.1f} "
                         f"times in {v3['generations']} generations and kept improving, but slowly at the end, and it "
                         f"did not catch up with the larger start.")
    else:
        v3_text = (f"The width-8 start can grow every width and is still training: {v3_done} of {v3['generations']} "
                   f"generations so far.")
        v3_conclusion = ""
    old = phase18["old"]
    new = phase18["new"].values()
    best_new = max(new, key=lambda r: r["validation"])
    worst_new = min(new, key=lambda r: r["validation"])
    broken, fixed = phase18["after_review"]["finished"].values(), phase18["after_fix"]["finished"].values()
    broken_searches = sum(len(run["actions"]) for run in broken)

    def spread(runs, key: str, show) -> str:
        return " and ".join(show(run[key]) for run in runs)

    stopped = "".join(f" Seed {seed} of the run after the fix was stopped after {generations} of {CIFAR_GENERATIONS} "
                      f"generations to free the GPU and is not shown."
                      for seed, generations in phase18["after_fix"]["stopped"].items())
    return f"""# Experiment 017: growing a small language model on TinyStories

## Introduction

Experiment 016 showed that growingnn can read and change pretrained language models, but that their search has thousands of candidates. This experiment starts from a language model small enough to search and train within a day, grows it on TinyStories, and checks on CIFAR-10 that image classifiers still grow as well as before the changes that made growingnn work on any network.

## Part 1: growing a small language model on TinyStories

A language model with the parts of a modern one (LFM2: an embedding, one block with a gated short convolution and a SwiGLU feed-forward, an RMSNorm, an output layer) at a tiny size. It trains on all of TinyStories with 30 epochs per generation, and Monte Carlo 2 picks one growth action after every generation. The script uses only `import growingnn as gnn`.

![Small language model growing on TinyStories](/assets/experiments/017-tinystories-growth.png)

> [!CAPTION] Figure 1. One column per start. Top: next-token loss; middle: share of tokens predicted right; both for training (bold) and validation (dotted), and test (black diamond, measured once at the end). Bottom: parameters. Gray lines are generation boundaries (30 epochs per generation); an action follows each one.

{table_tiny_lfm(tiny)}

> [!CAPTION] Table 1. Each start, one seed: values at the start and now.

The width-64 start grew from {thousands(v1_epochs[0]['paramCount'])} to {thousands(v1_epochs[-1]['paramCount'])} parameters with {len(v1['result']['actions'])} growth actions (residual linear layers and more neurons in the feed-forward), and its loss fell in every generation, to a test loss of {v1['result']['final_test_loss']:.2f} (perplexity {v1['result']['final_test_perplexity']:.1f}). {v3_text}

## Part 2: do image classifiers still grow as well?

The new code reruns the CIFAR-10 setup that first learned well (Experiment 013 Phase 18: Monte Carlo 2, a 904-parameter starter, 10 generations of 30 epochs), and is compared with that experiment's run of the old code. Seeds 2 and 3 were trained by a script that uses only `import growingnn as gnn`.

{table_phase18(phase18)}

> [!CAPTION] Table 2. Validation accuracy after 10 generations, test accuracy and size of each run.

The best new seed reached {pct(best_new['validation'])} validation, as high as the old run ({pct(old['validation'])}). Another new seed stayed small ({thousands(worst_new['params'])} parameters) and ended at {pct(worst_new['validation'])}. The new code can reach the old result; seeds vary a lot.

growingnn changed a lot after these runs (the general convolution action, the public API and the fixes from the code review), so the check was run again on the final code. It is now a regression script, `{REGRESSION_SCRIPT}`, to run before every branch is merged.

### The check on the final code: a regression and its fix

The regression script ran on the code after the review, and again after one fix. Figure 2 puts both next to the old code.

![CIFAR-10 before the generalization, after the review and after the widening fix](/assets/experiments/017-cifar10-regression-fix.png)

> [!CAPTION] Figure 2. CIFAR-10 growth with Monte Carlo 2 on three versions of the code: before the generalization (black), after the code review (orange) and after the conv widening fix (green); one line per seed. Top: training accuracy (bold) and validation accuracy (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (30 epochs per generation).

{table_regression(phase18)}

> [!CAPTION] Table 3. Each finished run of Figure 2. "Channel widenings chosen" counts the searches that chose more channels for a convolution; the old run has no action list in this format.

**The regression.** After the review both seeds stayed tiny ({spread(broken, 'params', thousands)} parameters) and ended at {spread(broken, 'validation', pct)} validation, far below the old run ({pct(old['validation'])}). In all {broken_searches} searches of these runs no channel widening was chosen. Only widening adds many parameters (two or four times the channels); a new conv layer adds about 600.

**The cause.** A commit from the review changed how `WidenConv` sets the weights of new channels: it used the quasi-identity of the linear layers, where the old code kept the old weights. With BatchNorm after the convolution this changes the network's output in evaluation mode. In a probe the accuracy right after a widening fell from 27.1% to 12.4% (the old code: no change). Every widening candidate started its scoring from a broken network, scored 1 to 3 points below the new layers, and lost every search. The unit tests did not catch it, because in training mode the output stays the same.

**The fix.** Channel widening keeps the old weights again, gives the new channels the default initialization and sets the weights that read them to zero, so the output right after the action is unchanged in both modes. After the fix both seeds grew to {spread(fixed, 'params', thousands)} parameters and reached {spread(fixed, 'validation', pct)} validation ({spread(fixed, 'test', pct)} test), as high as the old run.{stopped}

Result data: `experiments/output/train_cifar10/runs/exp019_export_regression/regression_after_review` and `regression_after_widening_fix`. The analysis of the searches, the probes and the fix is in `documentation/notes/Reports/cifar10-regression-action-analysis.md`.

### Limitations

- One seed of the old code and two finished seeds for each later version. Before the review the seeds ended between {pct(worst_new['validation'])} and {pct(best_new['validation'])}, so two seeds do not show how often a run after the fix still stays small.
- The search budgets differ: the old run and the first new seed searched 60 seconds per candidate, the regression script searches 25 minutes of wall clock per generation.
- The probe numbers of the cause come from a short CPU run, not from the regression runs.

## Conclusions

- On a small language model, growth works: ten generations of growth lowered the loss steadily while the model grew {v1_epochs[-1]['paramCount'] / v1_epochs[0]['paramCount']:.1f} times.{v3_conclusion}
- On CIFAR-10 the final code with the widening fix reaches the old code's result on both seeds ({spread(fixed, 'validation', pct)} against {pct(old['validation'])} validation).
- The regression script found a bug the unit tests had missed: conv widening broke the network's output in evaluation mode, the searches stopped choosing it, and the runs ended at {spread(broken, 'validation', pct)}.
"""


def main() -> None:
    tiny, phase18 = tiny_lfm_runs(), phase18_runs()
    chart_tiny_lfm(tiny, "017-tinystories-growth.png")
    chart_regression(phase18, "017-cifar10-regression-fix.png")
    REPORT.write_text(report(tiny, phase18), encoding="utf-8")

    def without_epochs(runs: dict) -> dict:
        return {seed: {k: v for k, v in run.items() if k != "epochs"} for seed, run in runs.items()}

    snapshot = {"tiny_lfm": {s: {k: v for k, v in r.items() if k != "epochs"} for s, r in tiny.items()},
                "cifar10": {"old": {k: v for k, v in phase18["old"].items() if k != "epochs"},
                            "new": without_epochs(phase18["new"]), "test": phase18["test"],
                            "after_review": without_epochs(phase18["after_review"]["finished"]),
                            "after_fix": without_epochs(phase18["after_fix"]["finished"])}}
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
