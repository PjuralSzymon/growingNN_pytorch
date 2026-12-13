"""Build the Experiment 019 report: scoring the search's candidates by the rank of their loss.

The loss-rank score (commit 3558cfe, branch ``work/adding-score-by-rank``) was tried on the CIFAR-10
growth regression and on stage 3 of Experiment 021 (TinyStories), next to the previous scores, and
was dropped. The report reads only run files; a running seed is drawn up to its last epoch.

    pipenv run python documentation/website/scripts/generate_experiment_019_report.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-019-score-by-loss-rank.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-019-score-by-loss-rank.json"
CHART = "019-cifar10-loss-rank.png"

REGRESSION_SCRIPT = "tests/regression/training/cifar10_growth_regression.py"
ACCURACY_RUN = ROOT / "experiments/output/train_cifar10/runs/exp019_export_regression/regression_after_widening_fix"
LOSS_RANK_RUN = ROOT / "experiments/output/train_cifar10/runs/exp022_score_by_loss_rank/regression_loss_rank"
# Experiment 021 stage 3: the same start grown with the previous score (1 / (loss + 1)) and with loss rank.
EXP021 = ROOT / "experiments/output/llm/runs/exp021_tinystories_growth_settings"
TINYSTORIES_STARTS = {
    "convolution start": {"previous score": EXP021 / "width4_adamw_lr0.01_100ep_cosine_weight0_seed1",
                          "loss rank": EXP021 / "loss_rank_runs/width4_adamw_lr0.01_100ep_cosine_by_rank_weight0_seed1"},
    "attention start": {"previous score": EXP021 / "width4_attention_positions_adamw_lr0.01_100ep_cosine_weight0_seed1",
                        "loss rank": EXP021 / "loss_rank_runs/width4_attention_positions_adamw_lr0.01_100ep_cosine_by_rank_weight0_seed1"},
}
TINYSTORIES_CHART = "019-tinystories-loss-rank.png"
TINYSTORIES_EPOCHS_PER_GENERATION = 10

EPOCHS_PER_GENERATION = 30
GENERATIONS = 10
SEEDS = (1, 2, 3)

# Same palette as the other reports (checked with the dataviz validator); the numbers are also in a table.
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


def seed_run(folder: Path, seed: int, summaries: dict) -> dict | None:
    """One seed of the regression script: its epochs so far and, when it finished, its run.json numbers."""
    epochs = (read_json(folder / f"seed_{seed}/board/metrics/training.json") or {}).get("epochs", [])
    epochs = [e for e in epochs if e["globalEpoch"] < EPOCHS_PER_GENERATION * GENERATIONS]
    if not epochs:
        return None
    summary = summaries.get(seed, {})
    return {"epochs": epochs, "finished": seed in summaries,
            "validation": summary.get("final_validation_accuracy", epochs[-1]["valAcc"]),
            "test": summary.get("final_test_accuracy"),
            "params": summary.get("parameters", epochs[-1]["paramCount"]),
            "actions": summary.get("actions")}


def regression_run(folder: Path, only_finished: bool) -> dict:
    summary = read_json(folder / "summary.json") or {}
    summaries = {r["seed"]: r for r in summary.get("runs", [])}
    runs = {seed: run for seed in SEEDS if (run := seed_run(folder, seed, summaries))
            and (run["finished"] or not only_finished)}
    return {"runs": runs, "progress": read_json(folder / "progress.json")}


def tinystories_runs() -> dict:
    """{start: {score: epochs}} of Experiment 021 stage 3; a run that stopped early has fewer than 100 epochs."""
    return {start: {score: (read_json(folder / "board/metrics/training.json") or {}).get("epochs", [])
                    for score, folder in scores.items()}
            for start, scores in TINYSTORIES_STARTS.items()}


def simulations(folder: Path, seed: int = 1) -> list[dict]:
    """The searches of one seed, one per generation, as the board saved them."""
    files = sorted((folder / f"seed_{seed}/board/simulations").glob("simulation_gen_*.json"),
                   key=lambda path: int(path.stem.rsplit("_", 1)[1]))
    return [search for path in files if (search := read_json(path))]


def short_action(action: str) -> str:
    """'( Widen Conv Action: ['conv1', 'channels', 32, 3589583794] )' -> 'Widen Conv conv1 channels 32'."""
    name, _, arguments = action.strip(" ()").partition(": [")
    arguments = re.split(r"Conv2d\(|Linear\(", arguments)[0]
    parts = []
    for text, kernel, number in re.findall(r"'([^']*)'|\((\d+), \d+\)|\b(\d+)\b", arguments):
        if text:
            parts.append(text)
        elif kernel:
            parts.append(f"{kernel}x{kernel}")
        elif int(number) < 1000:  # larger numbers are random seeds of the action
            parts.append(number)
    return " ".join([name.replace(" Action", "").replace("Layer", "").replace("  ", " ").strip(), *parts])


# ---------------------------------------------------------------- charts

def save(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def mark_generations(axes) -> None:
    total = EPOCHS_PER_GENERATION * GENERATIONS
    for axis in axes:
        axis.set_xlim(0, total)
        axis.xaxis.set_major_locator(MultipleLocator(EPOCHS_PER_GENERATION * 2))
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=.5)
        for boundary in range(EPOCHS_PER_GENERATION, total, EPOCHS_PER_GENERATION):
            axis.axvline(boundary + .5, color=LINE, lw=.8, zorder=0)
    top = axes[0].secondary_xaxis("top")
    top.set_xticks([EPOCHS_PER_GENERATION * (g + .5) for g in range(GENERATIONS)], [str(g) for g in range(GENERATIONS)])
    top.tick_params(length=0, labelsize=7, colors=MUTED)
    top.set_xlabel("Generation", fontsize=8, color=MUTED)


def scorings(accuracy: dict, loss_rank: dict) -> list[tuple[str, str, dict]]:
    return [("scored by accuracy", SERIES[0], accuracy["runs"]), ("scored by loss rank", SERIES[1], loss_rank["runs"])]


def chart(accuracy: dict, loss_rank: dict) -> None:
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for scoring, color, runs in scorings(accuracy, loss_rank):
        for number, (seed, run) in enumerate(runs.items()):
            x = [e["globalEpoch"] + 1 for e in run["epochs"]]
            label = f"{scoring} (seed {', '.join(str(s) for s in runs)})" if number == 0 else None
            top.plot(x, [100 * e["trainAcc"] for e in run["epochs"]], color=color, lw=2.2, label=label)
            top.plot(x, [100 * e["valAcc"] for e in run["epochs"]], color=color, lw=1, ls=":", alpha=.7)
            bottom.step(x, [e["paramCount"] for e in run["epochs"]], where="post", color=color, lw=1.6)
    mark_generations([top, bottom])
    top.set_ylabel("Accuracy (%)")
    top.legend(fontsize=7, loc="lower right", title="bold: training, dotted: validation", title_fontsize=7)
    bottom.set_yscale("log")
    bottom.set_ylabel("Parameters (log scale)")
    bottom.set_xlabel("Epoch")
    save(fig, CHART)


def chart_tinystories(runs: dict) -> None:
    """One column per start: validation loss above, parameters below; previous score blue, loss rank orange."""
    epg = TINYSTORIES_EPOCHS_PER_GENERATION
    fig, axes = plt.subplots(2, len(runs), figsize=(11, 6), squeeze=False, gridspec_kw={"height_ratios": [2, 1]})
    for column, (start, scores) in enumerate(runs.items()):
        top, bottom = axes[0][column], axes[1][column]
        for (score, epochs), color in zip(scores.items(), (SERIES[0], SERIES[1])):
            if not epochs:
                continue
            x = [e["globalEpoch"] + 1 for e in epochs]
            top.plot(x, [e["trainLoss"] for e in epochs], color=color, lw=2.2, label=f"{score} ({len(x)} of 100 epochs)")
            top.plot(x, [e["valLoss"] for e in epochs], color=color, lw=1, ls=":", alpha=.7)
            bottom.step(x, [e["paramCount"] / 1000 for e in epochs], where="post", color=color, lw=1.6)
        for axis in (top, bottom):
            axis.set_xlim(0, epg * GENERATIONS)
            axis.xaxis.set_major_locator(MultipleLocator(epg))
            axis.grid(False, axis="x")
            axis.grid(True, axis="y", alpha=.5)
            for boundary in range(epg, epg * GENERATIONS, epg):
                axis.axvline(boundary + .5, color=LINE, lw=.8, zorder=0)
        generations = top.secondary_xaxis("top")
        generations.set_xticks([epg * (g + .5) for g in range(GENERATIONS)], [str(g) for g in range(GENERATIONS)])
        generations.tick_params(length=0, labelsize=7, colors=MUTED)
        generations.set_xlabel("Generation", fontsize=8, color=MUTED)
        top.set_title(start, fontsize=9, pad=22)
        top.legend(fontsize=7, loc="upper right", title="bold: training, dotted: validation", title_fontsize=7)
        bottom.set_ylim(bottom=0)
        bottom.set_xlabel("Epoch")
    axes[0][0].set_ylabel("Next-token loss")
    axes[1][0].set_ylabel("Parameters (thousands)")
    fig.tight_layout()
    save(fig, TINYSTORIES_CHART)


def chart_root_actions(search: dict, name: str) -> None:
    """Every action the search tried from the root: its mean validation loss on the simulation set
    (the value it is ranked by), how often it was measured and its rank."""
    candidates = sorted((c for c in search["candidates"] if c["valLossAfter"] is not None),
                        key=lambda c: c["valLossAfter"], reverse=True)
    before = search["paramCountBefore"]
    fig, axis = plt.subplots(figsize=(10, .3 * len(candidates) + 1.2))
    most_visits = max(c["visits"] for c in candidates)
    for row, candidate in enumerate(candidates):
        if candidate["chosen"]:
            color, kind = SERIES[1], "chosen"
        elif candidate.get("finalistScores"):
            color, kind = SERIES[0], "finalist"
        else:
            color, kind = MUTED, "other"
        axis.scatter(candidate["valLossAfter"], row, s=30 + 170 * candidate["visits"] / most_visits, color=color,
                     edgecolor="white", linewidth=1, zorder=3, label=kind)
        finals = candidate.get("finalistScores")
        finals = f", final ranks {' / '.join(f'{f:.2f}' for f in finals)}" if finals else ""
        axis.annotate(f"rank {candidate['score']:.2f}, {candidate['visits']} visits{finals}",
                      (candidate["valLossAfter"], row), xytext=(10, 0), textcoords="offset points",
                      va="center", fontsize=7, color=INK)
    labels = [f"{short_action(c['action'])}  (+{(c['paramCount'] - before) / 1000:.1f}k)" for c in candidates]
    axis.set_yticks(range(len(candidates)), labels, fontsize=7)
    axis.set_ylim(-.7, len(candidates) - .3)
    low, high = candidates[-1]["valLossAfter"], candidates[0]["valLossAfter"]
    axis.set_xlim(low - .03 * (high - low), high + .45 * (high - low))  # room for the labels on the right
    axis.grid(True, axis="x", alpha=.5)
    axis.set_xlabel("Mean validation loss on the simulation set (lower is better)")
    handles, kinds = axis.get_legend_handles_labels()
    unique = dict(zip(kinds, handles))
    axis.legend([unique[k] for k in ("chosen", "finalist", "other") if k in unique],
                [k for k in ("chosen", "finalist", "other") if k in unique], fontsize=7, loc="lower right",
                title="dot area: visits", title_fontsize=7)
    save(fig, name)


# ---------------------------------------------------------------- report

def pct(value) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def thousands(value) -> str:
    return "—" if value is None else f"{value / 1000:.0f}k"


def channel_widenings(run: dict) -> str:
    if run["actions"] is None:
        return "—"
    return str(sum(a.startswith("WidenConv") and not a.endswith(("kernel", "groups")) for a in run["actions"]))


def table(accuracy: dict, loss_rank: dict) -> str:
    rows = ["| Score | Seed | Generations | Validation | Test | Parameters | Channel widenings chosen |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for scoring, _, runs in scorings(accuracy, loss_rank):
        for seed, run in runs.items():
            generations = -(-len(run["epochs"]) // EPOCHS_PER_GENERATION)
            rows.append(f"| {scoring} | {seed} | {generations} of {GENERATIONS}{'' if run['finished'] else ' (running)'} "
                        f"| {pct(run['validation'])} | {pct(run['test'])} | {thousands(run['params'])} "
                        f"| {channel_widenings(run)} |")
    if not loss_rank["runs"]:
        rows.append("| scored by loss rank | 1 | pending | — | — | — | — |")
    return "\n".join(rows)


def status_line(loss_rank: dict) -> str:
    progress = loss_rank["progress"]
    if progress is None:
        return "Pending: the run scored by loss rank has not started yet.\n\n"
    if progress["status"] == "complete":
        return ""
    running = loss_rank["runs"].get(progress.get("running"))
    where = f", seed {progress['running']} at epoch {len(running['epochs'])} of {EPOCHS_PER_GENERATION * GENERATIONS}" if running else ""
    return (f"Partial: {progress['done']} of {progress['total']} seeds finished{where} "
            f"(status: {progress['status']}), updated {progress['updated_at']}.\n\n")


def results_text(accuracy: dict, loss_rank: dict) -> str:
    finished = [run for run in loss_rank["runs"].values() if run["finished"]]
    if not finished:
        return ("The comparison waits for the first finished seed. A running seed is drawn up to its last epoch; "
                "its validation accuracy in Table 1 is the one of its last epoch so far.")
    reference = [run["validation"] for run in accuracy["runs"].values()]
    new = ", ".join(pct(run["validation"]) for run in finished)
    return (f"Scored by loss rank, the run reached {new} validation after 10 generations; scored by accuracy the "
            f"same script reached {' and '.join(pct(v) for v in reference)}. Up to generation 3 both grew alike "
            "(at epoch 60 loss rank was even ahead). From generation 4 on, loss rank chose only small actions "
            "and the network stayed four times smaller; the large channel widenings ranked in the middle or at "
            "the bottom of their searches. The two accuracy seeds differ by 0.3 points, the loss-rank seed is "
            "9 points below them.")


def generation_table(accuracy: dict, loss_rank: dict) -> str:
    """Validation accuracy and parameters at the end of every generation, for every regression run."""
    columns = [(f"{scoring}, seed {seed}", run) for scoring, _, runs in scorings(accuracy, loss_rank)
               for seed, run in runs.items()]
    rows = ["| Generation | " + " | ".join(name for name, _ in columns) + " |",
            "| ---: | " + " | ".join("---:" for _ in columns) + " |"]
    for generation in range(GENERATIONS):
        cells = []
        for _, run in columns:
            end = [e for e in run["epochs"] if e["globalEpoch"] == EPOCHS_PER_GENERATION * (generation + 1) - 1]
            cells.append(f"{pct(end[0]['valAcc'])}, {thousands(end[0]['paramCount'])}" if end else "—")
        rows.append(f"| {generation} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def summary_table(accuracy: dict, loss_rank: dict, tinystories: dict) -> str:
    def spread(values, show) -> str:
        return " and ".join(show(v) for v in values) if values else "—"
    old = list(accuracy["runs"].values())
    new = [run for run in loss_rank["runs"].values() if run["finished"]]
    conv = tinystories["convolution start"]
    def last(epochs, key, show):
        return show(epochs[-1][key]) if epochs else "—"
    return "\n".join([
        "| Test | Previous score | Loss rank |",
        "| --- | --- | --- |",
        f"| CIFAR-10 growth regression, validation accuracy | {spread([r['validation'] for r in old], pct)} (seeds 1, 2) | {spread([r['validation'] for r in new], pct)} (seed 1) |",
        f"| CIFAR-10 growth regression, parameters | {spread([r['params'] for r in old], thousands)} | {spread([r['params'] for r in new], thousands)} |",
        f"| TinyStories (Experiment 021 stage 3, convolution start), validation loss | {last(conv['previous score'], 'valLoss', lambda v: f'{v:.3f}')} | {last(conv['loss rank'], 'valLoss', lambda v: f'{v:.3f}')} |",
        f"| TinyStories, parameters | {last(conv['previous score'], 'paramCount', thousands)} | {last(conv['loss rank'], 'paramCount', thousands)} |",
    ])


def tinystories_table(runs: dict) -> str:
    rows = ["| Start | Score | Epochs | Validation loss | Parameters |", "| --- | --- | ---: | ---: | ---: |"]
    for start, scores in runs.items():
        for score, epochs in scores.items():
            if epochs:
                rows.append(f"| {start} | {score} | {len(epochs)} of 100 | {epochs[-1]['valLoss']:.3f} "
                            f"| {thousands(epochs[-1]['paramCount'])} |")
    return "\n".join(rows)


def root_actions_section(searches: list[dict]) -> str:
    if not searches:
        return "The searches appear here as each generation ends.\n"
    parts = []
    for search in searches:
        generation = search["generation"]
        candidates = [c for c in search["candidates"] if c["valLossAfter"] is not None]
        losses = sorted(c["valLossAfter"] for c in candidates)
        parts.append(
            f"#### Generation {generation}\n\n"
            f"![Root actions of the search after generation {generation}](/assets/experiments/019-root-actions-gen{generation}.png)\n\n"
            f"> [!CAPTION] Figure {3 + generation}. Search after generation {generation} ({search['paramCountBefore']:,} parameters before it): "
            f"{len(candidates)} actions from the root, {search['rollouts']} measurements in {search['durationSec'] / 60:.0f} minutes. "
            f"Each dot is one action at its mean validation loss on the simulation set; the dot area is the number of times it was measured. "
            f"Next to it: its loss rank among the other actions (1 lowest loss, 0 highest), and for the four finalists their ranks when "
            f"measured again on the whole validation set, once per seed. In brackets on the left: the parameters the action adds.\n\n"
            f"Loss from {losses[0]:.3f} to {losses[-1]:.3f}; the best two differ by {losses[1] - losses[0]:.3f}.\n")
    return "\n".join(parts)


def report(accuracy: dict, loss_rank: dict, tinystories: dict) -> str:
    return f"""# Experiment 019: scoring candidates by the rank of their loss

{status_line(loss_rank)}## Introduction

The search used to score a candidate by its validation accuracy (or by 1 / (loss + 1)) after training it on the simulation set. Both have a fixed scale: late in training all good candidates get almost the same number (a loss of 3.551 gives 0.21973, a loss of 3.553 gives 0.21964), while Monte Carlo 2 adds an exploration bonus that is far larger, so the score has almost no say in which candidate is measured again.

The **loss rank** score was tried as a fix: a candidate is scored by the place of its validation loss among the candidates the search compares, 1 for the lowest loss, 0 for the highest and the others spread evenly between them. A search compares only candidates grown from the same network, so only their order would matter. It was added as the default score, `gnn.Score(loss_rank=1.0)`, in commit `3558cfe` on branch `work/adding-score-by-rank`. With it, Monte Carlo 2 also scored every candidate again among its siblings after each measurement, and ranked the finalists among each other for each seed.

**Research question:** do networks grow as well with the loss-rank score as with the previous scores?

**Answer: no.** In both tests the loss-rank score grew smaller networks that ended worse, so it was dropped; growingnn keeps the previous scores (branch `work/generalization`). The CIFAR-10 growth regression, the check every branch must pass before it is merged, showed it first:

{summary_table(accuracy, loss_rank, tinystories)}

> [!CAPTION] Table A. The two tests after their last generation; the previous score is validation accuracy for CIFAR-10 and 1 / (loss + 1) for TinyStories. Details below.

## Setup

Two tests, each run with the previous score and with loss rank. First, the CIFAR-10 growth regression script, `{REGRESSION_SCRIPT}`, unchanged except for the score:

| Setting | Value |
| --- | --- |
| Data | CIFAR-10: 45,000 training images (random crop, flip, cutout), 5,000 validation, the 10,000 test images for reporting only |
| Start | a residual network with 904 parameters |
| Training | 10 generations of 30 epochs, SGD with momentum 0.9, cosine learning rate from 0.1 to 0.001 over 450 epochs |
| Search | Monte Carlo 2, 25 minutes per search, each candidate trained 10 epochs on a CCS simulation set (10% of the training images), no rollout |
| Score (tested) | before: `Score(accuracy=1.0, loss_rank=0.0)`; now: `Score(loss_rank=1.0)`; both average the last 2 scoring epochs |

> [!CAPTION] Table 0. Settings of both runs; only the score differs.

Results scored by accuracy: `experiments/output/train_cifar10/runs/exp019_export_regression/regression_after_widening_fix` (the runs after the conv widening fix in Experiment 017). Results scored by loss rank: `experiments/output/train_cifar10/runs/exp022_score_by_loss_rank/regression_loss_rank`, with the code it ran in `code_version.txt`.

## Results

### CIFAR-10 growth regression

The regression script was run with loss rank once (seed 1) and compared with its last two runs scored by accuracy, made after the conv widening fix of Experiment 017 on the same code apart from the score.

![CIFAR-10 growth scored by accuracy and by loss rank](/assets/experiments/{CHART})

> [!CAPTION] Figure 1. CIFAR-10 growth with the regression script, candidates scored by validation accuracy (blue) and by loss rank (orange); one line per seed. Top: training accuracy (bold) and validation accuracy (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (30 epochs per generation).

{table(accuracy, loss_rank)}

> [!CAPTION] Table 1. Each run of Figure 1, after its last epoch so far. "Channel widenings chosen" counts the searches that chose more channels for a convolution (known only for finished seeds).

{results_text(accuracy, loss_rank)}

{generation_table(accuracy, loss_rank)}

> [!CAPTION] Table 1b. Validation accuracy and parameters at the end of each generation of the regression runs (the network after the action chosen at the end of the generation before).

### TinyStories: Experiment 021 stage 3

Stage 3 of Experiment 021 grows a small language model (8k parameters, width 4) on TinyStories for 10 generations of 10 epochs, with AdamW at learning rate 0.01, and a Monte Carlo search of 5 minutes after each generation. Its runs were done once with the previous score, `Score(loss=1.0)` (1 / (loss + 1)), and once with `Score(loss_rank=1.0)`. Script: `experiments/exp021_tinystories_growth_settings.py`; results: `{EXP021.relative_to(ROOT).as_posix()}` (loss rank in `loss_rank_runs/`, the stopped attention run in `stopped_runs/`).

![TinyStories growth with the previous score and with loss rank](/assets/experiments/{TINYSTORIES_CHART})

> [!CAPTION] Figure 2. Experiment 021 stage 3, previous score (blue) and loss rank (orange), seed 1. Top: training loss (bold) and validation loss (dotted). Bottom: parameters. Gray lines are generation boundaries (10 epochs per generation). Where the runs grew alike the orange line covers the blue one.

{tinystories_table(tinystories)}

> [!CAPTION] Table 2. Each run of Figure 2 after its last epoch.

The loss falls only after a widening (Add Neurons, ×1.5 width). With the previous score the convolution start was widened three times, at generations 1 to 3; with loss rank twice, and from generation 3 on it chose actions of 20 to 165 parameters among 182 to 548 candidates, each measured about once. That one widening is the whole difference: 3.57 against 3.37.

### The searches: every action from the root

The figures below show, for each generation of the run scored by loss rank (seed 1), every action the search tried from the current network. The rank spreads these actions evenly from 0 to 1 whatever their losses, so its distribution is the same in every search (mean 0.5); what changes is the losses behind it. The board saves only the mean loss of each action, not each measurement, so the spread of one action's measurements is not shown.

{root_actions_section(simulations(LOSS_RANK_RUN))}
## Limitations

- One seed with the loss-rank score in each test; the CIFAR-10 gap (9 points) is much larger than the gap between the two accuracy seeds (0.3 points), the TinyStories gap rests on one seed of each.
- The attention-start run with loss rank was stopped at epoch 60; until then it grew like the run with the previous score.
- The search budget is wall-clock time, so a slower or busier GPU measures fewer candidates per search.
- Why the rank grows smaller networks is not tested. A likely cause: the rank keeps the order of the losses but drops the size of the gaps, so a large action that is clearly better ranks no higher than a small one that is a little better; late in a run, with many candidates measured once each, the noisy order of near-equal small actions decides.

## Conclusions and next steps

- The loss-rank score is worse than the previous scores: CIFAR-10 ended 9 points lower with a network four times smaller, and the TinyStories convolution start ended at a loss 0.2 higher, one widening fewer.
- It is dropped. growingnn goes back to the previous scores (accuracy for CIFAR-10, 1 / (loss + 1) for TinyStories), the code of branch `work/generalization`, which reached 81.2% and 81.5% on the regression.
- The problem it was meant to solve stays: late in a run good candidates get almost the same score, and a search of many candidates measures each about once. A fix should keep the size of the gaps (for example a loss scaled by the spread of the losses in the search) and be checked with this regression before it becomes the default.
"""


def main() -> None:
    accuracy = regression_run(ACCURACY_RUN, only_finished=True)
    loss_rank = regression_run(LOSS_RANK_RUN, only_finished=False)
    tinystories = tinystories_runs()
    chart(accuracy, loss_rank)
    chart_tinystories(tinystories)
    for search in simulations(LOSS_RANK_RUN):
        chart_root_actions(search, f"019-root-actions-gen{search['generation']}.png")
    REPORT.write_text(report(accuracy, loss_rank, tinystories), encoding="utf-8")

    def without_epochs(run: dict) -> dict:
        return {seed: {k: v for k, v in r.items() if k != "epochs"} for seed, r in run["runs"].items()}

    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps({"accuracy": without_epochs(accuracy), "loss_rank": without_epochs(loss_rank),
                                    "loss_rank_progress": loss_rank["progress"],
                                    "tinystories": {start: {score: {"epochs": len(e), "validation_loss": e[-1]["valLoss"] if e else None,
                                                                    "parameters": e[-1]["paramCount"] if e else None}
                                                            for score, e in scores.items()}
                                                    for start, scores in tinystories.items()}}, indent=1), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
