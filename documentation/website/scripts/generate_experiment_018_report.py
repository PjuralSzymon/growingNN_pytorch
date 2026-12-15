"""Build the Experiment 018 report: training settings for growing a TinyStories language model.

The runs come from ``experiments/exp021_tinystories_growth_settings.py``. The generator reads only run
files (``summary.json`` and each run's board). The final run was stopped by hand, so it has no result;
the report shows its first ``FINAL_SHOWN_EPOCHS`` epochs. ``generate_experiment_018_architectures.py``
draws the networks.

    pipenv run python documentation/website/scripts/generate_experiment_018_report.py
"""

from __future__ import annotations

import json
import os
import re
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-018-tinystories-growth-settings.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-018-tinystories-growth-settings.json"
RUNS_RELATIVE = "experiments/output/llm/runs/exp021_tinystories_growth_settings"
RUNS = ROOT / RUNS_RELATIVE
BOARD_FOLDERS = ("board", "board_final_training")  # one for each training of a run
FINAL_TRAINING_SHARE = 0.2  # of a "constant then cosine" run: its last training, without growth
COMPARED_EPOCH = 100  # every growth run has at least this many epochs; only the final run has more
# The final run was stopped by hand before its 550 epochs. The report shows this many of them and says where the
# loss stood at the last recorded one.
FINAL_SHOWN_EPOCHS = 300

RUN_NAME = re.compile(r"^(?P<network>.+)_(?P<optimizer>sgd|adamw)_lr(?P<learning_rate>[^_]+)_(?P<epochs>\d+)ep"
                      r"(?:_(?P<schedule>cosine|constant_then_cosine)_weight(?P<weight>[^_]+))?"
                      r"(?:_first(?P<stops_after>\d+)ep)?_seed(?P<seed>\d+)$")
OPTIMIZERS = {"sgd": "SGD", "adamw": "AdamW"}
NETWORKS = {
    "six_blocks_kernel3": "convolutions, kernel 3",
    "six_blocks_kernel7": "convolutions, kernel 7",
    "six_blocks_attention": "last two blocks attention",
    "six_blocks_attention_positions": "last two blocks attention, learned positions",
    "width4": "width 4, one convolution block",
    "width4_attention": "width 4, with one attention step",
    "width4_attention_positions": "width 4, with one attention step and learned positions",
    "width8": "width 8 (start of Experiment 017)",
}
SCHEDULES = {"cosine": "one cosine over all epochs",
             "constant_then_cosine": "constant while growing, then a final training on a cosine"}

# The same palette as the Experiment 017 charts (checked there with the dataviz validator).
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


def epochs_of(name: str) -> list[dict]:
    """Every trained epoch of a run, over all its trainings, each with its number in the whole run."""
    rows = []
    for board in BOARD_FOLDERS:
        part = (read_json(RUNS / name / board / "metrics/training.json") or {}).get("epochs", [])
        rows += [{**epoch, "epoch": len(rows) + 1 + index} for index, epoch in enumerate(part)]
    return rows


def run_of(name: str, results: dict) -> dict:
    """What the report needs of one run: its setting (read from its name, so an unfinished run has it
    too), its epochs and, when it has finished, its result."""
    setting = RUN_NAME.match(name).groupdict()
    planned = int(setting["stops_after"] or setting["epochs"])
    recorded = epochs_of(name)
    shown = FINAL_SHOWN_EPOCHS if planned > COMPARED_EPOCH else planned
    growth_epochs = shown
    if setting["schedule"] == "constant_then_cosine":
        growth_epochs = planned - round(planned * FINAL_TRAINING_SHARE)
    return {"name": name, **setting, "planned_epochs": planned, "growth_epochs": growth_epochs,
            "shown_epochs": shown, "grows": setting["schedule"] is not None, "epochs_data": recorded[:shown],
            "last_recorded": recorded[-1] if recorded else None, "result": results.get(name)}


def experiment() -> dict:
    summary = read_json(RUNS / "summary.json") or {"status": "pending", "stages": {}, "runs": {}}
    stages = {stage: {**data, "runs": [run_of(name, summary["runs"]) for name in data["runs"]]}
              for stage, data in summary["stages"].items()}
    # Stages 4 and 5 train only the new value; the run they compare it with comes from an earlier stage.
    earlier = stages.get("3 starting network", {"runs": []})["runs"]
    for stage, same in (("4 learning rate over the run", ("network",)),
                        ("5 parameter weight in the search score", ("network", "schedule"))):
        runs = stages.get(stage, {"runs": []})["runs"]
        if runs:
            compared = [run for run in earlier if not run["stops_after"] and run["name"] not in {r["name"] for r in runs}
                        and all(run[key] == runs[0][key] for key in same)]
            stages[stage]["runs"] = compared + runs
            earlier = earlier + runs
    return {**summary, "stages": stages}


# ---------------------------------------------------------------- stage names in the report

# The run names its stages 1 to 6. The report groups stages 2 and 3 as one stage, the starting network, in two
# parts: 2.1 chooses which kinds of block are worth trying as a start, 2.2 grows the starts and picks one.
STAGE_NUMBERS = {"1": "1", "2": "2.1", "3": "2.2", "4": "3", "5": "4", "6": "5"}
STAGE_TITLES = {"2 context": "building block type", "3 starting network": "starting architecture"}


def stage_number(stage: str) -> str:
    return STAGE_NUMBERS[stage.split(" ", 1)[0]]


def stage_name(stage: str) -> str:
    """'Stage 2.1: building block type'."""
    return f"Stage {stage_number(stage)}: {STAGE_TITLES.get(stage, stage.split(' ', 1)[1])}"


def renumbered(text: str) -> str:
    """A decision written by the run ('runs in stage 3') with the report's stage numbers."""
    return re.sub(r"\bstage (\d)\b", lambda match: f"stage {STAGE_NUMBERS[match.group(1)]}", text)


# ---------------------------------------------------------------- labels

def recipe_label(run: dict) -> str:
    return f"{OPTIMIZERS[run['optimizer']]}, learning rate {run['learning_rate']}"


def weight_label(run: dict) -> str:
    return f"parameter weight {run['weight']}"


def seed_label(run: dict) -> str:
    return f"seed {run['seed']}"


LABELS = {
    "1 optimizer and learning rate": recipe_label,
    "2 context": lambda run: NETWORKS[run["network"]],
    "3 starting network": lambda run: NETWORKS[run["network"]],
    "4 learning rate over the run": lambda run: SCHEDULES[run["schedule"]],
    "5 parameter weight in the search score": weight_label,
    "6 final": seed_label,
}


# ---------------------------------------------------------------- charts

def save(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_loss(axis, run: dict, color: str, label: str) -> None:
    """Training loss bold, validation loss thin and dotted, in the run's color."""
    x = [e["epoch"] for e in run["epochs_data"]]
    axis.plot(x, [e["trainLoss"] for e in run["epochs_data"]], color=color, lw=2.2, label=label)
    axis.plot(x, [e["valLoss"] for e in run["epochs_data"]], color=color, lw=1, ls=":", alpha=.7)


def loss_ceiling(runs: list[dict], after_epoch: int) -> float:
    """The highest loss after the first epochs, so the steep start does not flatten the rest of the chart."""
    return max(max(e["trainLoss"], e["valLoss"]) for run in runs for e in run["epochs_data"][after_epoch:after_epoch + 1])


def chart_fixed(panels: dict[str, list[tuple[str, dict]]], name: str) -> None:
    """Runs without growth (one training, no generation boundaries): one panel per group of runs."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4), sharey=True, squeeze=False)
    drawn = [run for runs in panels.values() for _, run in runs if run["epochs_data"]]
    for axis, (title, runs) in zip(axes[0], panels.items()):
        for color, (label, run) in zip(SERIES, runs):
            if run["epochs_data"]:
                plot_loss(axis, run, color, label)
        axis.set_title(title, fontsize=9)
        axis.set_xlim(0, max(run["planned_epochs"] for _, run in runs))
        axis.xaxis.set_major_locator(MultipleLocator(10))
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=.5)
        axis.set_xlabel("Epoch")
        axis.legend(fontsize=7, loc="upper right", title="bold: training, dotted: validation", title_fontsize=7)
    axes[0][0].set_ylim(top=loss_ceiling(drawn, 2))
    axes[0][0].set_ylabel("Next-token loss")
    fig.tight_layout()
    save(fig, name)


def generation_length(run: dict) -> int:
    return 1 + max(e["epochInGeneration"] for e in run["epochs_data"] if e["generation"] == 0)


def mark_generations(axes, length: int, growth_epochs: int, total: int) -> None:
    """Gray lines at every generation boundary; ticks and generation numbers at every generation, or
    at every fifth one when the run has more than 15."""
    step = 1 if growth_epochs // length <= 15 else 5
    for axis in axes:
        axis.set_xlim(0, total)
        axis.xaxis.set_major_locator(MultipleLocator(length * step))
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=.5)
        for boundary in range(length, growth_epochs + 1, length):
            if boundary < total:
                axis.axvline(boundary + .5, color=LINE, lw=.6, zorder=0)
    top = axes[0].secondary_xaxis("top")
    shown = range(0, growth_epochs // length, step)
    top.set_xticks([length * (g + .5) for g in shown], [str(g) for g in shown])
    top.tick_params(length=0, labelsize=7, colors=MUTED)
    top.set_xlabel("Generation", fontsize=8, color=MUTED)


def chart_growth(runs: list[tuple[str, dict]], name: str) -> bool:
    """Runs that grow: loss on top, parameters (log scale) below, one color per run."""
    runs = [(label, run) for label, run in runs if run["epochs_data"]]
    if not runs:
        return False
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for color, (label, run) in zip(SERIES, runs):
        plot_loss(top, run, color, label)
        bottom.step([e["epoch"] for e in run["epochs_data"]], [e["paramCount"] for e in run["epochs_data"]],
                    where="post", color=color, lw=1.6)
    mark_generations([top, bottom], generation_length(runs[0][1]), min(run["growth_epochs"] for _, run in runs),
                     runs[0][1]["shown_epochs"])
    top.set_ylim(top=loss_ceiling([run for _, run in runs], 2))
    top.set_ylabel("Next-token loss")
    top.legend(fontsize=7, loc="upper right", title="bold: training, dotted: validation", title_fontsize=7)
    bottom.set_yscale("log")
    bottom.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    bottom.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    bottom.yaxis.set_minor_formatter(NullFormatter())
    bottom.set_ylabel("Parameters (log scale)")
    bottom.set_xlabel("Epoch")
    save(fig, name)
    return True


# ---------------------------------------------------------------- tables

def number(value) -> str:
    return "—" if value is None else f"{value:,}"


def loss(value) -> str:
    return "—" if value is None else f"{value:.3f}"


def lowest_validation_loss(runs: list[dict]) -> dict | None:
    finished = [run for run in runs if run["result"]]
    return min(finished, key=lambda run: run["result"]["final_validation_loss"]) if finished else None


def table_fixed(stage: str, runs: list[dict]) -> str:
    best = lowest_validation_loss(runs)
    rows = ["| Setting | Parameters | Tokens it sees | Validation loss | Test loss | Test loss per paper token "
            "| Test tokens right | Minutes |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run in runs:
        label, result = LABELS[stage](run), run["result"]
        if not result:
            rows.append(f"| {label} | — | — | {'running' if run['epochs_data'] else 'pending'} | — | — | — | — |")
            continue
        mark = "**" if run is best else ""
        rows.append(f"| {mark}{label}{mark} | {number(result['parameters'])} | {result['context_tokens']} "
                    f"| {mark}{loss(result['final_validation_loss'])}{mark} | {loss(result['final_test_loss'])} "
                    f"| {loss(result['final_test_loss_per_paper_token'])} "
                    f"| {100 * result['final_test_token_accuracy']:.1f}% | {result['seconds'] / 60:.0f} |")
    return "\n".join(rows)


def table_growth(stage: str, runs: list[dict], widths: dict[str, int]) -> str:
    """*widths*: the width of each run's token vector after its last search."""
    rows = ["| Run | Parameters | Width of the token vector | Tokens it sees | Validation loss | Test loss "
            "| Test loss per paper token | Hours |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run in runs:
        result = run["result"]
        rows.append(f"| {LABELS[stage](run)} | {number(result['starting_parameters'])} → {number(result['parameters'])} "
                    f"| {TOKEN_VECTOR_WIDTH[run['network']]} → {widths[run['name']]} | {result['context_tokens']} "
                    f"| {loss(result['final_validation_loss'])} | {loss(result['final_test_loss'])} "
                    f"| {loss(result['final_test_loss_per_paper_token'])} | {result['seconds'] / 3600:.1f} |")
    return "\n".join(rows)


# ---------------------------------------------------------------- what the searches recorded

# An earlier run of 300 epochs, stopped by hand at epoch 260: not a run of any stage, but it took the same first
# steps as the width-4 runs and recorded its searches, so the sections about the searches use it too.
STOPPED_RUN = "stopped_runs/width4_adamw_lr0.01_300ep_cosine_weight0_seed1"
TOKEN_VECTOR_WIDTH = {"width4": 4, "width4_attention_positions": 4, "width8": 8}  # of the starting networks
VOCABULARY = 1024
WIDEN_TOKEN_VECTOR = "Widen the token vector"
ACTION_KINDS = {"Add Neurons": "Widen an inner width", "Residual Block": "Duplicate a step",
                "Add Res Linear Layer": "Add a residual linear layer", "Add Seq Linear Layer": "Add a sequential linear layer",
                "Widen Conv": "Widen a convolution", "Add Normalization": "Add a normalization"}
SEARCH_MINUTES = 5  # the limit the experiment sets
EPOCH_STEPS = 780  # 100,000 windows in batches of 128
SCORING_STEPS = 80  # 2 epochs on 5,000 windows in batches of 128


def widens_token_vector(added: int) -> bool:
    """One more value in the token vector adds a column to the embedding and to the output layer, so no
    other action of these small networks adds this much."""
    return added > 2 * VOCABULARY


def local_time(utc: str) -> datetime:
    return datetime.fromisoformat(utc.replace("Z", "+00:00")).astimezone()


def loss_of_score(score: float) -> float:
    """The search stores 1 / (loss + 1) when the loss is the only term of its score."""
    return 1 / score - 1


def drawing_seconds(generation: int, drawings: dict[int, list[float]]) -> float:
    """From the first to the last candidate drawing of a search: they are drawn in one go after the scoring."""
    times = drawings.get(generation, [])
    return max(times) - min(times) if times else 0.0


def candidate_drawings(board: Path) -> dict[int, list[float]]:
    """When each candidate drawing was written, by generation."""
    folder, times = board / "graphs/candidates", {}
    for entry in (os.scandir(folder) if folder.is_dir() else ()):
        generation = int(re.match(r"gen_(\d+)_cand_", entry.name).group(1))
        times.setdefault(generation, []).append(entry.stat().st_mtime)
    return times


def searches_of(run: dict) -> list[dict]:
    """Every search of a growth run that a whole generation of training followed: its candidates and time, the
    action it chose, what it expected of that action and what the training after it really brought."""
    board, width = RUNS / run["name"] / "board", TOKEN_VECTOR_WIDTH[run["network"]]
    epochs = (read_json(board / "metrics/training.json") or {}).get("epochs", [])[:run["shown_epochs"]]
    length = 1 + max(e["epochInGeneration"] for e in epochs)
    ends = {e["generation"]: e for e in epochs if e["epochInGeneration"] == length - 1}
    first_epochs = {e["generation"]: e for e in epochs if e["epochInGeneration"] == 0}
    drawings = candidate_drawings(board)
    ready = local_time(read_json(board / "main.json")["experimentStartedOn"])  # the next generation can start training
    rows = []
    for generation in sorted(ends):
        search = read_json(board / f"simulations/simulation_gen_{generation}.json")
        trained = read_json(board / f"generations/generation_{generation}.json")
        if not search or not trained or generation + 1 not in ends:
            break
        candidates, before = search["candidates"], search["paramCountBefore"]
        chosen = next(c for c in candidates if c["chosen"])
        added = chosen["paramCount"] - before
        ranked = sorted(candidates, key=lambda c: -c["score"])
        widenings = [place for place, c in enumerate(ranked, 1) if widens_token_vector(c["paramCount"] - before)]
        finalists = [c for c in candidates if c.get("finalistScores")]
        row = {"generation": generation, "candidates": len(candidates), "rollouts": search["rollouts"],
               "depth": search["maxDepth"], "different_results": len({(c["paramCount"], c["score"]) for c in candidates}),
               "residual_linear": sum(c["name"].startswith("Add Res Linear") for c in candidates),
               "search_seconds": search["durationSec"],
               "drawing_seconds": drawing_seconds(generation, drawings),
               "training_seconds": (local_time(trained["lastUpdate"]) - ready).total_seconds(),
               "kind": WIDEN_TOKEN_VECTOR if widens_token_vector(added)
               else next(kind for start, kind in ACTION_KINDS.items() if chosen["name"].startswith(start)),
               "added": added, "parameters_before": before, "width_before": width,
               "best_widening_place": widenings[0] if widenings else None,
               "same_widening_listed": Counter(c["paramCount"] for c in candidates
                                               if widens_token_vector(c["paramCount"] - before)).most_common(1)[0][1],
               "loss_before": ends[generation]["valLoss"], "learning_rate": ends[generation]["lr"],
               "change_after_one_epoch": first_epochs[generation + 1]["valLoss"] - ends[generation]["valLoss"],
               "real_change": ends[generation + 1]["valLoss"] - ends[generation]["valLoss"]}
        if float(run["weight"]) == 0 and finalists:
            checks = {c["action"]: [loss_of_score(score) for score in c["finalistScores"]] for c in finalists}
            means = {action: statistics.mean(losses) for action, losses in checks.items()}
            widening = [means[c["action"]] for c in finalists if widens_token_vector(c["paramCount"] - before)]
            others = [means[c["action"]] for c in finalists if not widens_token_vector(c["paramCount"] - before)]
            row |= {"expected_change": means[chosen["action"]] - row["loss_before"],
                    "recheck_noise": statistics.median(abs(a - b) for a, b in checks.values()),
                    "widening_behind_by": min(widening) - min(others) if widening and others else None}
        if widens_token_vector(added):
            width = int(width * float(re.search(r", ([\d.]+)\]", chosen["action"]).group(1)))
        row["width_after"] = width
        rows.append(row)
        ready = local_time(search["lastUpdate"])
    return rows


def growth_runs(stages: dict) -> list[dict]:
    """Every growth run with its searches, the final run and the stopped one included, each once."""
    rows = list({run["name"]: run for data in stages.values() for run in data["runs"]
                 if run["grows"] and run["epochs_data"]}.values())
    if (RUNS / STOPPED_RUN).is_dir():
        rows.append({"name": STOPPED_RUN, "network": "width4", "weight": "0", "planned_epochs": 300, "shown_epochs": 300,
                     "result": None, "epochs_data": epochs_of(STOPPED_RUN)})
    for run in rows:
        run["searches"] = searches_of(run)
    return rows


def final_run(runs: list[dict]) -> dict:
    """The run of the final stage."""
    return next(run for run in runs if run["planned_epochs"] > COMPARED_EPOCH and run["name"] != STOPPED_RUN)


def width_at(run: dict, epoch: int) -> int:
    """Width of the token vector at that epoch, counted from the widenings applied before it."""
    length = 10
    width = TOKEN_VECTOR_WIDTH[run["network"]]
    for search in run["searches"]:
        if (search["generation"] + 1) * length < epoch:
            width = search["width_after"]
    return width


def span(values: list[float], form: str) -> str:
    low, high = min(values), max(values)
    return format(low, form) if format(low, form) == format(high, form) else f"{format(low, form)} to {format(high, form)}"


# ---------------------------------------------------------------- what decided the loss of the growth runs

WIDTH_COLORS = {6: SERIES[3], 9: SERIES[0], 12: SERIES[2], 13: SERIES[1]}


def chart_loss_by_width(runs: list[dict], name: str) -> None:
    """Validation loss of every growth run over its first epochs, colored by the width its token vector ended with."""
    fig, axis = plt.subplots(figsize=(10, 4.6))
    at_end: dict[int, list[float]] = {}
    for run in runs:
        epochs = run["epochs_data"][:COMPARED_EPOCH]
        width = width_at(run, COMPARED_EPOCH)
        at_end.setdefault(width, []).append(epochs[-1]["valLoss"])
        axis.plot([e["epoch"] for e in epochs], [e["valLoss"] for e in epochs], color=WIDTH_COLORS[width], lw=1.6)
    mark_generations([axis], 10, COMPARED_EPOCH, COMPARED_EPOCH)
    offsets = {12: -7, 13: 5}  # the two lowest lines end close together
    for width, losses in at_end.items():
        count = f"{len(losses)} runs" if len(losses) > 1 else "1 run"
        axis.annotate(f"width {width}: {count}", (COMPARED_EPOCH, statistics.mean(losses)), xytext=(8, offsets.get(width, 0)),
                      textcoords="offset points", va="center", fontsize=8, color=INK, annotation_clip=False)
        axis.plot([COMPARED_EPOCH], [statistics.mean(losses)], "o", color=WIDTH_COLORS[width], ms=5, clip_on=False)
    axis.set_ylim(top=4.3)
    axis.set_ylabel("Validation loss")
    axis.set_xlabel("Epoch")
    save(fig, name)


def actions_table(runs: list[dict]) -> str:
    """Every kind of action the searches chose and what followed it."""
    groups: dict[str, list[dict]] = {}
    for run in runs:
        for search in run["searches"]:
            groups.setdefault(search["kind"], []).append(search)
    rows = ["| Action | Times chosen | Parameters added | Change of the validation loss in the next 10 epochs |",
            "| --- | ---: | ---: | ---: |"]
    for kind, chosen in sorted(groups.items(), key=lambda group: statistics.median(s["real_change"] for s in group[1])):
        mark = "**" if kind == WIDEN_TOKEN_VECTOR else ""
        rows.append(f"| {mark}{kind}{mark} | {len(chosen)} | {span([s['added'] for s in chosen], ',')} "
                    f"| {mark}{span([s['real_change'] for s in chosen], '+.3f')}{mark} |")
    return "\n".join(rows)


def best_action_section(runs: list[dict], figure: int, table: int, chart: str) -> str:
    by_width: dict[int, list[float]] = {}
    for run in runs:
        by_width.setdefault(width_at(run, COMPARED_EPOCH), []).append(run["epochs_data"][COMPARED_EPOCH - 1]["valLoss"])
    common = max(by_width, key=lambda width: len(by_width[width]))
    small = [s for s in final_run(runs)["searches"] if s["kind"] != WIDEN_TOKEN_VECTOR]
    return f"""### What was the best action?

**Widening the token vector.** The token vector is the list of values that describes one token; every step of the network reads it and writes back to it. A run starts with 4 values (8 in the width-8 start), and each widening makes the list 1.5 times as long: 4 → 6 → 9 → 13.

![Validation loss of every growth run, by the width of its token vector](/assets/experiments/{chart})

> [!CAPTION] Figure {figure}. Validation loss of all {len(runs)} growth runs over their first {COMPARED_EPOCH} epochs: the runs of stages 2.2 to 5, and an earlier run of the chosen setting that was stopped by hand. The color is the width of the token vector at epoch {COMPARED_EPOCH}. Gray lines are generation boundaries (10 epochs); an action is applied at each one.

Every large drop in Figure {figure} is a widening. The {len(by_width[common])} runs that stopped at width {common} did not all have the same settings, and still ended within {max(by_width[common]) - min(by_width[common]):.3f} of each other. The run that widened once more ended at {min(by_width[13]):.3f}, and the run that stopped at width 6 at {max(by_width[6]):.3f}.

{actions_table(runs)}

> [!CAPTION] Table {table}. Every action chosen in these runs. The change of the loss includes the 10 epochs of training after the action. A step is one half of a block: the mixing step or the feed-forward step.

A widening also adds many more parameters than the other actions, so this is not the gain per parameter. But the small actions do not add up to it: the last {len(small)} actions of the final run, none of them a widening, lowered the loss by {-sum(s['real_change'] for s in small):.3f} together. The one widening from 9 to 13 lowered it by {-third_widening(runs)['real_change']:.3f}.

**What this means for stages 2.2 to 4:** the attention start, the constant learning rate and the parameter weight 0.1 all stopped at width {common}. The chosen setting ended at the same loss in the runs where it stopped there too. So these stages did not show that the three are worse, only that their runs widened one time less.
"""


# ---------------------------------------------------------------- why the networks stopped widening

def third_widening(runs: list[dict]) -> dict:
    """The only search that widened a token vector of 9 values."""
    return next(s for run in runs for s in run["searches"] if s["kind"] == WIDEN_TOKEN_VECTOR and s["width_before"] == 9)


def scoring_table(runs: list[dict], instead: list[dict]) -> str:
    """What the search expected of a widening, and what the training after it brought after 1 and 10 epochs."""
    widenings: dict[str, list[dict]] = {}
    for search in sorted((s for run in runs for s in run["searches"] if s["kind"] == WIDEN_TOKEN_VECTOR),
                         key=lambda s: s["width_before"]):
        widenings.setdefault(f"Widen the token vector, {search['width_before']} → {search['width_after']}", []).append(search)
    rows = [f"| Action | Times | Expected by the search, {SCORING_STEPS} steps | Real, after 1 epoch ({EPOCH_STEPS} steps) "
            f"| Real, after 10 epochs ({10 * EPOCH_STEPS:,} steps) |", "| --- | ---: | ---: | ---: | ---: |"]
    for name, searches in {**widenings, "Duplicate a step, in place of 9 → 13": instead}.items():
        expected = [s["expected_change"] for s in searches if "expected_change" in s]
        rows.append(f"| {name} | {len(searches)} | {span(expected, '+.3f')} "
                    f"| {span([s['change_after_one_epoch'] for s in searches], '+.3f')} "
                    f"| {span([s['real_change'] for s in searches], '+.3f')} |")
    return "\n".join(rows)


def stopped_widening_section(runs: list[dict], table: int, time_figure: int) -> str:
    widened = third_widening(runs)
    # The other runs that came to their third search with the same network, scored by the loss alone.
    instead = [s for run in runs for s in run["searches"] if s["generation"] == 2 and s is not widened
               and s["parameters_before"] == widened["parameters_before"] and "expected_change" in s]
    same_point = [widened, *instead]
    assert all(s["best_widening_place"] == 1 for s in same_point) and all(s["kind"] == "Duplicate a step" for s in instead)
    lead = min(s["change_after_one_epoch"] for s in instead) - widened["change_after_one_epoch"]
    noise = statistics.median(s["recheck_noise"] for run in runs for s in run["searches"] if "recheck_noise" in s)
    last = final_run(runs)["searches"][-1]
    seconds = statistics.mean(s["training_seconds"] for s in same_point) / 10
    return f"""### Why did the networks stop widening?

**Because the simulation is too short to see the gain.** It trains every candidate for about {SCORING_STEPS} steps (2 epochs on 5,000 windows). The training after the action has about {EPOCH_STEPS} steps in every epoch.

{scoring_table(runs, instead)}

> [!CAPTION] Table {table}. Change of the validation loss from just before the search: what the search expected of the action it chose, and what the training after it brought. The expected change is known only for the runs scored by the loss alone. Last row: {len(instead)} runs that came to the widening from 9 to 13 with the same network and chose another action.

The wider the network already is, the less the search expects from a widening, until it expects nothing. {len(same_point)} runs came to the widening from 9 to 13 with the same network. In all of them the search first put the widening on top, but when it measured the 4 best candidates again, a duplicated step won in {len(instead)} of them, by at most {max(s['widening_behind_by'] for s in instead):.3f}. Two measurements of the same candidate already differ by about {noise:.3f}.

**How long should the simulation be? Our estimate: about {EPOCH_STEPS} steps, one full epoch, 10 times more than now.** After {SCORING_STEPS} steps the search saw no clear difference between the widening and the duplicated step. After {EPOCH_STEPS} steps the widening was ahead by {lead:.2f}. This is the shortest training for which we can show the gain; nothing was measured between {SCORING_STEPS} and {EPOCH_STEPS} steps, so less may be enough. About 310 steps were probably not: the width-8 run of Experiment 017 used that many, with another optimizer, and also widened the token vector only twice.

In the settings of the simulation, {EPOCH_STEPS} steps are 20 scoring epochs on 5,000 windows, or 5 on 20,000 windows. One candidate then takes about {seconds:.0f} seconds, so a search over {widened['candidates']} candidates takes about {widened['candidates'] * seconds / 60:.0f} minutes. With {number(last['candidates'])} candidates, as in the last search of Figure {time_figure}, it would take about {last['candidates'] * last['training_seconds'] / 10 / 3600:.0f} hours, because the network is slower to train by then. So the number of candidates has to go down first.

The learning rate is probably a second reason; this was not tested. Every candidate trains at the starting rate of 0.01, while the final run was already at {last['learning_rate']:.4f} at the last search of Figure {time_figure}. That search expected even the action it chose to raise the loss, by {last['expected_change']:.3f}.
"""


# ---------------------------------------------------------------- why the final run was so slow

def chart_time(run: dict, name: str) -> None:
    """Where the time of every generation went, and how many candidates its search had."""
    searches = run["searches"]
    x = [s["generation"] for s in searches]
    training = [s["training_seconds"] / 60 for s in searches]
    drawing = [s["drawing_seconds"] / 60 for s in searches]
    scoring = [(s["search_seconds"] - s["drawing_seconds"]) / 60 for s in searches]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    bars = {"width": .8, "edgecolor": "white", "linewidth": .6}
    top.bar(x, training, color=SERIES[2], label="training the network (10 epochs)", **bars)
    top.bar(x, scoring, bottom=training, color=SERIES[0], label="search: scoring the candidates", **bars)
    top.bar(x, drawing, bottom=[a + b for a, b in zip(training, scoring)], color=SERIES[1],
            label="search: drawing a PDF of every candidate", **bars)
    top.axhline(SEARCH_MINUTES, color=INK, lw=1, ls="--", label=f"search time set in the experiment ({SEARCH_MINUTES} minutes)")
    top.set_ylabel("Minutes")
    top.legend(fontsize=8, loc="upper left")
    bottom.bar(x, [s["candidates"] for s in searches], color=MUTED, **bars)
    bottom.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    bottom.set_ylabel("Candidates")
    bottom.set_xlabel("Generation")
    bottom.xaxis.set_major_locator(MultipleLocator(5))
    for axis in (top, bottom):
        axis.grid(True, axis="y", alpha=.5)
        axis.set_axisbelow(True)
    save(fig, name)


def slow_section(final: dict, figure: int, chart: str) -> str:
    searches = final["searches"]
    first, last = searches[0], searches[-1]
    training, search, drawing = (sum(s[key] for s in searches) / 3600
                                 for key in ("training_seconds", "search_seconds", "drawing_seconds"))
    copies = min(searches, key=lambda s: s["different_results"] / s["candidates"])
    return f"""### Why was the final run so slow?

**Because of the search, not the training.** In the {len(searches)} generations of Figure {figure} the network trained for {training:.1f} hours and the search took {search:.1f} hours. Every search was set to {SEARCH_MINUTES} minutes; the last one took {last['search_seconds'] / 60:.0f}.

![Time and candidates of every generation of the final run](/assets/experiments/{chart})

> [!CAPTION] Figure {figure}. The final run. Top: minutes of every generation; the drawing time is from the first to the last candidate file of a search. Bottom: the number of candidate actions in its search.

- **The number of candidates keeps growing**, from {number(first['candidates'])} to {number(last['candidates'])}, and the {SEARCH_MINUTES} minutes do not stop a search: Monte Carlo 2 goes on until it has scored every candidate once. {100 * last['residual_linear'] / last['candidates']:.0f}% of the candidates of the last search add a small linear layer between two layers, and every layer added that way gives the next search more pairs to connect.
- **Drawing PDFs took {drawing:.1f} hours, {100 * drawing / search:.0f}% of the search time.** The run drew every candidate, {number(sum(s['candidates'] for s in searches))} in all, and the training uses none of the drawings.
- **Many candidates are copies of the same change.** In the last search one widening of the token vector was listed {last['same_widening_listed']} times, once for every layer that writes the token vector. In the search after generation {copies['generation']}, {number(copies['candidates'])} candidates gave only {number(copies['different_results'])} different results.
"""


def summary(stages: dict, runs: list[dict]) -> str:
    """The short conclusion; the sections after it explain its points about the search."""
    searches = final_run(runs)["searches"]
    search, training, drawing = (sum(s[key] for s in searches)
                                 for key in ("search_seconds", "training_seconds", "drawing_seconds"))
    grown = min(runs, key=lambda run: run["epochs_data"][-1]["valLoss"])["epochs_data"][-1]
    blocks = {run["network"]: run["result"] for run in stages["2 context"]["runs"]}
    fixed = blocks["six_blocks_attention_positions"]
    convolution = min(blocks[name]["final_validation_loss"] for name in ("six_blocks_kernel3", "six_blocks_kernel7"))
    # The attention start against the convolution starts whose token vector ended at the same width.
    attention = next(run for run in runs if run["network"] == "width4_attention_positions")
    same_width = [run["epochs_data"][COMPARED_EPOCH - 1]["valLoss"] for run in runs if run["network"] == "width4"
                  and width_at(run, COMPARED_EPOCH) == width_at(attention, COMPARED_EPOCH)]
    return f"""The stages chose AdamW at learning rate 0.01, the width-4 start, one cosine over the run and parameter weight 0. Growing did not give a good language model: the best growth run ended at a validation loss of {loss(grown['valLoss'])} with {number(grown['paramCount'])} parameters, while a fixed network of {number(fixed['parameters'])} parameters reached {loss(fixed['final_validation_loss'])} in {fixed['seconds'] / 60:.0f} minutes.

**For future experiments: use attention blocks with learned positions.** In stage 2.1 they were the best block: with attention in the last two of its six blocks, the network reached a validation loss of {loss(fixed['final_validation_loss'])}, against {loss(convolution)} for the best network of only convolutions and about the same size.

**Stage 2.2 was a mistake, and its result is misleading.** It should have taken the block that won stage 2.1 and grown it in different configurations. Instead it compared one small attention start with convolution starts and chose a convolution start, so stages 3 to 5 did not use what stage 2.1 had found. The comparison does not show that attention is worse: its run only widened the token vector one time less. Convolution runs that stopped at the same width ended at the same loss ({loss(attention['epochs_data'][COMPARED_EPOCH - 1]['valLoss'])} with attention, {span(same_width, '.3f')} without).

The searches show why the networks stayed small:

- **The best action was to widen the token vector.** Every widening was followed by a large drop of the loss, and no other action was.
- **The search stopped choosing it**, because it trains a candidate too briefly to see the gain: about {SCORING_STEPS} steps, where we estimate that it needs about {EPOCH_STEPS}.
- **The search took {100 * search / (search + training):.0f}% of the final run's time**, and {100 * drawing / search:.0f}% of that went into drawing PDFs.

Every setting ran on one seed.
"""


# ---------------------------------------------------------------- report

STAGE_TEXT = {
    "1 optimizer and learning rate":
        "Stage 1 picks the optimizer and its learning rate. To do it quickly it trains a fixed network that does "
        "not grow (378,816 parameters) for 30 epochs, 17 minutes a run, with six settings: SGD with momentum 0.9 at "
        "learning rates 0.1, 0.3 and 1.0, and AdamW at 0.001, 0.003 and 0.01. The one with the lowest validation "
        "loss wins and is used by every later stage.",
    "2 context":
        "Which kind of block learns TinyStories best? Four fixed networks of about 380,000 parameters (width 64, six "
        "blocks) train for 30 epochs with the winner of stage 1. They differ only in the mixing step, the part of a "
        "block that reads earlier tokens:\n\n"
        "1. **Convolutions, kernel 3.** The network of stage 1. It sees 13 tokens.\n"
        "2. **Convolutions, kernel 7.** It sees 37 tokens.\n"
        "3. **Attention in the last two blocks.** It sees the whole window of 256 tokens.\n"
        "4. **Attention in the last two blocks, with learned positions.** The same, and it can also tell how far back "
        "a token is.\n\n"
        "Attention goes on to stage 2.2 only when it beats the best convolution network by 0.03 or more, and learned "
        "positions only when they lower the loss by another 0.02. The kernel does not go on, because the search can "
        "widen a kernel itself.",
    "3 starting network":
        "Stage 2.1 let attention with learned positions through, so this stage checks whether attention also helps a "
        "small network that grows. It grows three starting networks (Figure 3a) for 100 epochs each, with a search "
        "after every 10 epochs:\n\n"
        "1. **Width 4, convolution** (8,328 parameters). One convolution block, the smallest start.\n"
        "2. **Width 4, with attention** (9,420 parameters). The same network with one attention step and learned "
        "positions added. It wins only when its validation loss is lower by 0.02 or more.\n"
        "3. **Width 8, convolution** (16,880 parameters). The start of Experiment 017, twice as wide. It is only a "
        "reference and cannot win, because this experiment is about growing from 8,328 parameters.",
    "4 learning rate over the run":
        "Should the learning rate fall during the whole run, or stay constant while the network grows? The width-4 "
        "start grows again, now at a constant rate for 80 epochs, and then trains for 20 epochs on a cosine without "
        "growing. It is compared with the run of stage 2.2, which has one cosine over all 100 epochs, and wins only when "
        "its validation loss is lower by 0.02 or more.",
    "5 parameter weight in the search score":
        "Should the search prefer small networks? Its score can also count the parameters, here with a weight of 0 (as "
        "in the earlier stages), 0.1 or 0.5. All three runs start from the width-4 network, the one chosen in stage 2.2; "
        "the width-8 network was only a reference there. The winner is the smallest network within 0.02 of the best "
        "validation loss.",
    "6 final":
        "All chosen settings together, planned for 550 epochs on two seeds. The run was stopped by hand because it was "
        f"too slow, and seed 2 did not run. Figure 6 shows the first {FINAL_SHOWN_EPOCHS} epochs of seed 1.\n\n"
        "**What we check: does a longer run grow a better network?**",
}


# Under every drawing of a network: the documentation page that explains its boxes.
HOW_TO_READ = "[[How to read network graphs|How to read this graph]]."

# A drawing of what a stage compares, shown before its results: stage -> (image, caption).
DIAGRAMS = {
    "1 optimizer and learning rate": (
        "018-stage1-fixed-network-block.png",
        "The fixed network of stage 1 with one of its six blocks (the input at the top). The "
        "[whole network](/assets/experiments/018-stage2-network-six_blocks_kernel3.png) repeats the part from `norms.0` "
        "to the second `add` six times. Blue: the layers of the convolution step. " + HOW_TO_READ),
    "2 context": (
        "018-stage2-architectures.png",
        "The three kinds of block, each drawn as a network with one block (the input at the top). Colored: the mixing "
        "step; yellow: the learned positions. Networks 1 and 2 have six blocks of their kind. Networks 3 and 4 have four "
        "blocks of the first kind and then two attention blocks, and only 4 has the learned positions. The whole "
        "networks: " + ", ".join(
            f"[{index}](/assets/experiments/018-stage2-network-{network}.png)" for index, network in enumerate(
                ("six_blocks_kernel3", "six_blocks_kernel7", "six_blocks_attention", "six_blocks_attention_positions"), 1))
        + ". " + HOW_TO_READ),
    "3 starting network": (
        "018-stage3-starting-networks.png",
        "The three starting networks, drawn whole (the input at the top). Blue: the convolution step, green: the "
        "attention step, yellow: the learned positions. " + HOW_TO_READ),
}


def decision_text(stage: str, data: dict) -> str:
    """The run's decision in the words of the report."""
    decision = data["decision"]
    if stage == "1 optimizer and learning rate":
        return decision.replace("adamw", "AdamW").replace("sgd", "SGD")
    if stage == "3 starting network":
        chosen = next(run for run in data["runs"] if decision == f"start from {run['network']}")
        return (f"start from width {TOKEN_VECTOR_WIDTH[chosen['network']]} "
                f"({number(chosen['result']['starting_parameters'])} parameters)")
    if stage == "4 learning rate over the run":
        losses = {run["schedule"]: loss(run["result"]["final_validation_loss"]) for run in data["runs"]}
        other = next(schedule for schedule in losses if schedule != decision)
        return f"{SCHEDULES[decision]} (validation loss {losses[decision]} against {losses[other]})"
    if stage == "5 parameter weight in the search score":
        return f"parameter {decision.split(':')[0]}"
    return renumbered(decision)


def final_answer(stages: dict, run: dict) -> str:
    """Under the chart of the final stage: where the run stands against the 100-epoch run of the same setting."""
    chosen = next(r for r in stages["3 starting network"]["runs"] if r["network"] == "width4")
    shown, last = run["epochs_data"][-1], run["last_recorded"]
    return (f"**Answer: no.** After {len(run['epochs_data'])} epochs the validation loss was {loss(shown['valLoss'])} with "
            f"{number(shown['paramCount'])} parameters. The same setting reached "
            f"{loss(chosen['result']['final_validation_loss'])} in 100 epochs in stage 2.2. The epochs that are not shown "
            f"change nothing: at epoch {last['epoch']}, the last one recorded, the loss was {loss(last['valLoss'])}.")


# The stage whose loss chart comes before its drawing.
CHART_FIRST = {"1 optimizer and learning rate"}
# Stages whose chart and decision say it all.
NO_TABLE = {"1 optimizer and learning rate", "4 learning rate over the run", "6 final"}

WIDTH_CHART, TIME_CHART = "018-loss-by-width.png", "018-search-time.png"

# Stages 2.1 and 2.2 are parts of one stage, under this heading.
STARTING_NETWORK = """## Stage 2: starting network

The search has no action that adds attention, so a grown network has attention only when it starts with it. The starting network is therefore chosen in two steps: stage 2.1 checks on large fixed networks which kind of block is worth starting with, and stage 2.2 grows small networks made of those blocks.
"""


def stage_one_answer(stage_one: dict) -> str:
    """Under the chart of stage 1: the winner, how far the others are, and whether it is at the edge of the grid."""
    finished = [run for run in stage_one["runs"] if run["result"]]
    best = lowest_validation_loss(finished)
    if not best:
        return ""
    others = sorted(run["result"]["final_validation_loss"] for run in finished if run is not best)
    return (f"**{OPTIMIZERS[best['optimizer']]} at learning rate {best['learning_rate']} reached the lowest validation "
            f"loss, {loss(best['result']['final_validation_loss'])}**; the other settings ended between "
            f"{loss(others[0])} and {loss(others[-1])}.{edge_of_grid(stage_one)}{rate_floor(finished)}")


def rate_floor(runs: list[dict]) -> str:
    """The library never trains below a learning rate of 0.001, which cut the cosine of the small rates."""
    ends = [run["epochs_data"][-1]["lr"] for run in runs if run["optimizer"] == "adamw"]
    if not ends or min(ends) < 0.001:
        return ""
    return (" The AdamW runs were not compared on the planned schedule: growingnn never trains below a learning rate of "
            "0.001, so AdamW at 0.001 trained at a constant rate and the other two stopped falling at 0.001.")


def stage_section(figure: int, table: int | None, stage: str, stages: dict, chart: str, caption: str,
                  widths: dict[str, int]) -> str:
    data, part = stages[stage], "." in stage_number(stage)
    runs = data["runs"]
    lines = ([STARTING_NETWORK] if stage_number(stage) == "2.1" else []) + [
        f"{'###' if part else '##'} {stage_name(stage)}", "", STAGE_TEXT[stage], ""]
    diagram = DIAGRAMS.get(stage)
    parts = [("chart", chart)] + ([("drawing", diagram)] if diagram else [])
    if stage not in CHART_FIRST:
        parts.reverse()
    for index, (kind, item) in enumerate(parts):
        letter = "ab"[index] if len(parts) == 2 else ""
        if kind == "drawing":
            lines += [f"![Networks of {stage_name(stage).lower()}](/assets/experiments/{item[0]})", "",
                      f"> [!CAPTION] Figure {figure}{letter}. {item[1]}", ""]
        else:
            lines += [f"![{stage_name(stage)}](/assets/experiments/{item})", "",
                      f"> [!CAPTION] Figure {figure}{letter}. {caption}", ""]
            if stage in CHART_FIRST:
                lines += [stage_one_answer(data), "", "The network trained in this stage is an example structure "
                          "based on the LFM2 model, with six convolution blocks at width 64; it does not come from "
                          "another experiment.", ""]
    if table:
        grows = any(run["grows"] for run in runs)
        lines += [table_growth(stage, runs, widths) if grows else table_fixed(stage, runs), "",
                  f"> [!CAPTION] Table {table}. {stage_name(stage)}, seed 1. "
                  + ("" if grows else "Bold: the lowest validation loss. ")
                  + "\"Per paper token\" is the test loss times 1.322, comparable with the TinyStories paper.", ""]
    if data["decision"]:
        lines += [f"**Decision:** {decision_text(stage, data)}.", ""]
    if stage == "6 final":
        lines += [final_answer(stages, runs[0]), ""]
    return "\n".join(lines)


def edge_of_grid(stage_one: dict) -> str:
    """A limitation when the winning learning rate is the highest or lowest one tested for its optimizer."""
    best = lowest_validation_loss(stage_one["runs"])
    if not best or stage_one["decision"] is None:
        return ""
    rates = sorted(float(run["learning_rate"]) for run in stage_one["runs"] if run["optimizer"] == best["optimizer"])
    rate = float(best["learning_rate"])
    if rate not in (rates[0], rates[-1]):
        return ""
    side = "highest" if rate == rates[-1] else "lowest"
    return (f" It is the {side} learning rate tested for {OPTIMIZERS[best['optimizer']]}, so a "
            f"{'higher' if side == 'highest' else 'lower'} rate may be better still.")


def report(data: dict, charts: dict[str, str], runs: list[dict]) -> str:
    stages = data["stages"]
    captions = {
        "1 optimizer and learning rate": "Next-token loss of the fixed network for each optimizer and learning rate; "
                                         "training (bold) and validation (dotted). One training of 30 epochs, no growth, "
                                         "so no generation boundaries.",
        "2 context": "Next-token loss of the fixed-size network for each way to see earlier tokens; training (bold) "
                     "and validation (dotted). One training of 30 epochs, no growth.",
        "3 starting network": "Growth runs from each starting network. Top: next-token loss, training (bold) and "
                              "validation (dotted). Bottom: parameters on a log scale. Gray lines are generation "
                              "boundaries (10 epochs per generation); a search follows each one.",
        "4 learning rate over the run": "The two learning-rate schedules. Top: next-token loss, training (bold) and "
                                        "validation (dotted). Bottom: parameters on a log scale. Gray lines are "
                                        "generation boundaries (10 epochs per generation); the final training of the "
                                        "constant schedule has none.",
        "5 parameter weight in the search score": "Growth runs for each weight of the parameter count in the search's "
                                                  "score. Top: next-token loss, training (bold) and validation "
                                                  "(dotted). Bottom: parameters on a log scale. Gray lines are "
                                                  "generation boundaries (10 epochs per generation).",
        "6 final": "The final setting, seed 1. Top: next-token loss, training (bold) and validation (dotted). "
                   "Bottom: parameters on a log scale. Gray lines are generation boundaries (10 epochs per generation).",
    }
    widths = {run["name"]: run["searches"][-1]["width_after"] for run in runs}
    tables = {stage: index for index, stage in enumerate((s for s in stages if s not in NO_TABLE), start=2)}
    sections = "\n".join(stage_section(figure, tables.get(stage), stage, stages, charts[stage], captions[stage], widths)
                         for figure, stage in enumerate(stages, start=1))
    figures, last_table = len(stages), 1 + len(tables)
    return f"""# Experiment 018: training settings for growing a TinyStories language model

## Context

In Experiment 017 the grown language models stayed at a test loss of 2.51 and 2.77. This experiment looks for the training settings around the algorithm that let growingnn grow a TinyStories language model from 8,328 parameters into a good one of at most 500,000 parameters.

## Setup

The experiment tests the settings one at a time, in five stages: the optimizer and learning rate (stage 1), the starting network (stage 2, in two parts), the learning rate over the run (stage 3), the weight of the parameter count in the search's score (stage 4), and all chosen settings together in a longer run (stage 5). Each stage's winner is used by every later stage; the rules for choosing a winner were fixed before any run. Stage 1 and stage 2.1 train fixed networks that do not grow; from stage 2.2 on the networks grow.

| Fixed in every run | Value |
| --- | --- |
| Data | all of TinyStories; the validation split's stories split in half into validation and test |
| Tokenizer | byte-level BPE, 1,024 tokens; 1.322 of our tokens for one token of the TinyStories paper |
| Training | windows of 256 tokens, 100,000 new windows per epoch, batch 128, gradient clipping at 1, no weight decay |
| Growth | generations of 10 epochs; growth actions only (no shrinking, no dropout) |
| Search | Monte Carlo 2, 5 minutes, or longer until every candidate is scored once. A candidate is scored by its next-token validation loss after 2 epochs on 5,000 training windows. The 4 best are then measured 2 more times on the whole validation set, and the best of them is applied |
| Size goal | at most 500,000 parameters, checked at the end; nothing limits the search to it |
| Time | 72 hours of training for the whole experiment |

> [!CAPTION] Table 1. Settings that no stage changes.

{sections}
## Summary

{summary(stages, runs)}
{best_action_section(runs, figures + 1, last_table + 1, WIDTH_CHART)}
{stopped_widening_section(runs, last_table + 2, figures + 2)}
{slow_section(final_run(runs), figures + 2, TIME_CHART)}"""


def main() -> None:
    data = experiment()
    stages = data["stages"]
    charts: dict[str, str] = {}

    def labeled(stage: str, runs: list[dict] | None = None) -> list[tuple[str, dict]]:
        return [(LABELS[stage](run), run) for run in (stages[stage]["runs"] if runs is None else runs)]

    stage = "1 optimizer and learning rate"
    if stage in stages and any(run["epochs_data"] for run in stages[stage]["runs"]):
        panels = {OPTIMIZERS[optimizer]: [(f"learning rate {run['learning_rate']}", run)
                                          for run in stages[stage]["runs"] if run["optimizer"] == optimizer]
                  for optimizer in OPTIMIZERS}
        chart_fixed({title: runs for title, runs in panels.items() if runs}, "018-stage1-optimizer.png")
        charts[stage] = "018-stage1-optimizer.png"
    stage = "2 context"
    if stage in stages and any(run["epochs_data"] for run in stages[stage]["runs"]):
        chart_fixed({"Fixed size, winner of stage 1": labeled(stage)}, "018-stage2-context.png")
        charts[stage] = "018-stage2-context.png"
    for stage, name in (("3 starting network", "018-stage3-start.png"),
                        ("4 learning rate over the run", "018-stage4-schedule.png"),
                        ("5 parameter weight in the search score", "018-stage5-parameter-weight.png"),
                        ("6 final", "018-stage6-final.png")):
        if stage in stages and chart_growth(labeled(stage), name):
            charts[stage] = name

    runs = growth_runs(stages)
    chart_loss_by_width(runs, WIDTH_CHART)
    chart_time(final_run(runs), TIME_CHART)

    REPORT.write_text(report(data, charts, runs), encoding="utf-8")
    snapshot = {key: value for key, value in data.items() if key not in ("stages", "runs")}
    snapshot["stages"] = {stage: {"decision": s["decision"], "skipped": s["skipped"],
                                  "runs": [{"name": run["name"], "epochs_trained": len(run["epochs_data"]),
                                            "result": {k: v for k, v in (run["result"] or {}).items() if k != "generations"}
                                            or None} for run in s["runs"]]}
                          for stage, s in stages.items()}
    snapshot["searches"] = {run["name"]: run["searches"] for run in runs}
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
