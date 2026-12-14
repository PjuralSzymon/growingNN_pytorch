"""Build the Experiment 018 report: training settings for growing a TinyStories language model.

The runs come from ``experiments/exp021_tinystories_growth_settings.py``. The generator reads only run
files (``summary.json`` and each run's board), so it can be rerun while the experiment is training:
every finished run is shown, the running one is drawn up to its last epoch, and the page says it is
partial.

    pipenv run python documentation/website/scripts/generate_experiment_018_report.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-018-tinystories-growth-settings.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-018-tinystories-growth-settings.json"
SCRIPT = "experiments/exp021_tinystories_growth_settings.py"
RUNS_RELATIVE = "experiments/output/llm/runs/exp021_tinystories_growth_settings"
RUNS = ROOT / RUNS_RELATIVE
BOARD_FOLDERS = ("board", "board_final_training")  # one for each training of a run
FINAL_TRAINING_SHARE = 0.2  # of a "constant then cosine" run: its last training, without growth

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
    """What the report needs of one run: its setting (read from its name, so a running run has it
    too), its epochs so far and, when it has finished, its result."""
    setting = RUN_NAME.match(name).groupdict()
    planned = int(setting["stops_after"] or setting["epochs"])
    epochs = epochs_of(name)
    growth_epochs = planned
    if setting["schedule"] == "constant_then_cosine":
        growth_epochs = planned - round(planned * FINAL_TRAINING_SHARE)
    return {"name": name, **setting, "planned_epochs": planned, "growth_epochs": growth_epochs,
            "grows": setting["schedule"] is not None, "epochs_data": epochs, "result": results.get(name)}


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
        done = len(run["epochs_data"])
        state = "" if run["result"] else f" (still training: {done} of {run['planned_epochs']} epochs)"
        plot_loss(top, run, color, label + state)
        bottom.step([e["epoch"] for e in run["epochs_data"]], [e["paramCount"] for e in run["epochs_data"]],
                    where="post", color=color, lw=1.6)
    longest = max((run for _, run in runs), key=lambda run: run["planned_epochs"])
    mark_generations([top, bottom], generation_length(longest), min(run["growth_epochs"] for _, run in runs
                                                                    if run["planned_epochs"] == longest["planned_epochs"]),
                     longest["planned_epochs"])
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


def table_growth(stage: str, runs: list[dict]) -> str:
    rows = ["| Run | Epochs | Parameters | Actions | Tokens it sees | Validation loss | Test loss "
            "| Test loss per paper token | Hours |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run in runs:
        label, result, epochs = LABELS[stage](run), run["result"], run["epochs_data"]
        if result:
            actions = sum(generation["action"] is not None for generation in result["generations"])
            rows.append(f"| {label} | {run['planned_epochs']} | {number(result['starting_parameters'])} → "
                        f"{number(result['parameters'])} | {actions} | {result['context_tokens']} "
                        f"| {loss(result['final_validation_loss'])} | {loss(result['final_test_loss'])} "
                        f"| {loss(result['final_test_loss_per_paper_token'])} | {result['seconds'] / 3600:.1f} |")
        elif epochs:
            rows.append(f"| {label} | {len(epochs)} of {run['planned_epochs']}, still training "
                        f"| {number(epochs[0]['paramCount'])} → {number(epochs[-1]['paramCount'])} | — | — "
                        f"| {loss(epochs[-1]['valLoss'])} so far | — | — | — |")
        else:
            rows.append(f"| {label} | pending | — | — | — | — | — | — | — |")
    return "\n".join(rows)


def chosen_actions(runs: list[dict], stage: str) -> str:
    """One sentence per finished growth run: how often the search chose each kind of action."""
    sentences = []
    for run in runs:
        if run["result"]:
            kinds = Counter(generation["action"].split()[0] for generation in run["result"]["generations"]
                            if generation["action"])
            if kinds:
                sentences.append(f"{LABELS[stage](run).capitalize()}: "
                                 + ", ".join(f"{count} × {kind}" for kind, count in kinds.most_common()) + ".")
    return "Actions the searches chose. " + " ".join(sentences) if sentences else ""


# ---------------------------------------------------------------- what the chosen actions added and gained

ACTION_KINDS = {"ResidualBlockAction": "Duplicate a block", "AddResLinearLayer": "Add a residual linear layer",
                    "AddSeqLinearLayer": "Add a sequential linear layer", "AddNormalization": "Add a normalization"}
WIDEN_TOKEN_VECTOR = "Widen the token vector"
TOKEN_VECTOR_WRITERS = ("out_proj", "embed")  # in these networks a layer with such a name writes the token vector
SCHEDULE_NAMES = {"cosine": "cosine", "constant_then_cosine": "constant, then cosine"}


def action_kind(action: str) -> str:
    """The kind of a chosen action in the report's words. Adding neurons to a layer that writes the
    token vector widens every layer that reads or writes it, the embedding and the output layer included."""
    name, target = action.split()[:2]
    if name == "AddNeurons":
        return WIDEN_TOKEN_VECTOR if any(part in target for part in TOKEN_VECTOR_WRITERS) else "Widen an inner width"
    if name == "WidenConv":
        return f"Widen a convolution's {action.split()[-1]}"
    return ACTION_KINDS.get(name, name)


def applied_actions(result: dict) -> list[dict]:
    """Each action of a finished growth run with the generation that trained after it: the parameters
    it added and the change of the validation loss over that generation."""
    rows = result["generations"]
    length = rows[0]["epochs"]
    return [{"kind": action_kind(before["action"]), "generation": index,
             "added": after["parameters"] - before["parameters"],
             "loss_change": after["validation_loss"] - before["validation_loss"]}
            for index, (before, after) in enumerate(zip(rows, rows[1:]))
            if before["action"] and after["epochs"] - before["epochs"] == length]


def finished_growth_runs(stages: dict) -> list[dict]:
    """Every finished growth run once (stages 4 and 5 list a run of an earlier stage again)."""
    runs = {run["name"]: run for data in stages.values() for run in data["runs"] if run["grows"] and run["result"]}
    return list(runs.values())


def setting_label(run: dict) -> str:
    parts = [NETWORKS[run["network"]], SCHEDULE_NAMES[run["schedule"]], f"parameter weight {run['weight']}"]
    return "; ".join(parts + ([] if run["seed"] == "1" else [f"seed {run['seed']}"]))


def span(values: list[float], form: str) -> str:
    low, high = min(values), max(values)
    return format(low, form) if low == high else f"{format(low, form)} to {format(high, form)}"


def actions_section(stages: dict, first_table: int) -> str:
    """Two tables over every finished growth run: where each run's parameters came from, and what
    followed each kind of action."""
    runs = finished_growth_runs(stages)
    actions = {run["name"]: applied_actions(run["result"]) for run in runs}
    everything = [action for run in runs for action in actions[run["name"]]]
    if not everything:
        return ""
    widenings = [action for action in everything if action["kind"] == WIDEN_TOKEN_VECTOR]
    lines = ["### What the chosen actions added and gained", "",
             f"Every finished growth run of the stages above, {len(runs)} so far. An action is applied after a "
             "generation; the 10 epochs that follow show what it added and how the loss moved.", ""]
    if widenings:
        added, total = sum(a["added"] for a in widenings), sum(a["added"] for a in everything)
        lines += [f"Widening the token vector was chosen {len(widenings)} times, always in the first "
                  f"{1 + max(a['generation'] for a in widenings)} generations of a run. It added {added:,} of the "
                  f"{total:,} parameters that all actions added ({100 * added / total:.0f}%).", ""]
    lines += ["| Run | Epochs | Widenings of the token vector | Parameters they added | Parameters the other actions added "
              "| Parameters at the end | Validation loss |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run in sorted(runs, key=lambda run: run["result"]["final_validation_loss"]):
        wide = [a["added"] for a in actions[run["name"]] if a["kind"] == WIDEN_TOKEN_VECTOR]
        other = [a["added"] for a in actions[run["name"]] if a["kind"] != WIDEN_TOKEN_VECTOR]
        lines.append(f"| {setting_label(run)} | {run['planned_epochs']} | {len(wide)} | {sum(wide):,} | {sum(other):,} "
                     f"| {number(run['result']['parameters'])} | {loss(run['result']['final_validation_loss'])} |")
    lines += ["", f"> [!CAPTION] Table {first_table}. Where the parameters of each finished growth run came from, "
                  "lowest validation loss first. \"Widening the token vector\" is adding neurons to a layer that writes "
                  "the token vector (a step's `out_proj`); it widens every layer on that vector, the embedding and the "
                  "output layer included.", "",
              "| Kind of action | Times chosen | Parameters added | Change of the validation loss over the next generation |",
              "| --- | ---: | ---: | ---: |"]
    kinds = sorted({a["kind"] for a in everything},
                   key=lambda kind: min(a["loss_change"] for a in everything if a["kind"] == kind))
    for kind in kinds:
        of_kind = [a for a in everything if a["kind"] == kind]
        lines.append(f"| {kind} | {len(of_kind)} | {span([a['added'] for a in of_kind], ',')} "
                     f"| {span([a['loss_change'] for a in of_kind], '+.3f')} |")
    lines += ["", f"> [!CAPTION] Table {first_table + 1}. What followed each kind of action, over the same runs. The change "
                  "of the validation loss is from the end of the generation before the action to the end of the generation "
                  "after it, so it includes 10 epochs of training. It is not a clean comparison of the kinds: the "
                  "actions chosen early in a run train at a higher learning rate and from a higher loss.", ""]
    start = next((run for run in runs if stages["3 starting network"]["decision"] == f"start from {run['network']}"
                  and run in stages["3 starting network"]["runs"]), None)
    reference = next((run for run in stages["3 starting network"]["runs"] if run["network"] == "width8" and run["result"]), None)
    if start and reference:
        difference = reference["result"]["final_validation_loss"] - start["result"]["final_validation_loss"]
        lines += [f"The width-8 start of stage 3 is a reference by the rules fixed before the runs, so the later stages do "
                  f"not use it. It ended at a validation loss of {loss(reference['result']['final_validation_loss'])}, "
                  f"{abs(difference):.3f} {'below' if difference < 0 else 'above'} the chosen start "
                  f"({loss(start['result']['final_validation_loss'])}).", ""]
    return "\n".join(lines)


def findings(stages: dict) -> str:
    """Conclusions computed from the finished runs, beyond the decisions of the stages."""
    runs = finished_growth_runs(stages)
    everything = [action for run in runs for action in applied_actions(run["result"])]
    widenings = [a["loss_change"] for a in everything if a["kind"] == WIDEN_TOKEN_VECTOR]
    others = [a["loss_change"] for a in everything if a["kind"] != WIDEN_TOKEN_VECTOR]
    lines = []
    if widenings and others:
        lines.append(f"- In the {len(runs)} finished growth runs, the generation after a widening of the token vector "
                     f"lowered the validation loss by {-max(widenings):.3f} to {-min(widenings):.3f}. The generation after "
                     f"any other action lowered it by at most {-min(others):.3f}.")
    fixed = [run["result"] for run in stages.get("2 context", {"runs": []})["runs"] if run["result"]]
    if runs and fixed:
        best = min(runs, key=lambda run: run["result"]["final_validation_loss"])
        lines.append(f"- The best growth run so far ended at a validation loss of "
                     f"{loss(best['result']['final_validation_loss'])} with {number(best['result']['parameters'])} "
                     f"parameters after {best['planned_epochs']} epochs. The fixed networks of stage 2, with about "
                     f"{round(fixed[0]['parameters'], -4):,} parameters, reached "
                     f"{span(sorted(r['final_validation_loss'] for r in fixed), '.3f')} in 30 epochs. "
                     f"The size goal allows 500,000 parameters.")
    return "\n".join(lines)


# ---------------------------------------------------------------- report

STAGE_TEXT = {
    "1 optimizer and learning rate":
        "The first stage finds the two most important training settings: the optimizer and its learning rate. To "
        "do that quickly it trains a fixed network that does not grow, for 30 epochs (17 minutes a run). The "
        "network is an example structure based on the LFM2 model, with six convolution blocks at width 64 and "
        "378,816 parameters; it does not come from another experiment. Six settings are compared: SGD with "
        "momentum 0.9 at learning rates 0.1, 0.3 and 1.0, and AdamW at 0.001, 0.003 and 0.01. The one with the "
        "lowest validation loss wins and is used by every later stage. The structure is below (Figure 1a), then "
        "the results.",
    "2 context":
        "This stage compares four architectures. It asks how much a language model of this size gains when it can "
        "see more of the earlier tokens. Nothing grows yet: like stage 1, each architecture is a fixed network "
        "of about 380,000 parameters (width 64, six blocks, built as in stage 1) that trains for 30 epochs with the winner of "
        "stage 1. None of them is a grown network, and none of them is used as a starting network: the starting "
        "network of a growth run has about 8,000 parameters and is chosen in stage 3.\n\n"
        "Every block has two steps: a mixing step, the only part that reads earlier tokens, and a feed-forward step "
        "that works on each position alone. The four architectures differ only in the mixing steps. Figure 2a shows "
        "the three kinds of block they are made of:\n\n"
        "1. **Convolutions, kernel 3.** Each of the six convolutions reads the current token and 2 tokens back, so "
        "the whole network sees 13 tokens. This is the network of stage 1, and the kind of block Experiment 017 "
        "grew.\n"
        "2. **Convolutions, kernel 7.** Each convolution reads 6 tokens back, so the network sees 37 tokens.\n"
        "3. **Attention in the last two blocks.** Blocks 5 and 6 use causal attention in place of the convolution: "
        "every position reads all earlier positions, so the network sees the whole window of 256 tokens.\n"
        "4. **Attention in the last two blocks, with learned positions.** The same, and a learned vector for each "
        "position of the window is added to the token embedding, so attention can tell how far back a token is.\n\n"
        "Why it matters for growth: the search has an action that widens a convolution's kernel, but no action "
        "that adds attention. A grown network has attention only when its starting network has it. So an attention "
        "start runs in stage 3 only when attention is better here than the best convolution-only network by 0.03 "
        "or more, and learned positions are kept only when they lower the validation loss by 0.02 or more.\n\n"
        "The whole networks, drawn the same way: "
        + ", ".join(f"[{NETWORKS[network]}](/assets/experiments/018-stage2-network-{network}.png)"
                    for network in ("six_blocks_kernel3", "six_blocks_kernel7", "six_blocks_attention",
                                    "six_blocks_attention_positions")) + ".",
    "3 starting network":
        "Growth runs of 100 epochs (generations of 10 epochs, a 5-minute search after each): a width-4 start with one "
        "convolution block (8,328 parameters), the same with one attention step when stage 2 allowed it, and the "
        "width-8 start of Experiment 017 as a reference. The attention start replaces the plain one only when its "
        "validation loss is lower by 0.02 or more. The width-8 start is not a candidate: the later stages start "
        "from width 4 whatever it reaches.",
    "4 learning rate over the run":
        "The winner of stage 3 again, with a constant learning rate while the network grows and then one final "
        "training on a cosine without growth (the last fifth of the epochs), against the one cosine over all epochs "
        "of stage 3. The new schedule wins only when its validation loss is lower by 0.02 or more.",
    "5 parameter weight in the search score":
        "The weight of the parameter count in the search's score: 0 (the earlier stages), 0.1 and 0.5. The winner is "
        "the smallest network within 0.02 of the best validation loss, among the runs that end with at most 500,000 "
        "parameters. A run starts only when the time left covers it and both final runs.",
    "6 final":
        "The chosen setting for 550 epochs on seeds 1 and 2 (100 epochs when the time left does not cover that).",
}


# A drawing of what a stage compares, shown before its results: stage -> (image, caption).
DIAGRAMS = {
    "1 optimizer and learning rate": (
        "018-stage1-fixed-network-block.png",
        "The fixed network of stage 1, drawn by growingnn's graph drawer with one of its six blocks (the input at "
        "the top). The real network repeats the part from `norms.0` to the second `add` six times between `embed` "
        "and `final_norm`; the [whole network](/assets/experiments/018-stage2-network-six_blocks_kernel3.png) is a "
        "very tall image. Blue: the layers of the convolution step. The boxes are explained in the legend under "
        "Figure 2a."),
    "2 context": ("018-stage2-architectures.png",
                  "The three kinds of block the four architectures are made of, drawn by growingnn's graph drawer "
                  "from the networks of the experiment script, each as a network with that one block (the input at "
                  "the top). Colored: the layers of the mixing step, blue for a convolution with kernel 3, orange "
                  "for kernel 7, green for causal attention; yellow is the learned position. White: the "
                  "feed-forward step, norms, embedding and output layer, the same in all four. Architectures 1 and 2 "
                  "have six blocks of their kind; 3 and 4 have four blocks of the first kind and then two attention "
                  "blocks; only 4 has the learned positions. Drawn by "
                  "`documentation/website/scripts/generate_experiment_018_architectures.py`."),
}

# How to read a stage's drawing, shown right under it.
LEGENDS = {
    "2 context": """**How to read Figure 2a.** In the image-classifier graphs of the earlier experiments a box was a convolution or a dense layer. Here most boxes are still dense layers: every name that ends in `_proj` is a linear layer without bias, and `weight (128, 64)` means it maps 64 values to 128. The new part is how they are grouped. The network is a chain of steps, numbered through: `steps.0` is the mixing step of block 1, `steps.1` its feed-forward step, `steps.2` the mixing step of block 2, and so on. A "module" box is a layer with weights, a "function" box is an operation without weights.

| Box | What it is |
| --- | --- |
| `embed` | Token embedding: turns each of the 1,024 tokens into a vector of 64 values. |
| `position_embed` (yellow) | Learned positions: one vector for each of the 256 places in the window, added to the token's vector. Only architecture 4 has it. |
| `norms.N`, `final_norm` | A norm (RMSNorm) before step N and before the output layer. |
| `add` | Residual sum: the step's result is added to what went into the step. The long arrow around each step is that input. |
| `lm_head` | Output layer: turns the 64 values into a score for each of the 1,024 tokens. |
| **Convolution mixing step** (blue, orange) | The gated short convolution of LFM2: `out_proj(c_proj(x) × conv(b_proj(x) × h_proj(x)))`. |
| `b_proj`, `h_proj` | Two linear layers of the input; their results are multiplied (`mul.Tensor`), which is a gate on what goes into the convolution. |
| `conv` | The convolution over the token sequence. `weight (64, 1, 3)`: 64 channels, each with its own kernel of 3, so it reads the current token and 2 before it (kernel 7: 6 before it). This is the only box of the step that reads earlier tokens. |
| `c_proj` | A third linear layer of the input; it is multiplied with the convolution's result, a gate on what comes out. |
| `out_proj` | The linear layer that writes the step's result back. |
| `transpose`, `slice.Tensor`, `sym_size.int` | Bookkeeping without weights: `transpose` turns the data the way the convolution expects and back; `slice` cuts off the extra outputs so no token reads a later token; `sym_size` gives `slice` the window length. |
| **Attention mixing step** (green) | Causal self-attention with one head. |
| `q_proj`, `k_proj`, `v_proj` | Query, key and value: three linear layers of the input. |
| `scaled_dot_product_attention` | Every position reads all earlier positions of the window, weighted by how well its query matches their keys. |
| **Feed-forward step** (white, `steps.1`) | SwiGLU: `out_proj(silu(gate_proj(x)) × up_proj(x))`. It works on each position alone. |
| `gate_proj`, `up_proj` | Two linear layers from 64 to 128 values; `silu` is the activation on the gate, `mul.Tensor` multiplies the two. |

> [!CAPTION] Legend of Figure 2a.""",
}

# What a stage's decision changes in the stages after it, where the decision line does not say it.
USED_NEXT = {
    "2 context":
        "Stage 2 does not choose a network for the later stages; none of these four networks is trained again. "
        "Two things go on to stage 3: whether it also tries a starting network with one attention step, and whether "
        "that start has learned positions. The kernel is not carried on, although kernel 7 beat kernel 3: every "
        "starting network keeps kernel 3, because the search can widen a kernel itself. The losses in Table 2 are "
        "also the reference for the grown networks: what a plain fixed network of about the goal size reaches in "
        "30 epochs.",
}


def stage_section(number_in_report: int, stage: str, data: dict, chart: str | None, caption: str) -> str:
    runs = data["runs"]
    title = stage.split(" ", 1)[1]
    lines = [f"### Stage {stage.split(' ', 1)[0]}: {title}", "", STAGE_TEXT[stage], ""]
    if not any(run["epochs_data"] or run["result"] for run in runs) and not data["skipped"]:
        return "\n".join(lines + ["Pending: no run of this stage has started yet.", ""])
    done = sum(bool(run["result"]) for run in runs)
    if data["decision"] is None:
        lines += [f"Partial: {done} of {len(runs)} started runs of this stage have finished; "
                  f"the stage has no decision yet.", ""]
    diagram = DIAGRAMS.get(stage)
    if diagram:
        lines += [f"![Architectures of stage {stage}](/assets/experiments/{diagram[0]})", "",
                  f"> [!CAPTION] Figure {number_in_report}a. {diagram[1]}", ""]
        if stage in LEGENDS:
            lines += [LEGENDS[stage], ""]
    if chart:
        lines += [f"![Stage {stage}](/assets/experiments/{chart})", "",
                  f"> [!CAPTION] Figure {number_in_report}{'b' if diagram else ''}. {caption}", ""]
    grows = any(run["grows"] for run in runs)
    lines += [(table_growth if grows else table_fixed)(stage, runs), "",
              f"> [!CAPTION] Table {number_in_report}. Stage {stage}, seed 1 unless a seed is named. "
              + ("" if grows else "Bold: the lowest validation loss. ")
              + "\"Per paper token\" is the test loss times 1.322, comparable with the TinyStories paper.", ""]
    if grows and chosen_actions(runs, stage):
        lines += [chosen_actions(runs, stage), ""]
    for skipped in data["skipped"]:
        lines += [f"Skipped: `{skipped['run']}` ({skipped['reason']}).", ""]
    if data["decision"]:
        lines += [f"**Decision:** {data['decision']}.", ""]
        if stage in USED_NEXT:
            lines += [f"**What it means for the next stages:** {USED_NEXT[stage]}", ""]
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
    return (f"\n- The winning learning rate ({best['learning_rate']}) is the {side} one tested for "
            f"{OPTIMIZERS[best['optimizer']]}, so a {'higher' if side == 'highest' else 'lower'} rate may be better still.")


def report(data: dict, charts: dict[str, str | None]) -> str:
    stages = data["stages"]
    complete = data["status"] == "complete"
    running_stage = next((stage for stage, s in stages.items() if s["decision"] is None), None)
    partial = "" if complete else (
        f"\nPartial: {data.get('done', 0)} of {data.get('total', '?')} runs finished, stage "
        f"{running_stage.split(' ', 1)[0] if running_stage else '?'} of {len(stages)} is running "
        f"(`{data.get('running')}`), updated {data.get('updated_at', '—')}. "
        f"{data.get('budget_hours_left', '—')} of the 72 training hours are left.\n")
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
        "6 final": "The final setting on each seed. Top: next-token loss, training (bold) and validation (dotted). "
                   "Bottom: parameters on a log scale. Gray lines are generation boundaries (10 epochs per generation).",
    }
    sections = "\n".join(stage_section(index, stage, stages[stage], charts.get(stage), captions[stage])
                         for index, stage in enumerate(stages, start=1))
    decided = "\n".join(f"- Stage {stage.split(' ', 1)[0]} ({stage.split(' ', 1)[1]}): {s['decision']}."
                        for stage, s in stages.items() if s["decision"])
    if complete and data.get("mean_final_test_loss") is not None:
        spread = (f" (standard deviation {data['stdev_final_test_loss']:.3f})"
                  if data.get("stdev_final_test_loss") is not None else "")
        decided += (f"\n- The final setting ends at a mean test loss of {data['mean_final_test_loss']:.3f}{spread}, "
                    f"{data['mean_final_test_loss'] * 1.322:.3f} per paper token; the goal of at most 500,000 parameters "
                    f"is {'met' if data.get('final_within_parameter_goal') else 'missed'}. Experiment 017's grown models "
                    f"ended at 2.51 and 2.77.")
    conclusions = "\n".join(part for part in (decided or "- No stage has a decision yet.", findings(stages)) if part)
    if not complete:
        conclusions += "\n- The experiment is still running: these are the decisions so far, not final conclusions."
    return f"""# Experiment 018: training settings for growing a TinyStories language model
{partial}
## Introduction

In Experiment 017 the grown language models stayed at a test loss of 2.51 and 2.77. Its runs point at the settings around the algorithm: the network saw only three tokens and no action could widen that, one cosine over the whole run left the late growth with almost no learning rate, the search took two thirds of the time, and SGD was the only optimizer.

**Research question:** which training settings let growingnn grow a TinyStories language model from 8,328 parameters into a good one of at most 500,000 parameters?

The experiment tests the settings one at a time, in six stages. Each stage changes one setting and its winner is used by every later stage. The rules for choosing a winner were fixed before any run.

## Setup

| Fixed in every run | Value |
| --- | --- |
| Data | all of TinyStories; the validation split's stories split in half into validation and test |
| Tokenizer | byte-level BPE, 1,024 tokens; 1.322 of our tokens for one token of the TinyStories paper |
| Training | windows of 256 tokens, 100,000 new windows per epoch, batch 128, gradient clipping at 1, no weight decay |
| Growth | generations of 10 epochs; growth actions only (no shrinking, no dropout) |
| Search | Monte Carlo, 5 minutes, each candidate scored by its next-token validation loss after 2 epochs on 5,000 training windows |
| Size goal | at most 500,000 parameters, checked at the end; nothing limits the search to it |
| Time | 72 hours of training for the whole experiment |

> [!CAPTION] Table 0. Settings that no stage changes.

Tested, one per stage: the optimizer and learning rate, how many earlier tokens the network sees, the starting network, the learning rate over the run, and the weight of the parameter count in the search's score. Stages 1 to 5 run one seed; the final setting runs two.

Script: `{SCRIPT}` (it uses only `import growingnn as gnn`). Results: `{RUNS_RELATIVE}` (`summary.json`, and `run.json` with the board in each run's folder).

## Results

{sections}
{actions_section(stages, len(stages) + 1)}
## Limitations

- Stages 1 to 5 run one seed, so a difference near the 0.02 that the rules ask for can be seed noise.
- Stages 1 and 2 measure a fixed network of about 380,000 parameters for 30 epochs. Their winners are then used on a network that starts at 8,328 parameters and grows; the experiment does not test whether the same optimizer and learning rate are best there.
- Each stage keeps the winners of the earlier stages, so combinations of settings that lost alone are never tested together.
- The loss is comparable with the TinyStories paper only through the measured factor of 1.322 tokens.{edge_of_grid(stages.get("1 optimizer and learning rate", {"runs": [], "decision": None}))}{"" if complete else chr(10) + "- The experiment is still running; later stages are missing."}

## Conclusions

{conclusions}

## Next experiments

- The growth stages on more seeds: each of stages 3 to 5 ran one seed.
- The later stages from the width-8 start, which is only a reference here.
- An experiment on the search itself: what stops it from widening the token vector again after the first generations (its score, its time, the candidates it chooses from).
"""


def main() -> None:
    data = experiment()
    stages = data["stages"]
    charts: dict[str, str | None] = {}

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

    REPORT.write_text(report(data, charts), encoding="utf-8")
    snapshot = {key: value for key, value in data.items() if key not in ("stages", "runs")}
    snapshot["stages"] = {stage: {"decision": s["decision"], "skipped": s["skipped"],
                                  "runs": [{"name": run["name"], "epochs_trained": len(run["epochs_data"]),
                                            "result": {k: v for k, v in (run["result"] or {}).items() if k != "generations"}
                                            or None} for run in s["runs"]]}
                          for stage, s in stages.items()}
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
