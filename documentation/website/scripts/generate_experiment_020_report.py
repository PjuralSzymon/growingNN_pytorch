"""Build the Experiment 020 report: growing a small language model along fixed lists of actions.

Script exp024 grew the network along seven hand-made lists of actions (no search) and trained the
end network of five of them from scratch; two short checks looked at why some lists do not learn.
Their scripts are gone, because they tested AddNeurons as it was before its ratio 2.0 was fixed; the
report reads their recorded results (widening_check.json and copied_step_check.json).

    pipenv run python documentation/website/scripts/generate_experiment_020_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-020-tinystories-fixed-action-lists.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-020-tinystories-fixed-action-lists.json"
RUNS = ROOT / "experiments/output/llm/runs/exp024_tinystories_fixed_action_lists"
TRAINING_CHART = "020-grown-training.png"
FINAL_CHART = "020-final-loss.png"
GRADUAL_CHART = "020-gradual-widening-from-scratch.png"

EPOCHS_PER_GENERATION = 10
GENERATIONS = 10
SEEDS = (1, 2)
START_WIDTH = 4

# list key -> its name in the report, the best list first
LISTS = {
    "token_vector_x1.5": "Gradual widening",
    "token_vector_x2": "Doubling",
    "then_wider_attention": "Doubling + wide attention",
    "then_more_attention_steps": "Doubling + attention copies",
    "then_more_convolution_steps": "Doubling + convolution copies",
    "four_widenings": "Short doubling",
    "four_widenings_convolution_start": "Short doubling, no attention",
}
GRADUAL = "token_vector_x1.5"
CONTROLS = ("four_widenings", "four_widenings_convolution_start")
FROM_SCRATCH = tuple(key for key in LISTS if key not in CONTROLS)  # their end network was also trained from scratch

# action kind -> its name in the report, in the order of the table
ACTION_KINDS = {
    "widen_by_half": "**Widen the token vector by half**",
    "first_copy": "Copy a step, the first time",
    "second_copy": "Copy a step, the second time",
    "double": "Double the token vector",
    "double_attention": "Double the inside of the attention step",
    "none": "No action, only training (the two controls)",
}

# Same palette as the other reports (checked with the dataviz validator); the numbers are also in tables.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6a4ce2")
INK, MUTED, GRID, LINE = "#0b0b0b", "#6b6a66", "#e4e3df", "#cccccc"
LIST_COLOR = {"token_vector_x1.5": SERIES[1], "token_vector_x2": SERIES[0], "then_wider_attention": SERIES[2],
              "then_more_attention_steps": SERIES[3], "then_more_convolution_steps": SERIES[4],
              "four_widenings": MUTED, "four_widenings_convolution_start": MUTED}
LIST_LINE = {"four_widenings": "--", "four_widenings_convolution_start": ":"}  # the others are solid
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "font.size": 9, "legend.frameon": False,
})


# ---------------------------------------------------------------- reading run files

def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_name(key: str, seed: int, from_scratch: bool = False) -> str:
    return f"{key}{'_from_scratch' if from_scratch else ''}_seed{seed}"


def runs_of(summary: dict, key: str, from_scratch: bool = False) -> list[dict]:
    """The runs of one list, in seed order."""
    return [summary["runs"][run_name(key, seed, from_scratch)] for seed in SEEDS]


def history(key: str, seed: int, from_scratch: bool = False) -> dict:
    return read_json(RUNS / run_name(key, seed, from_scratch) / "history.json")


def mean_loss(runs: list[dict]) -> float:
    return sum(run["final_validation_loss"] for run in runs) / len(runs)


def thousands(number: int) -> str:
    return f"{number:,}"


def span(values, digits: int = 3, sign: bool = False) -> str:
    """"lowest to highest", or the one number when both print the same."""
    ends = [format(value, f"{'+' if sign else ''}.{digits}f") for value in (min(values), max(values))]
    return ends[0] if ends[0] == ends[1] else " to ".join(ends)


# ---------------------------------------------------------------- actions

def is_token_vector(action: list) -> bool:
    return action[:2] == ["AddNeurons", "steps.0.out_proj"]


def changes_along(actions: list[list]) -> list[str]:
    """What each action of a list changes, in words: the width of the token vector before and after it,
    the same for the inside of the attention step, or the step that is copied."""
    token_vector = attention = START_WIDTH
    changes = []
    for action in actions:
        if is_token_vector(action):
            wider = int(token_vector * action[-1])
            changes.append(f"{token_vector}\N{NO-BREAK SPACE}→\N{NO-BREAK SPACE}{wider}")
            token_vector = wider
        elif action[0] == "AddNeurons":
            wider = int(attention * action[-1])
            changes.append(f"attention {attention}\N{NO-BREAK SPACE}→\N{NO-BREAK SPACE}{wider}")
            attention = wider
        else:
            changes.append("copy attention" if action[2] == "add_2" else "copy convolution")
    return changes


def action_kind(generations: list[dict], index: int) -> str:
    """The key in ACTION_KINDS of what happened after generation *index*."""
    action = generations[index]["action"]
    if not action:
        return "none"
    if is_token_vector(action):
        return "double" if action[-1] == 2 else "widen_by_half"
    if action[0] == "AddNeurons":
        return "double_attention"
    return "second_copy" if (generations[index - 1]["action"] or [None])[0] == action[0] else "first_copy"


def loss_changes_by_action(summary: dict) -> dict[str, dict]:
    """For each kind of action, over both seeds: the change of the validation loss from before the action
    to the end of the next generation, and the parameters it added. Lists that begin with the same actions
    are the same run up to there, so a shared action counts once. "none" is the two controls in the
    generations in which the other lists got their fifth and sixth action."""
    found = {kind: {} for kind in ACTION_KINDS}
    for key in LISTS:
        for run in runs_of(summary, key):
            rows = run["generations"]
            for index in range(6):  # the generations after which an action is applied
                row, following = rows[index], rows[index + 1]
                if row["action"]:
                    same_action = (run["seed"], row["validation_loss"], following["validation_loss"])
                    found[action_kind(rows, index)][same_action] = (
                        following["validation_loss"] - row["validation_loss"], row["parameters_after_action"] - row["parameters"])
                elif key in CONTROLS:
                    found["none"][(run["name"], index)] = (following["validation_loss"] - row["validation_loss"], 0)
    return {kind: {"changes": [change for change, _ in seen.values()], "added": [added for _, added in seen.values()]}
            for kind, seen in found.items()}


# ---------------------------------------------------------------- charts

def save(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def mark_generations(axes) -> None:
    total = EPOCHS_PER_GENERATION * GENERATIONS
    for axis in axes:
        axis.set_xlim(0, total)
        axis.xaxis.set_major_locator(MultipleLocator(EPOCHS_PER_GENERATION))
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=.5)
        for boundary in range(EPOCHS_PER_GENERATION, total, EPOCHS_PER_GENERATION):
            axis.axvline(boundary + .5, color=LINE, lw=.8, zorder=0)
    top = axes[0].secondary_xaxis("top")
    top.set_xticks([EPOCHS_PER_GENERATION * (g + .5) for g in range(GENERATIONS)], [str(g) for g in range(GENERATIONS)])
    top.tick_params(length=0, labelsize=7, colors=MUTED)
    top.set_xlabel("Generation", fontsize=8, color=MUTED)


def chart_training(summary: dict, seed: int = 1) -> None:
    """Validation loss and parameters per epoch of every grown run of one seed, Gradual widening on top."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.2, 6.4), sharex=True, height_ratios=(3.4, 1.4))
    for key, name in LISTS.items():
        run = history(key, seed)
        epochs = range(1, len(run["validation_loss"]) + 1)
        best = key == GRADUAL
        style = {"color": LIST_COLOR[key], "ls": LIST_LINE.get(key, "-"), "lw": 2.8 if best else 1.6, "zorder": 4 if best else 2}
        top.plot(epochs, run["validation_loss"], label=name, **style)
        bottom.plot(epochs, run["parameters"], drawstyle="steps-mid", **style)
    top.set_ylabel("Validation loss (lower is better)")
    bottom.set_ylabel("Parameters")
    bottom.set_yscale("log")
    bottom.yaxis.set_major_formatter(FuncFormatter(lambda value, _: thousands(int(value))))
    bottom.set_xlabel(f"Epoch ({EPOCHS_PER_GENERATION} per generation)")
    mark_generations([top, bottom])
    losses = history(GRADUAL, seed)["validation_loss"]
    for index, change in enumerate(changes_along(runs_of(summary, GRADUAL)[0]["actions"])):
        boundary = EPOCHS_PER_GENERATION * (index + 1)  # each widening is written under the generation it starts
        top.annotate(change, (boundary + 1.2, losses[boundary + EPOCHS_PER_GENERATION - 1] - .05), ha="left", va="top", fontsize=8, color=INK)
    for text, height in (("the four doubling lists that never copy a step", 4.22), ("the two lists that copy a step", 3.76),
                         ("Gradual widening", 3.02)):
        top.annotate(text, (99, height), ha="right", va="bottom", fontsize=8, color=INK)
    top.annotate("first copied step", (50.5, 4.0), xytext=(47.5, 3.9), ha="right", va="center", fontsize=8, color=INK,
                 arrowprops={"arrowstyle": "-", "color": MUTED, "lw": .8})
    top.set_ylim(2.8, 4.35)
    fig.legend(*top.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .04), ncol=3, fontsize=8)
    save(fig, TRAINING_CHART)


def chart_final_loss(summary: dict) -> None:
    """One row per list: the validation loss after the last epoch, a filled dot per seed for the grown
    network and a hollow one for the same network from scratch."""
    fig, axis = plt.subplots(figsize=(8.2, 3.4))
    for row, key in enumerate(FROM_SCRATCH):
        grown, scratch = runs_of(summary, key), runs_of(summary, key, from_scratch=True)
        for runs, filled in ((grown, True), (scratch, False)):
            values = [run["final_validation_loss"] for run in runs]
            axis.scatter(values, [row] * len(values), s=52, color=LIST_COLOR[key] if filled else "white",
                         edgecolor="white" if filled else LIST_COLOR[key], linewidth=1 if filled else 1.8, zorder=3)
            axis.annotate(f"{mean_loss(runs):.2f}", (max(values) if filled else min(values), row),
                          xytext=(8 if filled else -8, 0), textcoords="offset points",
                          ha="left" if filled else "right", va="center", fontsize=8, color=INK)
        ends = (mean_loss(scratch), mean_loss(grown))
        axis.plot(ends, (row, row), color=LINE, lw=1.4, zorder=1)
        axis.annotate(f"{ends[1] - ends[0]:.2f} worse", (sum(ends) / 2, row), xytext=(0, 7),
                      textcoords="offset points", ha="center", va="bottom", fontsize=8, color=MUTED)
    axis.set_yticks(range(len(FROM_SCRATCH)), [
        f"{LISTS[key]}\n{thousands(runs_of(summary, key)[0]['parameters'])} parameters" for key in FROM_SCRATCH], fontsize=8, color=INK)
    axis.set_ylim(len(FROM_SCRATCH) - .5, -.6)
    axis.set_xlim(2.4, 4.45)
    axis.set_xlabel("Validation loss after the last epoch (lower is better)")
    axis.grid(True, axis="x", alpha=.5)
    axis.tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], marker="o", ls="", markersize=7, color=MUTED),
               plt.Line2D([], [], marker="o", ls="", markersize=7, color="white", markeredgecolor=MUTED, markeredgewidth=1.8)]
    axis.legend(handles, ["grown along the list", "the same network trained from scratch"], loc="upper center",
                bbox_to_anchor=(.5, -.17), ncol=2, fontsize=8)
    save(fig, FINAL_CHART)


def chart_gradual_widening_from_scratch(seed: int = 1) -> None:
    """Gradual widening against its end network trained from scratch, epoch by epoch."""
    grown, scratch = history(GRADUAL, seed), history(GRADUAL, seed, from_scratch=True)
    fig, axis = plt.subplots(figsize=(8.2, 3.4))
    for run, line in ((grown, "-"), (scratch, "--")):
        losses = run["validation_loss"]
        axis.plot(range(1, len(losses) + 1), losses, color=LIST_COLOR[GRADUAL], ls=line, lw=2)
        axis.annotate(f"{losses[-1]:.2f}", (len(losses), losses[-1]), xytext=(6, 0), textcoords="offset points",
                      va="center", fontsize=8, color=INK, annotation_clip=False)
    axis.annotate("grown: gets wider after\neach of the first 6 generations", (31, 3.62), fontsize=8, color=INK, va="bottom")
    axis.annotate("from scratch: full size from the first epoch", (31, 2.86), fontsize=8, color=INK, va="top")
    axis.set_ylabel("Validation loss")
    axis.set_xlabel(f"Epoch ({EPOCHS_PER_GENERATION} per generation)")
    axis.set_ylim(2.7, 4.35)
    mark_generations([axis])
    save(fig, GRADUAL_CHART)


# ---------------------------------------------------------------- tables

def lists_table(summary: dict) -> str:
    rows = ["| List | Gen. 0 | Gen. 1 | Gen. 2 | Gen. 3 | Gen. 4 | Gen. 5 | Final size |",
            "| --- | --- | --- | --- | --- | --- | --- | ---: |"]
    for key, name in LISTS.items():
        run = runs_of(summary, key)[0]
        changes = changes_along(run["actions"])
        cells = " | ".join(changes + ["—"] * (6 - len(changes)))
        rows.append(f"| **{name}** | {cells} | {thousands(run['parameters'])} |")
    return "\n".join(rows)


def actions_table(changes: dict[str, dict]) -> str:
    rows = ["| Action | Times applied | Parameters added | Change of the validation loss after it |", "| --- | ---: | ---: | ---: |"]
    for kind, name in ACTION_KINDS.items():
        values, added = changes[kind]["changes"], changes[kind]["added"]
        parameters = " to ".join(dict.fromkeys(thousands(number) for number in (min(added), max(added))))
        rows.append(f"| {name} | {len(values)} | {parameters} | {span(values, sign=True)} |")
    return "\n".join(rows)


def gradual_widening_table(summary: dict, seed: int = 1) -> str:
    """Each widening of Gradual widening: the loss right before it, right after it, and one and ten epochs later."""
    run = summary["runs"][run_name(GRADUAL, seed)]
    rows = ["| After generation | Token vector | Parameters | Loss before the widening | Right after it | 1 epoch later | 10 epochs later |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |"]
    losses = history(GRADUAL, seed)["validation_loss"]
    for index, change in enumerate(changes_along(run["actions"])):
        row = run["generations"][index]
        first_epoch = EPOCHS_PER_GENERATION * (index + 1)  # the next generation's first epoch, counted from 0
        rows.append(f"| {index} | {change} | {thousands(row['parameters'])} → {thousands(row['parameters_after_action'])} "
                    f"| {row['validation_loss_before_action']:.3f} | {row['validation_loss_after_action']:.3f} "
                    f"| {losses[first_epoch]:.3f} | {losses[first_epoch + EPOCHS_PER_GENERATION - 1]:.3f} |")
    return "\n".join(rows)


def checks_table(widening: dict, copying: dict) -> str:
    rows = ["| Change to the network | Values in the token vector | Values that really differ | Loss before | 3 epochs after |",
            "| --- | ---: | ---: | ---: | ---: |"]
    names = {"x1.5": "widened by half", "x2": "doubled", "x2_with_noise": "doubled, then a little random noise on the token embedding"}
    for key, name in names.items():
        arm = widening["arms"][key]
        rows.append(f"| {name} | {arm['width_before']} → {arm['width_after']} | {arm['directions_before']} → {arm['directions_after_training']} "
                    f"| {arm['validation_loss_before'][-1]:.2f} | {arm['validation_loss_after'][-1]:.2f} |")

    def change_row(name: str, width: str, before: dict, after: dict) -> str:
        return (f"| {name} | {width} | {before['directions']} → {after['directions']} "
                f"| {before['validation_loss'][-1]:.2f} | {after['validation_loss'][-1]:.2f} |")

    arms = copying["arms"]  # both arms are the same run until the step is copied
    start, doubled = arms["attention_step"]["rows"][:2]
    rows.append(change_row("doubled four times", f"{START_WIDTH} → {arms['attention_step']['width']}", start, doubled))
    for key, step in {"attention_step": "attention step", "convolution_step": "convolution step"}.items():
        doubled, first, second = arms[key]["rows"][1:]
        rows.append(change_row(f"doubled four times, then the {step} copied", "64", doubled, first))
        rows.append(change_row(f"the {step} copied a second time", "64", first, second))
    return "\n".join(rows)


# ---------------------------------------------------------------- the page

def check_claims(summary: dict, changes: dict[str, dict], widening: dict, copying: dict) -> None:
    """Statements of the text that are written by hand; an error when the results do not support one."""
    widenings = changes["widen_by_half"]["changes"]
    assert len(widenings) == 12 and max(widenings) < -.1, "every widening by half lowers the loss clearly"
    assert min(changes["double"]["changes"]) > -.03, "doubling brings nothing"
    for seed in SEEDS:
        losses = history(GRADUAL, seed)["validation_loss"]
        assert all(losses[epoch] < losses[epoch - 1] for epoch in range(10, 70, 10)), "one epoch wins a setback back"
    for arm in copying["arms"].values():
        assert [row["directions"] for row in arm["rows"]] == [4, 4, 8, 8], "only the first copy makes values differ"
        for row in arm["rows"][2:]:  # of the 16 equal copies of a value, a copied step reads the same two
            assert row["units_read"] == [16 * value + copy for value in range(START_WIDTH) for copy in (7, 8)]
    assert widening["arms"]["x2"]["directions_after_training"] == 4
    copies = [format(mean_loss(runs_of(summary, f"then_more_{step}_steps", True)), ".2f") for step in ("attention", "convolution")]
    assert copies[0] == copies[1], "more attention steps and more convolution steps end at the same loss from scratch"
    for key in FROM_SCRATCH:
        grown, scratch = runs_of(summary, key), runs_of(summary, key, from_scratch=True)
        assert min(r["final_validation_loss"] for r in grown) > max(r["final_validation_loss"] for r in scratch), key


def epochs_to_pass_the_grown_network(seed: int) -> int:
    """How many epochs Gradual widening' end network needs from scratch to get below the grown network's last loss."""
    end = history(GRADUAL, seed)["validation_loss"][-1]
    return next(epoch for epoch, loss in enumerate(history(GRADUAL, seed, from_scratch=True)["validation_loss"], 1) if loss < end)


def report(summary: dict, widening: dict, copying: dict) -> str:
    def loss(key: str, from_scratch: bool = False) -> str:
        return f"{mean_loss(runs_of(summary, key, from_scratch)):.2f}"

    def parameters(key: str) -> str:
        return thousands(runs_of(summary, key)[0]["parameters"])

    changes = loss_changes_by_action(summary)
    by_half, first_copy, second_copy, double, no_action = (
        changes[kind]["changes"] for kind in ("widen_by_half", "first_copy", "second_copy", "double", "none"))
    gradual = runs_of(summary, GRADUAL)
    start_loss = sum(run["generations"][0]["validation_loss"] for run in gradual) / len(gradual)
    setbacks = [row["validation_loss_after_action"] for run in gradual for row in run["generations"][1:5]]
    gaps = [mean_loss(runs_of(summary, key)) - mean_loss(runs_of(summary, key, True)) for key in FROM_SCRATCH if key != GRADUAL]
    passed = sorted(epochs_to_pass_the_grown_network(seed) for seed in SEEDS)
    minutes = [round(run["seconds"] / 60) for from_scratch in (False, True) for run in runs_of(summary, GRADUAL, from_scratch)]
    rates = [row["learning_rate"] for row in gradual[0]["generations"]]
    return f"""# Experiment 020: growing along fixed lists of actions

## Context

Which actions make a language model better while it grows? In Experiment 018 the search widened a small language model two or three times and then chose only small actions: the grown networks stayed below 30,000 parameters, at a validation loss above 3.3. This experiment does not search. The network grows along lists of actions written by hand, so we can see what each kind of action brings, also far past the size where the search stopped. The final network of each list is also trained from scratch, to see whether growing it was worth it.

> [!NOTE] Two results. Widening the token vector by half was the best action: it helped every time, and six of them in a row took the validation loss from {start_loss:.2f} to {loss(GRADUAL)}. But no grown network was as good as the same network trained from scratch: the best list ended {float(loss(GRADUAL)) - float(loss(GRADUAL, True)):.2f} behind, the others more than {int(min(gaps) * 10) / 10:.1f}.

## Setup

Every run starts from a very small network: one convolution step, one attention step with learned positions and one feed-forward step. In this network a token is described by 4 numbers, its **token vector**. Every step reads the token vector and writes back to it, so its width decides how much the network can say about a token.

The lists use four kinds of action:

- **Widen the token vector by half:** 4 values become 6.
- **Double the token vector:** 4 values become 8.
- **Double the inside of the attention step:** the attention step itself works with twice as many values, and the token vector stays as it is.
- **Copy a step:** a second attention or convolution step is added right after the first one.

A list applies one action after each of the first six generations, and then the network only trains for four more. Each list has a name, used in the whole report:

{lists_table(summary)}

> [!CAPTION] Table 1. The seven lists: what changes after each generation. "4 → 6" is the width of the token vector before and after the action; "attention 4 → 8" is the inside of the attention step. "Final size" is the number of parameters. The last two lists are controls that stop after four actions; the last one starts without an attention step.

All lists widen the token vector first, because only that adds many parameters: the embedding, the positions and the output layer get wider with it. Every list grew with two seeds, and the final networks of the first five lists were also trained from scratch with two seeds: {summary['total']} runs. Every action is one the search could have chosen at that moment.

| Setting | Value |
| --- | --- |
| Data | TinyStories, a 1,024-token tokenizer, windows of 256 tokens |
| Start | 9,420 parameters; 8,328 without the attention step |
| Training | 10 generations of 10 epochs, 100,000 new windows an epoch, batch 128, AdamW without weight decay, gradient clipping at 1 |
| Learning rate | one value for each generation, falling from {rates[0]:.4f} to {rates[-1]:.3f} along a cosine |
| From scratch | the final network of the list with new random weights: the same 100 epochs and learning rates, no actions |

> [!CAPTION] Table 2. Settings, the same for every run.

## Which action brought the most benefit?

**What we check: how the validation loss moves along every list, and how much it changes after each kind of action.**

![Validation loss and parameters of the grown networks](/assets/experiments/{TRAINING_CHART})

> [!CAPTION] Figure 1. The seven grown runs of seed 1. Top: validation loss after every epoch; the numbers under the Gradual widening line are its widenings of the token vector. Bottom: parameters on a log scale. Gray lines are generation boundaries (10 epochs per generation); an action is applied at the boundary. The four doubling lists that never copy a step lie on top of each other near 4.2.

- **Gradual widening is the best line.** After each of the first six generations it did the same thing: it widened the token vector by half, 4 → 6 → 9 → 13 → 19 → 28 → 42. A clear drop of the loss followed every time.
- **Doubling goes nowhere.** It reached {parameters('token_vector_x2')} parameters, six times more than Gradual widening, and its loss stayed near 4.2. Doubling the inside of the attention step did not help it either.
- **The two lists that copy a step have one jump.** They are stuck with the other doubling lists until the first copied step after generation 4. Then the loss falls from about 4.2 to 3.7 in one generation, and the second copied step changes almost nothing.

{actions_table(changes)}

> [!CAPTION] Table 3. Every action of the grown runs, both seeds. The change is from right before the action to the end of the next generation, so it includes 10 epochs of training. The last row is the same for the two controls after generations 4 and 5, when the other lists got their last two actions. Actions that several lists share are counted once.

**Answer: widening the token vector by half.** It lowered the loss all {len(by_half)} times, by {-max(by_half):.2f} to {-min(by_half):.2f}. The first copied step brought the largest single drop, {-max(first_copy):.2f} to {-min(first_copy):.2f}, but only once, and only because it freed a network that doubling had left stuck (explained below). The second copy brought {-max(second_copy):.2f} to {-min(second_copy):.2f}. In Experiment 018, where the networks were not stuck, a copied step brought 0.01 to 0.04 and a widening by half 0.20 to 0.29, so the order is the same there.

More parameters are not the reason: doubling adds the most of all, and the loss moved about as little as without any action ({sum(double) / len(double):+.3f} on average, against {sum(no_action) / len(no_action):+.3f}).

### What happened in Gradual widening?

**What we check: the loss around each of its six widenings.**

{gradual_widening_table(summary)}

> [!CAPTION] Table 4. The six widenings of Gradual widening, seed 1. All losses are validation losses. Seed 2 shows the same.

**Answer: every widening first hurts the network and then makes it better than before.** To make 6 values out of 4, the action mixes neighboring values. The mix is not exactly the old network, so the loss jumps up: after the second to fifth widening it was back at {min(setbacks):.2f} to {max(setbacks):.2f}, about where the start network was. But the new values all differ from each other, so each can learn something of its own. One epoch was enough to get below the loss from before the widening, every time and in both seeds. The gain gets smaller on the way: the first widening lowered the loss by {losses_gain(gradual, 0)}, the sixth by {losses_gain(gradual, 5)}. The network gets wider and the learning rate falls at the same time, so we cannot say which of the two causes it.

## Is a grown network as good as the same network trained from scratch?

Every final network was trained in two ways. Both end with exactly the same layers and sizes, after the same 100 epochs:

- **Grown:** starts with 9,420 parameters, gets its actions one by one, and has its final size only after generation 5.
- **From scratch:** has the final size from the first epoch, starts with new random weights, and gets no actions.

**What we check: the validation loss after the last epoch.**

![Validation loss after the last epoch, grown and from scratch](/assets/experiments/{FINAL_CHART})

> [!CAPTION] Figure 2. Validation loss after epoch 100: grown along the list (filled) and the same network trained from scratch (hollow). One dot per seed; the seeds differ by at most 0.02, so most pairs look like one dot. The numbers are means of the two seeds. The two controls were not trained from scratch.

**Answer: no, for every list.** Two different things are behind it.

**The doubling lists ended {min(gaps):.1f} to {max(gaps):.1f} behind, because doubling left them stuck.** The networks themselves are good: from scratch they reach {loss('then_wider_attention', True)} to {loss('token_vector_x2', True)}. So this gap is about how the doubling action sets its new weights, not about the structure it builds.

**Gradual widening learned all the way and still ended {float(loss(GRADUAL)) - float(loss(GRADUAL, True)):.2f} behind.** This is the comparison that matters most, because here growing worked:

![Gradual widening, grown and from scratch](/assets/experiments/{GRADUAL_CHART})

> [!CAPTION] Figure 3. Gradual widening, seed 1: validation loss after every epoch of the grown network (solid) and of its final network trained from scratch (dashed). Gray lines are generation boundaries (10 epochs per generation).

The network from scratch was better after {passed[0]} epochs (seed 1) and {passed[1]} epochs (seed 2) than the grown one after all 100. Growing did not save time either: both took {minutes[0]} to {max(minutes)} minutes. Why the grown network stays behind was not tested. A likely reason is that it had its final size only for the last 40 epochs, when the learning rate had already fallen from {rates[0]:.4f} to {rates[6]:.4f} and lower.

**What this means:** when the final network is already known, training it from scratch is better than growing it with these actions. What growing can still bring is finding a good network, and this experiment does not test that, because the lists were written by hand.

The networks from scratch also show which structure is worth building. With the token vector at 64 values and almost the same number of parameters, a wide attention step reached {loss('then_wider_attention', True)}, and two more attention or convolution steps {loss('then_more_attention_steps', True)}. All three beat Doubling, which put four times as many parameters into the token vector alone ({loss('token_vector_x2', True)}). So a very wide token vector is not the best place for parameters. Growing did not show this, because those grown networks were stuck.

## Why did the doubling lists get stuck?

**What we check: how many values of the token vector really differ from each other.** Two short checks repeated the actions on the start network, with 3 epochs of training before and after each change.

{checks_table(widening, copying)}

> [!CAPTION] Table 5. The short checks, seed 1, with the training settings of the experiment and a constant learning rate of 0.01. "Values that really differ": how many values of the token embedding are not a copy or a mix of the others, before the change and 3 epochs after it. The noise is 1% of the embedding's spread.

**Answer: doubling adds copies, not new values.** It makes two equal copies of every value. Equal copies get the same correction in every training step, so they stay equal: after four doublings the network has 64 values and still uses only 4. With a little noise the copies are no longer equal, and the same doubled network learns.

**This also explains the jump of the copied step.** After four doublings each value has 16 equal copies, and the new step reads only 2 of them. Those 2 begin to differ from the other 14, so the network goes from 4 different values to 8, and the loss falls. The second copied step reads the same 2 copies, so it frees nothing new.

## Summary

- **Best action: widening the token vector by half.** It helped {len(by_half)} times out of {len(by_half)} and took the validation loss from {start_loss:.2f} to {loss(GRADUAL)} (means of two seeds). The search of Experiment 018 used it only two or three times and stopped; going on was worth it.
- **Doubling the token vector was broken.** It adds parameters but no new values, and the network stops learning. These runs used the action as it was then; growingnn now makes the two copies differ, which only short runs have checked so far.
- **For copying a step and for a wider attention step, growing gave no clear answer.** The lists used them only on a stuck network. Trained from scratch, the network with the wide attention step was the best of all ({loss('then_wider_attention', True)}).
- **Growing lost to training from scratch on every list**, by {float(loss(GRADUAL)) - float(loss(GRADUAL, True)):.2f} even where it worked. With these actions, growing is not a better way to train a network we already know.
"""


def losses_gain(runs: list[dict], index: int) -> str:
    """How much the loss fell in the generation after action *index*, one number per seed."""
    return span([run["generations"][index]["validation_loss"] - run["generations"][index + 1]["validation_loss"] for run in runs], 2)


def main() -> None:
    summary = read_json(RUNS / "summary.json")
    widening, copying = read_json(RUNS / "widening_check.json"), read_json(RUNS / "copied_step_check.json")
    check_claims(summary, loss_changes_by_action(summary), widening, copying)
    chart_training(summary)
    chart_final_loss(summary)
    chart_gradual_widening_from_scratch()
    REPORT.write_text(report(summary, widening, copying), encoding="utf-8")
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    runs = {name: {key: value for key, value in run.items() if key != "gpu"} for name, run in summary["runs"].items()}
    SNAPSHOT.write_text(json.dumps({"script": "experiments/exp024_tinystories_fixed_action_lists.py",
                                    "results": RUNS.relative_to(ROOT).as_posix(),
                                    "status": summary.get("status"), "done": summary.get("done"), "total": summary.get("total"),
                                    "code_version": read_json(RUNS / "code_version.json")["commit"],
                                    "list_names": LISTS, "runs": runs,
                                    "widening_check": widening, "copied_step_check": copying}, indent=1), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
