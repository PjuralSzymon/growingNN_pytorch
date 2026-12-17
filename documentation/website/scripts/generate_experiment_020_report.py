"""Build the Experiment 020 report: growing a small language model along fixed lists of actions.

Script exp024 grew the network along seven hand-made lists of actions (no search). It ran twice: before
and after AddNeurons with ratio 2.0 was fixed to make the two copies of a neuron differ (commit
4fec4f4, the only change in growingnn/ between the two). The report is about the runs after the fix;
RUNS holds them. BEFORE_FIX is the recorded result of the first time: the same seven lists, the end
networks of five of them trained from scratch (the fix does not touch those, so they were not trained
again), and two short checks of why doubling did not work.

    pipenv run python documentation/website/scripts/generate_experiment_020_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-020-tinystories-fixed-action-lists.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-020-tinystories-fixed-action-lists.json"
BEFORE_FIX = ROOT / "documentation/website/data/experiments/experiment-020-before-doubling-fix.json"
RUNS = ROOT / "experiments/output/tinystories_2065876/exp024_tinystories_fixed_action_lists_after_fix"
# Drawn from the full history of the runs before the fix. Only their values at the end of each generation
# are kept in BEFORE_FIX, so this script does not draw it again: keep the file.
BEFORE_FIX_CHART = "020-grown-training-before-fix.png"
TRAINING_CHART = "020-grown-training.png"
DOUBLING_CHART = "020-doubling-a-neuron.png"
LATE_TRAINING_CHART = "020-grown-training-from-epoch-40.png"
FINAL_CHART = "020-final-loss.png"

EPOCHS_PER_GENERATION = 10
GENERATIONS = 10
SEEDS = (1, 2)
START_WIDTH = 4

# list key -> its name in the report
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
DOUBLING = "token_vector_x2"
WIDE_ATTENTION = "then_wider_attention"
CONTROLS = ("four_widenings", "four_widenings_convolution_start")
FROM_SCRATCH = tuple(key for key in LISTS if key not in CONTROLS)  # their end network was also trained from scratch

# action kind -> its name in the report, in the order of the table
ACTION_KINDS = {
    "double_early": "**Double the token vector**, the first four times",
    "double_late": "Double the token vector, the fifth and sixth time",
    "widen_by_half": "Widen the token vector by half",
    "double_attention": "Double the inside of the attention step",
    "copy": "Copy a step",
    "none": "No action, only training (the two controls)",
}
LATE_ACTIONS = {  # what the lists that share the first four doublings do after generations 4 and 5
    WIDE_ATTENTION: "**double the inside of the attention step, twice**",
    "then_more_attention_steps": "copy the attention step, twice",
    "then_more_convolution_steps": "copy the convolution step, twice",
    DOUBLING: "double the token vector, twice",
    "four_widenings": "nothing, only training",
}

# A small example network for the doubling (made-up numbers, no activation): two inputs, three hidden
# neurons and one output. A hidden neuron is (name, weight from x1, weight from x2, weight to the output,
# role), the role picks its color. Doubling n1 copies its incoming weights and halves its outgoing weight.
# The fix adds COPY_DIFFERENCE of the next neuron's (n2's) incoming weights to n1 and takes them from the
# copy, as ``tell_copies_apart`` does with DOUBLED_NEURONS_DIFFERENCE.
INPUTS = {"x1": 1.0, "x2": .5}
COPY_DIFFERENCE = .1
N2, N3 = ("n2", -.1, .8, 2.0, "other"), ("n3", .3, .4, -1.0, "other")
EXAMPLE_NETWORKS = (
    ("Before doubling", (("n1", .6, .4, 1.5, "doubled"), N2, N3)),
    ("×2 before the fix: n1' is an exact copy of n1",
     (("n1'", .6, .4, .75, "copy"), ("n1", .6, .4, .75, "doubled"), N2, N3)),
    ("×2 now: n1 and n1' differ a little",
     (("n1'", .6 - COPY_DIFFERENCE * N2[1], .4 - COPY_DIFFERENCE * N2[2], .75, "copy"),
      ("n1", .6 + COPY_DIFFERENCE * N2[1], .4 + COPY_DIFFERENCE * N2[2], .75, "doubled"), N2, N3)),
)
EXAMPLE_NOTES = ("", "n1 and n1' get the same update in every step:\nthey stay equal, a wasted neuron",
                 "n1 gets +10% of n2's weights, n1' gets −10%:\nthey get different updates and can learn")

# Same palette as the other reports (checked with the dataviz validator); the numbers are also in tables.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6a4ce2")
INK, MUTED, GRID, LINE = "#0b0b0b", "#6b6a66", "#e4e3df", "#cccccc"
LIST_COLOR = {"token_vector_x1.5": SERIES[1], "token_vector_x2": SERIES[0], "then_wider_attention": SERIES[2],
              "then_more_attention_steps": SERIES[3], "then_more_convolution_steps": SERIES[4],
              "four_widenings": MUTED, "four_widenings_convolution_start": MUTED}
ROLE_COLOR = {"doubled": SERIES[1], "copy": SERIES[2], "other": MUTED}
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


def history(key: str, seed: int) -> dict:
    return read_json(RUNS / run_name(key, seed) / "history.json")


def mean_loss(runs: list[dict]) -> float:
    return sum(run["final_validation_loss"] for run in runs) / len(runs)


def mean_loss_after_generation(runs: list[dict], generation: int) -> float:
    return sum(run["generations"][generation]["validation_loss"] for run in runs) / len(runs)


def list_loss(summary: dict, key: str) -> str:
    """The mean final validation loss of a grown list, as the text prints it."""
    return f"{mean_loss(runs_of(summary, key)):.2f}"


def list_parameters(summary: dict, key: str) -> str:
    return thousands(runs_of(summary, key)[0]["parameters"])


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


def action_kind(action: list | None, index: int) -> str:
    """The key in ACTION_KINDS of the action applied after generation *index*."""
    if not action:
        return "none"
    if is_token_vector(action):
        if action[-1] != 2:
            return "widen_by_half"
        return "double_early" if index < 4 else "double_late"
    return "double_attention" if action[0] == "AddNeurons" else "copy"


def loss_changes_by_action(summary: dict) -> dict[str, list[dict]]:
    """For each kind of action, every time it was applied in either seed: the parameters it added and the
    change of the validation loss right after it ("at_once") and at the end of the next generation
    ("later"). "none" is the two controls in the generations in which the other lists got their fifth and
    sixth action."""
    found = {kind: [] for kind in ACTION_KINDS}
    for key in LISTS:
        for run in runs_of(summary, key):
            rows = run["generations"]
            for index in range(6):  # the generations after which an action is applied
                row = rows[index]
                applied = {"later": rows[index + 1]["validation_loss"] - row["validation_loss"], "at_once": 0.0, "added": 0}
                if row["action"]:
                    applied["at_once"] = row["validation_loss_after_action"] - row["validation_loss_before_action"]
                    applied["added"] = row["parameters_after_action"] - row["parameters"]
                found[action_kind(row["action"], index)].append(applied)
    return found


# ---------------------------------------------------------------- charts

def save(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def mark_generations(axes, first_generation: int = 0) -> None:
    total = EPOCHS_PER_GENERATION * GENERATIONS
    for axis in axes:
        axis.set_xlim(first_generation * EPOCHS_PER_GENERATION, total)
        axis.xaxis.set_major_locator(MultipleLocator(EPOCHS_PER_GENERATION))
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=.5)
        for boundary in range(EPOCHS_PER_GENERATION, total, EPOCHS_PER_GENERATION):
            axis.axvline(boundary + .5, color=LINE, lw=.8, zorder=0)
    top = axes[0].secondary_xaxis("top")
    top.set_xticks([EPOCHS_PER_GENERATION * (g + .5) for g in range(first_generation, GENERATIONS)],
                   [str(g) for g in range(first_generation, GENERATIONS)])
    top.tick_params(length=0, labelsize=7, colors=MUTED)
    top.set_xlabel("Generation", fontsize=8, color=MUTED)


def neuron_value(neuron: tuple) -> float:
    return neuron[1] * INPUTS["x1"] + neuron[2] * INPUTS["x2"]


def draw_neuron(axis, position: tuple[float, float], name: str, value: float, color: str) -> None:
    fill = "#f1f0ec" if color == MUTED else tuple(.82 + .18 * part for part in to_rgb(color))  # a light, solid tint
    axis.add_patch(plt.Circle(position, .2, facecolor=fill, edgecolor=color, lw=1.6, zorder=3))
    axis.text(position[0], position[1] + .07, name, ha="center", va="center", fontsize=8, color=INK, zorder=5)
    axis.text(position[0], position[1] - .06, f"{value:g}", ha="center", va="center", fontsize=9.5, weight="bold", color=INK, zorder=5)


def draw_weight(axis, start: tuple[float, float], end: tuple[float, float], weight: float, color: str, at: float) -> None:
    """A connection with its weight written *at* the given share of the way from *start* to *end*."""
    axis.plot((start[0], end[0]), (start[1], end[1]), color=color, lw=1.4, zorder=1)
    label = (start[0] + at * (end[0] - start[0]), start[1] + at * (end[1] - start[1]))
    axis.text(*label, f"{weight:g}", ha="center", va="center", fontsize=7.5, color=INK if color == MUTED else color,
              weight="normal" if color == MUTED else "bold", zorder=2,
              bbox={"boxstyle": "round,pad=.15", "facecolor": "white", "edgecolor": "none"})


def draw_example_network(axis, title: str, hidden: tuple, note: str) -> None:
    """One panel of DOUBLING_CHART: the inputs, the hidden neurons, the output and how the output is computed."""
    inputs = {"x1": (0, 2.0), "x2": (0, 1.1)}
    output = (2.4, 1.55)
    for name, position in inputs.items():
        draw_neuron(axis, position, name, INPUTS[name], MUTED)
    out = sum(neuron[3] * neuron_value(neuron) for neuron in hidden)
    draw_neuron(axis, output, "out", round(out, 3), MUTED)
    for index, neuron in enumerate(hidden):
        position = (1.2, 2.9 - .78 * index if len(hidden) == 4 else 2.45 - .9 * index)
        color = ROLE_COLOR[neuron[4]]
        for weight, source in zip(neuron[1:3], inputs.values()):
            draw_weight(axis, source, position, round(weight, 3), color, .74)
        draw_weight(axis, position, output, neuron[3], color, .45)
        draw_neuron(axis, position, neuron[0], round(neuron_value(neuron), 3), color)
    terms = " + ".join(f"{neuron[3]:g}×{neuron_value(neuron):g}" for neuron in hidden).replace("+ -", "− ")
    axis.text(1.2, .25, f"out = {terms} = {out:g}", ha="center", va="top", fontsize=7.5, color=INK)
    if note:
        axis.text(1.2, .02, note, ha="center", va="top", fontsize=7.5, color=MUTED)
    axis.set_title(title, fontsize=9, color=INK)
    axis.set_xlim(-.3, 2.7)
    axis.set_ylim(-.35, 3.2)
    axis.set_aspect("equal")
    axis.axis("off")


def chart_doubling_a_neuron() -> None:
    """The example network before doubling n1, after it with an exact copy, and after it with the fix."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.6), gridspec_kw={"wspace": .06})
    for axis, (title, hidden), note in zip(axes, EXAMPLE_NETWORKS, EXAMPLE_NOTES):
        draw_example_network(axis, title, hidden, note)
    save(fig, DOUBLING_CHART)


def draw_validation_losses(axis, seed: int) -> None:
    for key, name in LISTS.items():
        losses = history(key, seed)["validation_loss"]
        axis.plot(range(1, len(losses) + 1), losses, label=name, color=LIST_COLOR[key], ls=LIST_LINE.get(key, "-"), lw=1.8)


def chart_training(seed: int = 1) -> None:
    """Validation loss and parameters per epoch of every grown run of one seed, drawn like BEFORE_FIX_CHART."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.2, 6.4), sharex=True, height_ratios=(3.4, 1.4))
    draw_validation_losses(top, seed)
    for key in LISTS:
        run = history(key, seed)
        bottom.plot(range(1, len(run["parameters"]) + 1), run["parameters"], drawstyle="steps-mid",
                    color=LIST_COLOR[key], ls=LIST_LINE.get(key, "-"), lw=1.8)
    top.set_ylabel("Validation loss (lower is better)")
    top.set_ylim(2.6, 4.35)
    bottom.set_ylabel("Parameters")
    bottom.set_yscale("log")
    bottom.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    bottom.set_xlabel(f"Epoch ({EPOCHS_PER_GENERATION} per generation)")
    mark_generations([top, bottom])
    top.annotate("Gradual widening", (22, 3.74), fontsize=8, color=INK, va="bottom")
    top.annotate("the six doubling lists", (19, 3.66), ha="right", fontsize=8, color=INK, va="top")
    fig.legend(*top.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .04), ncol=3, fontsize=8)
    save(fig, TRAINING_CHART)


def chart_late_training(seed: int = 1) -> None:
    """The validation losses of chart_training from epoch 40 on, at a larger scale."""
    fig, axis = plt.subplots(figsize=(8.2, 4.2))
    draw_validation_losses(axis, seed)
    axis.set_ylabel("Validation loss (lower is better)")
    axis.set_xlabel(f"Epoch ({EPOCHS_PER_GENERATION} per generation)")
    mark_generations([axis], first_generation=4)
    axis.set_ylim(2.62, 3.36)
    fig.legend(*axis.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .01), ncol=3, fontsize=8)
    save(fig, LATE_TRAINING_CHART)


def chart_final_loss(summary: dict, before: dict) -> None:
    """One row per list, the best grown network first: the validation loss after the last epoch, a filled dot per seed for the grown
    network and a hollow one for the same network from scratch."""
    fig, axis = plt.subplots(figsize=(8.2, 3.4))
    final_losses = {key: mean_loss(runs_of(summary, key)) for key in FROM_SCRATCH}
    keys = sorted(final_losses, key=final_losses.get)
    for row, key in enumerate(keys):
        grown, scratch = runs_of(summary, key), runs_of(before, key, from_scratch=True)
        for runs, filled in ((grown, True), (scratch, False)):
            values = [run["final_validation_loss"] for run in runs]
            axis.scatter(values, [row] * len(values), s=52, color=LIST_COLOR[key] if filled else "white",
                         edgecolor="white" if filled else LIST_COLOR[key], linewidth=1 if filled else 1.8, zorder=3)
            axis.annotate(f"{mean_loss(runs):.2f}", (max(values) if filled else min(values), row),
                          xytext=(8 if filled else -8, 0), textcoords="offset points",
                          ha="left" if filled else "right", va="center", fontsize=8, color=INK)
        ends = (mean_loss(scratch), mean_loss(grown))
        axis.plot((min(run["final_validation_loss"] for run in scratch), max(run["final_validation_loss"] for run in grown)),
                  (row, row), color=LINE, lw=1.4, zorder=1)
        axis.annotate(f"{ends[1] - ends[0]:.2f} worse", (sum(ends) / 2, row), xytext=(0, 7),
                      textcoords="offset points", ha="center", va="bottom", fontsize=8, color=MUTED)
    axis.set_yticks(range(len(keys)), [f"{LISTS[key]}\n{list_parameters(summary, key)} parameters" for key in keys],
                    fontsize=8, color=INK)
    axis.set_ylim(len(keys) - .5, -.6)
    axis.set_xlim(2.55, 3.02)
    axis.set_xlabel("Validation loss after the last epoch (lower is better)")
    axis.grid(True, axis="x", alpha=.5)
    axis.tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], marker="o", ls="", markersize=7, color=MUTED),
               plt.Line2D([], [], marker="o", ls="", markersize=7, color="white", markeredgecolor=MUTED, markeredgewidth=1.8)]
    axis.legend(handles, ["grown along the list", "the same network trained from scratch"], loc="upper center",
                bbox_to_anchor=(.5, -.17), ncol=2, fontsize=8)
    save(fig, FINAL_CHART)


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


def actions_table(changes: dict[str, list[dict]]) -> str:
    rows = ["| Action | Times applied | Parameters added | Loss right after it | Loss 10 epochs later |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for kind, name in ACTION_KINDS.items():
        applied = changes[kind]
        added = [one["added"] for one in applied]
        parameters = " to ".join(dict.fromkeys(thousands(number) for number in (min(added), max(added))))
        at_once = span([one["at_once"] for one in applied], sign=True)
        if max(abs(one["at_once"]) for one in applied) < .0005:
            at_once = "—" if kind == "none" else "no change"
        rows.append(f"| {name} | {len(applied)} | {parameters} | {at_once} | {span([one['later'] for one in applied], sign=True)} |")
    return "\n".join(rows)


def late_actions_table(summary: dict) -> str:
    """What the lists that share the first four doublings gain from their last two actions."""
    rows = ["| Last two actions | Parameters added | Final loss, seed 1 | Final loss, seed 2 |", "| --- | ---: | ---: | ---: |"]
    shared_size = runs_of(summary, "four_widenings")[0]["parameters"]
    for key, name in LATE_ACTIONS.items():
        runs = runs_of(summary, key)
        losses = " | ".join(f"{run['final_validation_loss']:.3f}" for run in runs)
        rows.append(f"| {name} | {thousands(runs[0]['parameters'] - shared_size)} | {losses} |")
    return "\n".join(rows)


def before_and_after_table(summary: dict, before: dict) -> str:
    rows = ["| List | Before the fix | Now | Difference |", "| --- | ---: | ---: | ---: |"]
    for key, name in LISTS.items():
        old, new = mean_loss(runs_of(before, key)), mean_loss(runs_of(summary, key))
        label = f"{name} (never doubles)" if key == GRADUAL else name
        rows.append(f"| {label} | {old:.3f} | {new:.3f} | {new - old:+.3f} |")
    return "\n".join(rows)


def checks_table(before: dict) -> str:
    rows = ["| Change to the network | Values in the token vector | Values that really differ | Loss before | 3 epochs after |",
            "| --- | ---: | ---: | ---: | ---: |"]
    names = {"x1.5": "widened by half", "x2": "doubled, equal copies",
             "x2_with_noise": "doubled, then a little random noise on the token embedding"}
    for key, name in names.items():
        arm = before["widening_check"]["arms"][key]
        rows.append(f"| {name} | {arm['width_before']} → {arm['width_after']} | {arm['directions_before']} → {arm['directions_after_training']} "
                    f"| {arm['validation_loss_before'][-1]:.2f} | {arm['validation_loss_after'][-1]:.2f} |")
    arm = before["copied_step_check"]["arms"]["attention_step"]
    start, doubled = arm["rows"][:2]
    rows.append(f"| doubled four times, equal copies | {START_WIDTH} → {arm['width']} | {start['directions']} → {doubled['directions']} "
                f"| {start['validation_loss'][-1]:.2f} | {doubled['validation_loss'][-1]:.2f} |")
    return "\n".join(rows)


# ---------------------------------------------------------------- the page

def check_claims(summary: dict, before: dict, changes: dict[str, list[dict]]) -> None:
    """Statements of the text that are written by hand; an error when the results do not support one."""
    at_once = {kind: [abs(one["at_once"]) for one in applied] for kind, applied in changes.items()}
    assert max(at_once["double_early"] + at_once["double_late"]) < .003, "doubling hardly changes the network"
    assert max(at_once["copy"]) < .0001, "copying a step does not change the network"
    for key in LISTS:
        for run in runs_of(summary, key):
            losses = history(key, run["seed"])["validation_loss"]
            for index in range(6):
                if action_kind(run["generations"][index]["action"], index) in ("widen_by_half", "double_attention"):
                    first_epoch = EPOCHS_PER_GENERATION * (index + 1)  # of the next generation, counted from 0
                    assert losses[first_epoch] < losses[first_epoch - 1], "one epoch wins a setback back"
    finals = {key: [run["final_validation_loss"] for run in runs_of(summary, key)] for key in LISTS}
    scratch = {key: [run["final_validation_loss"] for run in runs_of(before, key, from_scratch=True)] for key in FROM_SCRATCH}
    for losses in (finals, scratch):  # the same order, in every seed, grown and from scratch
        copies = losses["then_more_attention_steps"] + losses["then_more_convolution_steps"]
        assert max(losses[WIDE_ATTENTION]) < min(copies) and max(copies) < min(losses[DOUBLING]) < max(losses[DOUBLING]) < min(losses[GRADUAL])
    stuck = [key for key in LISTS if key != GRADUAL and "more" not in key]
    assert all(run["final_validation_loss"] > 4.1 for key in stuck for run in runs_of(before, key)), "four lists were stuck"
    assert max(finals[DOUBLING]) < min(finals["four_widenings"]), "two more doublings still help"
    assert max(finals["four_widenings"]) < min(finals["four_widenings_convolution_start"]), "attention helps"
    for key in FROM_SCRATCH:
        assert min(finals[key]) > max(scratch[key]), f"{key}: from scratch is better in every seed"
    early = loss_changes_by_action(before)
    assert all(abs(one["later"]) < .03 for kind in ("double_early", "double_late") for one in early[kind]), "doubling was flat"
    assert all(one["later"] < -.1 for one in early["widen_by_half"]), "widening by half dropped clearly"
    for arm in before["copied_step_check"]["arms"].values():
        assert [row["directions"] for row in arm["rows"][1:3]] == [4, 8], "a copied step makes some of the equal copies differ"
    assert before["widening_check"]["arms"]["x2"]["directions_after_training"] == START_WIDTH


def epochs_to_pass_the_grown_network(summary: dict, before: dict, key: str) -> int:
    """After how many epochs the network from scratch is better than the grown one at its end: the first
    generation end at which its loss is lower (means of the seeds)."""
    end = mean_loss(runs_of(summary, key))
    scratch = runs_of(before, key, from_scratch=True)
    return next(EPOCHS_PER_GENERATION * (index + 1) for index in range(GENERATIONS)
                if mean_loss_after_generation(scratch, index) < end)


def gain_of_first_action(summary: dict, keys: list[str]) -> str:
    """How much the loss fell in the generation after the first action, over both seeds of *keys*."""
    return span([run["generations"][0]["validation_loss"] - run["generations"][1]["validation_loss"]
                 for key in keys for run in runs_of(summary, key)], 2)


def largest_seed_difference(summary: dict, keys) -> float:
    pairs = [[run["final_validation_loss"] for run in runs_of(summary, key)] for key in keys]
    return max(abs(one - two) for one, two in pairs)


def report(summary: dict, before: dict, changes: dict[str, list[dict]]) -> str:
    gradual, short = runs_of(summary, GRADUAL), runs_of(summary, "four_widenings")
    start_loss = mean_loss_after_generation(runs_of(summary, WIDE_ATTENTION), 0)
    gaps = {key: mean_loss(runs_of(summary, key)) - mean_loss(runs_of(before, key, True)) for key in FROM_SCRATCH}
    doubling_gaps = [gap for key, gap in gaps.items() if key != GRADUAL]
    passed = {key: epochs_to_pass_the_grown_network(summary, before, key) for key in FROM_SCRATCH}
    rates = [row["learning_rate"] for row in gradual[0]["generations"]]
    improvements = [mean_loss(runs_of(before, key)) - mean_loss(runs_of(summary, key)) for key in LISTS if key != GRADUAL]
    attention_setbacks = [one["at_once"] for one in changes["double_attention"]]
    half_setbacks = [one["at_once"] for one in changes["widen_by_half"]]
    copies_behind = mean_loss(runs_of(summary, "then_more_attention_steps")) - mean_loss(runs_of(summary, WIDE_ATTENTION))
    return f"""# Experiment 020: growing along fixed lists of actions

## Context

Which actions make a language model better while it grows? In Experiment 018 the search widened a small language model two or three times and then chose only small actions: the grown networks stayed below 30,000 parameters, at a validation loss above 3.3. This experiment does not search. The network grows along lists of actions written by hand, so we can see what each kind of action brings, also far past the size where the search stopped. The final networks are also trained from scratch, to see whether growing them was worth it.

> [!NOTE] The first runs learned badly, because doubling a layer did not work: it made two equal copies of every neuron. We found the cause and fixed it, and the same lists now end {min(improvements):.1f} to {max(improvements):.1f} lower in validation loss. With the fix, the best list doubled the width of the network four times and then made its attention step wider: the validation loss fell from {start_loss:.2f} to {list_loss(summary, WIDE_ATTENTION)}. Every grown network still ended a little behind the same network trained from scratch, by {min(gaps.values()):.2f} to {max(gaps.values()):.2f}.

> [!NOTE] **What this does not show yet:** doubling is clearly better with the fix on these lists. How much the fix helps when the search chooses the actions, or on another task, is not tested.

## What was wrong at first, and what did the fix change?

The network describes every token by a few numbers, its **token vector**: 4 at the start. Seven lists of actions make it wider in different ways. Six of them double it, 4 → 8 → 16 and so on. One, Gradual widening, makes it wider by half each time.

**What we saw first: the doubling lists hardly learned.**

![Validation loss and parameters before the fix](/assets/experiments/{BEFORE_FIX_CHART})

> [!CAPTION] Figure 1. Before the fix: the seven lists, seed 1. Top: validation loss after every epoch; the numbers under the Gradual widening line are its widenings of the token vector. Bottom: parameters on a log scale. Each line is one list of actions; Table 3 says what each list does. Gray lines are generation boundaries (10 epochs per generation); an action is applied at the boundary.

Before the fix, Doubling grew to {list_parameters(summary, DOUBLING)} parameters and its loss stayed near 4.2, where it had started. Gradual widening reached {list_loss(before, GRADUAL)} with six times fewer parameters. So the size was not the problem; the doubling was. Every doubling in Figure 1 was followed by a flat line, and every widening by half by a clear drop.

**How a layer gets wider.** The action Add neurons makes a layer wider by ×1.5 or ×2, and it has to keep what the network has learned. With ×1.5 every new neuron is a different mix of two neighbouring old neurons. With ×2 every neuron gets a second copy of itself, and the weights that read both copies are halved, so the network computes the same as before:

![Doubling one neuron in a small example network](/assets/experiments/{DOUBLING_CHART})

> [!CAPTION] Figure 2. Doubling neuron n1 in a small example network with made-up numbers and no activation function. In each circle: the neuron's name and its value for the inputs x1 = 1 and x2 = 0.5. On each line: the weight. Left: the network before. Middle: before the fix, the copy n1' (green) gets exactly the weights of n1 (orange), and both send half of the old weight 1.5 to the output. Right: now, 10% of the weights of the next neuron, n2, is added to n1 and taken from n1'. In all three the output stays 1.3, so doubling does not change what the network computes.

**Why an exact copy is a problem.** In the middle of Figure 2, n1 and n1' have the same weights in and the same weight out, so they compute the same value and training gives them the same correction g in every step. After the step they are still equal: w − η·g = w − η·g. They stay copies for good, and the wider network learns nothing the narrower one could not. Short checks counted how many values of the token vector really differ from each other:

{checks_table(before)}

> [!CAPTION] Table 1. The short checks, made before the fix, one seed: 3 epochs of training before and after each change, at a constant learning rate of 0.01. "Values that really differ": how many values of the token embedding are not a copy or a mix of the others, before the change and 3 epochs after it. The noise is 1% of the embedding's spread.

After four doublings the network had 64 values and still used only 4. With a little noise the copies were no longer equal, and the same doubled network learned. This is also why the two lists that copy a step came partly unstuck at epoch 50: the new step reads only some of the copies, so those begin to differ from the rest.

**The fix: copies that differ a little** (right of Figure 2). growingnn now adds 10% of the next neuron's weights to one copy and takes the same amount from the other. Their values differ (0.83 and 0.77), but their sum and the output stay the same, and from the first step they get different corrections. Nothing else in growingnn changed between the two sets of runs.

![Validation loss and parameters with the fix](/assets/experiments/{TRAINING_CHART})

> [!CAPTION] Figure 3. With the fix: the same seven lists and the same seed, drawn as in Figure 1. The loss axis starts a little lower, at 2.6, because the losses now get that low.

Now the loss falls after every doubling, and the doubling lists are ahead of Gradual widening from the first one on. Only Short doubling, no attention, is caught up again, at about epoch 75.

{before_and_after_table(summary, before)}

> [!CAPTION] Table 2. Validation loss after the last epoch, means of two seeds, before the fix and now. Gradual widening has no doubling, so it shows how little the result moves without the fix.

**Answer: the fix works.** Every list that doubles now ends {min(improvements):.2f} to {max(improvements):.2f} lower, and the one that never doubles stayed where it was. The rest of this report uses the runs with the fix.

## Setup

Every run starts from a very small network: one convolution step, one attention step with learned positions and one feed-forward step. Every step reads the token vector and writes back to it, so its width decides how much the network can say about a token.

The lists use four kinds of action:

- **Widen the token vector by half:** 4 values become 6.
- **Double the token vector:** 4 values become 8.
- **Double the inside of the attention step:** the attention step itself works with twice as many values, and the token vector stays as it is.
- **Copy a step:** a second attention or convolution step is added right after the first one.

A list applies one action after each of the first six generations, and then the network only trains for four more. Each list has a name, used in the whole report:

{lists_table(summary)}

> [!CAPTION] Table 3. The seven lists: what changes after each generation. "4 → 6" is the width of the token vector before and after the action; "attention 4 → 8" is the inside of the attention step. "Final size" is the number of parameters. The last two lists are controls that stop after four actions; the last one starts without an attention step.

All lists widen the token vector first, because only that adds many parameters: the embedding, the positions and the output layer get wider with it. Every list grew with two seeds, and the final networks of the first five lists were also trained from scratch with two seeds. Every action is one the search could have chosen at that moment.

| Setting | Value |
| --- | --- |
| Data | TinyStories, a 1,024-token tokenizer, windows of 256 tokens |
| Start | 9,420 parameters; 8,328 without the attention step |
| Training | 10 generations of 10 epochs, 100,000 new windows an epoch, batch 128, AdamW without weight decay, gradient clipping at 1 |
| Learning rate | one value for each generation, falling from {rates[0]:.4f} to {rates[-1]:.3f} along a cosine |
| From scratch | the final network of the list with new random weights: the same 100 epochs and learning rates, no actions |

> [!CAPTION] Table 4. Settings, the same for every run.

## Which action brought the most benefit?

**What we check: how the validation loss moves along every list, and how much it changes after each kind of action.**

![Validation loss of the grown networks from epoch 40 on](/assets/experiments/{LATE_TRAINING_CHART})

> [!CAPTION] Figure 4. The validation losses of Figure 3 from epoch 40 on, at a larger scale: seed 1, after every epoch. Gray lines are generation boundaries (10 epochs per generation); the last two actions are applied at epochs 50 and 60. The five doubling lists that start with attention have the same actions until epoch 50.

{actions_table(changes)}

> [!CAPTION] Table 5. Every action of the grown runs, both seeds: the smallest and the largest change of the validation loss from right before the action (below zero is better). "Right after it" is before any training; "10 epochs later" is the end of the next generation. The last row is the two controls after generations 4 and 5, when the other lists got their last two actions.

**Answer: doubling the token vector, while it is still narrow. Later, changing a step brings more.** The gains in Table 5 come from different moments of a run, so the fair comparisons are the two moments where different actions start from the same kind of network.

**The first action.** From the same start network, doubling lowered the loss by {gain_of_first_action(summary, [key for key in LISTS if key not in (GRADUAL, "four_widenings_convolution_start")])}, widening by half by {gain_of_first_action(summary, [GRADUAL])}. Doubling also adds twice as many parameters, but it stays ahead at a similar size: after 30 epochs and with 37,644 parameters, Short doubling was at {mean_loss_after_generation(short, 2):.2f}; after 40 epochs and with 44,700 parameters, Gradual widening was at {mean_loss_after_generation(gradual, 3):.2f}.

Doubling also keeps what the network has learned: the loss right after it moves by less than 0.003. Widening by half mixes neighboring values, so the loss first jumps up by {min(half_setbacks):.2f} to {max(half_setbacks):.2f}. One epoch of training wins that back.

**The last two actions.** Five lists make the same four doublings, to 64 values, and then differ:

{late_actions_table(summary)}

> [!CAPTION] Table 6. The five lists that start with attention and double the token vector four times: what they do after generations 4 and 5, and the validation loss after the last epoch.

With 64 values in the token vector, the steps are a better place for new parameters. A wider attention step was best and a copied step came close, each with only 2,000 to 3,000 new parameters. Two more doublings added {thousands(runs_of(summary, DOUBLING)[0]['parameters'] - short[0]['parameters'])} parameters and brought less. This order is the same in both seeds, but the lead of the wider attention step over the copies is small: {copies_behind:.2f}, when two seeds of one list differ by up to {largest_seed_difference(summary, LATE_ACTIONS):.2f}. Widening the attention step also has a setback: the loss jumps up by {min(attention_setbacks):.2f} to {max(attention_setbacks):.2f}, and one epoch wins it back.

Attention in the start network helps too: the same four doublings ended at {list_loss(summary, 'four_widenings')} with it and at {list_loss(summary, 'four_widenings_convolution_start')} without it. The start with attention also has the learned positions, so its network is 13% larger.

## Is a grown network as good as the same network trained from scratch?

Every final network was trained in two ways. Both end with exactly the same layers and sizes, after the same 100 epochs:

- **Grown:** starts with 9,420 parameters, gets its actions one by one, and has its final size only after generation 5.
- **From scratch:** has the final size from the first epoch, starts with new random weights, and gets no actions.

**What we check: the validation loss after the last epoch.**

![Validation loss after the last epoch, grown and from scratch](/assets/experiments/{FINAL_CHART})

> [!CAPTION] Figure 5. Validation loss after epoch 100: grown along the list (filled) and the same network trained from scratch (hollow), the best grown network on top. One dot per seed; where two seeds are close they look like one dot. The numbers are means of the two seeds. The two controls were not trained from scratch.

**Answer: no, but the doubling lists come close.** They ended {min(doubling_gaps):.2f} to {max(doubling_gaps):.2f} behind, Gradual widening {gaps[GRADUAL]:.2f}. From scratch was better in both seeds of every list, and it got there sooner: after {min(passed.values())} to {max(passed.values())} epochs, depending on the list, it was already better than the grown network after all 100.

Why grown networks stay behind was not tested. A likely reason is that they have their final size only for the last 40 epochs, when the learning rate has already fallen from {rates[0]:.4f} to {rates[6]:.4f} and lower.

Growing did rank the networks correctly. Grown or from scratch, the order is the same: the wide attention step first, then the copied steps, then Doubling with four times as many parameters, then Gradual widening. So for these five, the grown networks already show which structure is worth building. Finding a good network is what growing is for, but this experiment does not test that, because the lists were written by hand.

## Summary

- **Doubling was broken and now works.** Its two copies of a neuron were equal and stayed equal. Now they differ a little, and the same lists end {min(improvements):.1f} to {max(improvements):.1f} lower. Whether the search grows better networks with the fix is not tested yet.
- **Best list: double the token vector four times, then make the attention step wider.** The loss fell from {start_loss:.2f} to {list_loss(summary, WIDE_ATTENTION)} at {list_parameters(summary, WIDE_ATTENTION)} parameters. Doubling all six times reached only {list_loss(summary, DOUBLING)} at {list_parameters(summary, DOUBLING)}.
- **Widening by half works too, but more slowly.** It helped every time and ended at {list_loss(summary, GRADUAL)}, with {list_parameters(summary, GRADUAL)} parameters.
- **Growing still loses to training from scratch on every list**, by {min(gaps.values()):.2f} to {max(gaps.values()):.2f}. When the final network is already known, training it from scratch is better.
"""


def main() -> None:
    summary, before = read_json(RUNS / "summary.json"), read_json(BEFORE_FIX)
    changes = loss_changes_by_action(summary)
    check_claims(summary, before, changes)
    chart_doubling_a_neuron()
    chart_training()
    chart_late_training()
    chart_final_loss(summary, before)
    REPORT.write_text(report(summary, before, changes), encoding="utf-8")
    runs = {name: {key: value for key, value in run.items() if key != "gpu"} for name, run in summary["runs"].items()}
    SNAPSHOT.write_text(json.dumps({"script": "experiments/exp024_tinystories_fixed_action_lists.py --grown-only",
                                    "results": RUNS.relative_to(ROOT).as_posix(),
                                    "before_the_fix_and_from_scratch": BEFORE_FIX.relative_to(ROOT).as_posix(),
                                    "status": summary.get("status"), "done": summary.get("done"), "total": summary.get("total"),
                                    "code_version": read_json(RUNS / "code_version.json")["commit"],
                                    "list_names": LISTS, "runs": runs}, indent=1), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
