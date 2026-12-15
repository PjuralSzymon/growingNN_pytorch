"""Build the Experiment 020 report: which simulation action filter cuts the most without losing quality.

The report follows the ``clear-experiment-reports`` skill. The numbers come from

- the runs of ``experiments/exp023_action_filter_default.py`` (``summary.json`` and each run's ``history.pt``),
- the two data snapshots of the Experiment 021 runs (``experiment-020-action-filter-paired-check.json`` and
  ``experiment-020-action-filter-earlier-runs.json``). The scripts that wrote them were removed with the old page;
  they are in git history as ``generate_experiment_021_charts.py`` and ``generate_experiment_021_history_charts.py``.

The generator only reads files, so it can be rerun while the experiment is training: every finished run is
shown and the page says it is partial.

    pipenv run python documentation/website/scripts/generate_experiment_020_report.py

One chart alone (lists, watching, real-runs, cifar10 or summary):

    pipenv run python documentation/website/scripts/generate_experiment_020_report.py watching
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
DATA = ROOT / "documentation/website/data/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-020-action-filter.md"
SNAPSHOT = DATA / "experiment-020-action-filter.json"
PAIRED_CHECK = DATA / "experiment-020-action-filter-paired-check.json"
EARLIER_RUNS = DATA / "experiment-020-action-filter-earlier-runs.json"
SCRIPT = "experiments/exp023_action_filter_default.py"
RUNS_RELATIVE = "experiments/output/filters/runs/exp023_action_filter_default"
RUNS = ROOT / RUNS_RELATIVE
BUDGET_HOURS = 60
SEEDS_PLANNED = 4
CIFAR10_SEEDS_PLANNED = 3
CLEAR_POINTS = 2.0

FILTER_LABEL = re.compile(r"^(?P<filter>\w+)\((?P<settings>.*)\)$")
FILTERS = ("ActionBudgetFilter", "PlaceBanWithinTypeFilter", "PlaceBanFilter", "ActionTypeBanFilter")
WHAT_A_FILTER_DOES = {
    "ActionBudgetFilter": "keeps at most a fixed number of actions (64): half are the places that scored best "
                          "before, the rest are spread over the other places",
    "PlaceBanWithinTypeFilter": "inside each action type, the places that scored worst sit out the next searches",
    "PlaceBanFilter": "the places that scored worst over all action types sit out the next searches",
    "ActionTypeBanFilter": "the action types that scored worst sit out the next searches",
}
DATASETS = {"tinystories": "TinyStories", "tinystories_larger": "TinyStories, 4 blocks", "cifar10": "CIFAR-10"}
NO_FILTER, RANDOM = "no filter", "one random action"
NAMES = {NO_FILTER: "no filter (full search)", RANDOM: "one random action (no search)"}

# The same palette as the Experiment 017 and 018 charts (checked there with the dataviz validator).
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cd6", "#c2417a")
INK, MUTED, GRID, LINE = "#0b0b0b", "#6b6a66", "#e4e3df", "#cccccc"


def color_of(arm: str) -> str:
    """One color per compared thing in every chart: black without a filter, gray for random growth."""
    if arm in (NO_FILTER, RANDOM):
        return INK if arm == NO_FILTER else "#9a9992"
    return SERIES[FILTERS.index(arm.split("(")[0])]

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "font.size": 9, "legend.frameon": False,
})


# ---------------------------------------------------------------- reading files

def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def history_of(name: str) -> dict | None:
    """The per-epoch history of a finished run (lists of numbers), or nothing when it is not written yet."""
    try:
        return torch.load(RUNS / name / "history.pt", weights_only=True)
    except (OSError, RuntimeError, EOFError):
        return None


def arm_of(run: dict) -> str:
    """The name of what a run searched with, as the report writes it."""
    if run["filter"] is None:
        return NO_FILTER
    return RANDOM if run["filter"] == "OneRandomAction" else run["filter"]


def experiment() -> dict:
    summary = read_json(RUNS / "summary.json") or {"status": "pending", "stages": {}, "runs": {}, "lists": None,
                                                    "watching": {}, "comparisons": {}}
    for name, run in summary["runs"].items():
        run["arm"] = arm_of(run)
        run["history"] = history_of(name)
    return summary


def runs_of(data: dict, dataset: str, arm: str | None = None) -> list[dict]:
    """The finished runs on *dataset* (of one arm when *arm* is given), by seed."""
    runs = [run for run in data["runs"].values() if run["dataset"] == dataset and arm in (None, run["arm"])]
    return sorted(runs, key=lambda run: run["seed"])


def filter_arms(data: dict, dataset: str) -> list[str]:
    """The filters that have a finished run on *dataset*."""
    return sorted({run["arm"] for run in runs_of(data, dataset)} - {NO_FILTER, RANDOM})


def short(label: str) -> str:
    """A filter label without the word Filter, for legends and tables."""
    return label.replace("Filter(", "(")


def search_worth(data: dict) -> float | None:
    """How much worse (validation loss) TinyStories runs end with one random action in place of the search."""
    row = data.get("comparisons", {}).get("tinystories OneRandomAction")
    return row["mean_worse_by"] if row else None


def against_no_filter(data: dict, dataset: str, arm: str) -> dict | None:
    """The finished runs of a filter against the runs without a filter of the same seeds.

    ``lost`` is positive when the filter's runs ended worse: validation loss on TinyStories, points of
    validation accuracy on CIFAR-10."""
    reference = {run["seed"]: run for run in runs_of(data, dataset, NO_FILTER)}
    pairs = [(run, reference[run["seed"]]) for run in runs_of(data, dataset, arm) if run["seed"] in reference]
    if not pairs:
        return None
    if dataset == "cifar10":
        lost = [100 * (plain["validation_accuracy"] - run["validation_accuracy"]) for run, plain in pairs]
    else:
        lost = [run["validation_loss"] - plain["validation_loss"] for run, plain in pairs]
    total = lambda runs, key: sum(run[key] for run in runs)
    filtered, plain_runs = [run for run, _ in pairs], [plain for _, plain in pairs]
    return {
        "pairs": pairs, "seeds": [run["seed"] for run in filtered], "lost": lost, "mean_lost": statistics.fmean(lost),
        "cut": 1 - total(filtered, "actions_searched") / total(filtered, "actions_generated"),
        "search_time_saved": 1 - total(filtered, "search_seconds") / total(plain_runs, "search_seconds"),
        "hours": total(filtered, "seconds") / 3600 / len(pairs),
        "hours_without_filter": total(plain_runs, "seconds") / 3600 / len(pairs),
    }


# ---------------------------------------------------------------- charts

def save(fig, name: str) -> str:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {(ASSETS / name).relative_to(ROOT)}")
    return name


def chart_lists(data: dict) -> str | None:
    """How many actions a language model of each depth allows and how many each filter passes on."""
    lists = data.get("lists")
    if not lists:
        return None
    fig, axis = plt.subplots(figsize=(7.4, 3.8))
    blocks = [row["blocks"] for row in lists]
    axis.plot(blocks, [row["actions"] for row in lists], color=INK, lw=2.2, marker="o", label="all actions (no filter)")
    print("lists: blocks", blocks, "actions", [row["actions"] for row in lists])
    for label in lists[0]["filters"]:
        color = color_of(label)
        passed = [row["filters"][label]["fifth_search"] for row in lists]
        axis.plot(blocks, passed, color=color, lw=1.6, marker="o", label=short(label))
        print(f"lists: {label} fifth search", passed)
    axis.set_yscale("log")
    axis.set_xticks(blocks)
    axis.grid(True, axis="y", alpha=.5)
    axis.set_xlabel("Blocks of the language model (width 8)")
    axis.set_ylabel("Actions passed to the fifth search (log scale)")
    axis.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    return save(fig, "020-lists.png")


def chart_watching(data: dict) -> str | None:
    """Every watched setting on TinyStories: the share of actions it cut and the share of the gain it lost."""
    table = data.get("watching", {}).get("tinystories")
    if not table:
        return None
    fig, axis = plt.subplots(figsize=(7.4, 4.2))
    for color, name in zip(SERIES, FILTERS):
        rows = [row for label, row in table.items() if label.startswith(name + "(")]
        cut = [100 * (1 - row["searched_share"]) for row in rows]
        axis.scatter(cut, [row["blind_lost_share"] for row in rows], s=22, facecolors="none", edgecolors=color,
                     lw=.8, alpha=.55)
        axis.scatter(cut, [row["lost_share"] for row in rows], s=28, color=color, label=name)
        print(f"watching tinystories {name}: {len(rows)} settings, cut {min(cut):.1f}% to {max(cut):.1f}%, "
              f"lost share {min(r['lost_share'] for r in rows):.3f} to {max(r['lost_share'] for r in rows):.3f}")
    axis.set_xlim(0, 100)
    axis.set_ylim(bottom=-.01)
    axis.grid(True, alpha=.5)
    axis.set_xlabel("Actions cut before the search (% of all actions)")
    axis.set_ylabel("Lost share of the search's gain")
    axis.legend(fontsize=7, loc="upper left", title="filled: the filter\nhollow: a cut of the same size that ignores scores",
                title_fontsize=7)
    return save(fig, "020-watching.png")


def mark_generations(axes, length: int, generations: int) -> None:
    """Ticks, gray lines and generation numbers at every generation boundary."""
    total = length * generations
    for axis in axes:
        axis.set_xlim(0, total)
        axis.xaxis.set_major_locator(MultipleLocator(length))
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=.5)
        for boundary in range(length, total, length):
            axis.axvline(boundary + .5, color=LINE, lw=.8, zorder=0)
    top = axes[0].secondary_xaxis("top")
    top.set_xticks([length * (g + .5) for g in range(generations)], [str(g) for g in range(generations)])
    top.tick_params(length=0, labelsize=7, colors=MUTED)
    top.set_xlabel("Generation", fontsize=8, color=MUTED)


def chart_real_runs(data: dict, dataset: str = "tinystories", measure: str = "loss", name: str = "020-real-runs.png") -> str | None:
    """TinyStories runs with a full search, with one random action and with each filter switched on.

    Top: the mean training loss of an arm (bold) and every seed's validation loss (thin, dotted).
    Bottom: every seed's parameters. The generation length is read from the runs."""
    arms = [NO_FILTER, RANDOM] + filter_arms(data, dataset)
    drawn = [(arm, [run for run in runs_of(data, dataset, arm) if run["history"]]) for arm in arms]
    drawn = [(arm, runs) for arm, runs in drawn if runs]
    if not drawn:
        return None
    first = drawn[0][1][0]
    train, val = f"train_{measure}", f"val_{measure}"
    length = len(first["history"][train]) // first["generations"]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for arm, runs in drawn:
        color = color_of(arm)
        training = [statistics.fmean(values) for values in zip(*[run["history"][train] for run in runs])]
        epochs = range(1, len(training) + 1)
        top.plot(epochs, training, color=color, lw=2.2, label=f"{NAMES.get(arm, short(arm))} (seeds: {len(runs)})")
        for run in runs:
            top.plot(epochs, run["history"][val], color=color, lw=1, ls=":", alpha=.7)
            bottom.step(epochs, run["history"]["param_count"], where="post", color=color, lw=1.2, alpha=.8)
        print(f"real runs {dataset} {arm}: seeds {[run['seed'] for run in runs]}, last validation {measure} "
              f"{[round(run['history'][val][-1], 4) for run in runs]}, parameters "
              f"{[run['parameters'] for run in runs]}, last mean training {measure} {training[-1]:.4f}")
    mark_generations([top, bottom], length, first["generations"])
    if measure == "loss":
        top.set_ylim(top=max(max(run["history"]["val_loss"][2] for run in runs) for _, runs in drawn))
        top.set_ylabel("Next-token loss")
    else:
        top.set_ylabel("Accuracy")
        bottom.set_yscale("log")
    top.legend(fontsize=7, loc="lower left" if measure == "loss" else "upper left", title="bold: training (mean of the seeds)\ndotted: validation (every seed)",
               title_fontsize=7)
    bottom.set_ylabel("Parameters" if measure == "loss" else "Parameters (log scale)")
    bottom.set_xlabel(f"Epoch ({length} per generation)")
    return save(fig, name)


def summary_rows(data: dict, paired: dict | None, limit: float | None) -> list[dict]:
    """One row per filter that was switched on in real searches: its cut, what it lost and the verdict."""
    rows = []
    for dataset in DATASETS:
        for arm in filter_arms(data, dataset):
            compared = against_no_filter(data, dataset, arm)
            if not compared:
                continue
            label, lost, mean = FILTER_LABEL.match(arm), compared["lost"], compared["mean_lost"]
            seeds = len(lost)
            if dataset == "cifar10":
                allowed, unit, digits = CLEAR_POINTS, "points of validation accuracy", 2
                rejected = all(value > 0 for value in lost) and mean > allowed
                verdict = (f"rejected: more than {allowed:.0f} points worse" if rejected else "quality kept") \
                    + (" (one seed only)" if seeds == 1 else "")
            else:
                allowed, unit, digits = limit, "validation loss", 4
                over = sum(value > allowed for value in lost) if allowed is not None else 0
                verdict = ("not judged" if allowed is None else "quality lost" if mean > allowed
                           else f"kept on average, but {over} of {seeds} seeds over the limit" if over else "quality kept")
            numbers = f"lost {mean:+.{digits}f}" + (" on average" if seeds > 1 else "") \
                + (f" (limit {allowed:.{digits}f})" if allowed is not None else "")
            rows.append({"label": f"{label['filter'].replace('Filter', '')}\n{label['settings'].replace(', ', chr(10))}\n"
                                  f"{DATASETS[dataset]}, seeds: {seeds}",
                         "color": color_of(arm), "cut": compared["cut"], "lost": lost, "seeds": compared["seeds"],
                         "mean": mean, "interval": None, "allowed": allowed, "unit": unit, "digits": digits,
                         "title": f"{numbers}: {verdict}", "axis": None})
    checked = []
    for key, name in (("within_type", "PlaceBanWithinTypeFilter"), ("place_ban", "PlaceBanFilter")) if paired else ():
        search, accuracy = paired["search"][key], paired["accuracy"][key]["val_acc_last2"]
        mean, low, high = -accuracy["mean"], -accuracy["high"], -accuracy["low"]
        inside = low <= 0 <= high
        checked.append({"label": f"{name.replace('Filter', '')}\nlibrary settings\nCIFAR-10, {search['searches']} paired searches",
                        "color": color_of(name), "cut": 1 - search["share_searched"], "lost": [mean], "seeds": [],
                        "mean": mean, "interval": (low, high), "allowed": None, "unit": "points of validation accuracy",
                        "digits": 2,
                        "title": f"lost {mean:+.2f} ({low:+.2f} to {high:+.2f}): "
                                 + ("no measurable loss, the interval contains zero" if inside else "a measurable loss")})
    edge = 1.25 * max((max(abs(row["interval"][0]), abs(row["interval"][1])) for row in checked), default=1)
    for row in checked:
        row["axis"] = (-edge, edge)
    return rows + checked


def chart_summary(data: dict) -> str | None:
    """Every filter that ran in real searches, one row each: left what it cut, right what it lost."""
    worth = search_worth(data)
    rows = summary_rows(data, read_json(PAIRED_CHECK), None if worth is None else worth / 10)
    if not rows:
        return None
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 1.9 * len(rows) + .4), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1.7], "hspace": 1.25, "wspace": .06})
    for (left, right), row in zip(axes, rows):
        left.barh([0], [100 * row["cut"]], color=row["color"], height=.55)
        left.text(100 * row["cut"] + 2, 0, f"{100 * row['cut']:.0f}%", va="center", fontsize=11, fontweight="bold", color=INK)
        left.set_xlim(0, 118)
        left.set_ylim(-.6, .6)
        left.set_xticks([0, 25, 50, 75, 100])
        left.set_yticks([0], [row["label"]], fontsize=7, color=INK)
        left.tick_params(axis="y", length=0)
        left.set_xlabel("Actions cut before the search (%)", fontsize=7.5)

        values, digits = row["lost"], row["digits"]
        low, high = row["interval"] or (min(values), max(values))
        if row["axis"]:
            right.set_xlim(*row["axis"])
        else:
            span = max(high, row["allowed"] or 0) - min(low, 0)
            right.set_xlim(min(low, 0) - .12 * span, max(high, row["allowed"] or 0) + .3 * span)
        if row["allowed"] is not None:
            right.axvspan(right.get_xlim()[0], row["allowed"], color="#e9f4ed", zorder=0)
            right.axvline(row["allowed"], color=MUTED, ls="--", lw=1.1, zorder=1)
            right.text(right.get_xlim()[0], -.56, " allowed", fontsize=6.5, color=MUTED, va="bottom")
        right.axvline(0, color=INK, lw=.8, zorder=1)
        if row["interval"]:
            right.errorbar([row["mean"]], [0], xerr=[[row["mean"] - low], [high - row["mean"]]], fmt="o", ms=7,
                           color=row["color"], capsize=4, lw=1.8, zorder=3)
        else:
            if len(values) > 1:
                right.axvline(row["mean"], color=row["color"], lw=2.2, zorder=2)
            heights = [.36 - .72 * index / max(len(values) - 1, 1) for index in range(len(values))] if len(values) > 1 else [0]
            right.scatter(values, heights, s=42, color=row["color"], edgecolors="white", lw=.6, zorder=3)
            for seed, value, height in zip(row["seeds"], values, heights):
                right.annotate(f"seed {seed}: {value:+.{digits}f}", (value, height), xytext=(6, 0),
                               textcoords="offset points", va="center", fontsize=6.5, color=INK, zorder=4,
                               bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": .6})
        right.set_ylim(-.6, .6)
        right.set_yticks([])
        right.spines["left"].set_visible(False)
        right.set_title(row["title"], loc="left", fontsize=8.5, fontweight="bold", color=INK)
        right.set_xlabel(f"Quality lost, {row['unit']} (right of zero: the filter is worse)", fontsize=7.5)
        print(f"summary {row['label'].splitlines()[0]} ({row['label'].splitlines()[-1]}): cut {100 * row['cut']:.1f}%, "
              f"lost {[round(value, digits) for value in values]}, mean {row['mean']:+.{digits}f}, "
              f"interval {row['interval']}, allowed {row['allowed']}, {row['title']}")
    return save(fig, "020-summary.png")


CHARTS = {"lists": chart_lists, "watching": chart_watching, "real-runs": chart_real_runs,
          "cifar10": lambda data: chart_real_runs(data, "cifar10", "acc", "020-cifar10-runs.png"),
          "summary": chart_summary}


# ---------------------------------------------------------------- the checks

def paired_check_table(paired: dict | None) -> str:
    if not paired:
        return "The snapshot of this check is missing."
    names = {"within_type": "`PlaceBanWithinTypeFilter()`", "place_ban": "`PlaceBanFilter()`",
             "recent_40": "worst 40% of the actions by their own last score (removed)"}
    lines = ["| Filter | Actions cut | Search time saved | Accuracy lost, points (95% interval) |",
             "| --- | ---: | ---: | ---: |"]
    for key, name in names.items():
        search, accuracy = paired["search"][key], paired["accuracy"][key]["val_acc_last2"]
        lines.append(f"| {name} | {100 * (1 - search['share_searched']):.0f}% | {100 * search['time_saved']:.0f}% "
                     f"| {-accuracy['mean']:+.2f} ({-accuracy['high']:+.2f} to {-accuracy['low']:+.2f}) |")
    return "\n".join(lines)


def watching_table(data: dict) -> str:
    """On the TinyStories searches: each filter with the library's settings and with its setting that cut the most."""
    table = data.get("watching", {}).get("tinystories") or {}
    library = set(data["lists"][0]["filters"]) if data.get("lists") else set()
    lines = ["| Filter | Settings | Actions cut | Lost share | Lost by a cut of the same size that ignores scores |",
             "| --- | --- | ---: | ---: | ---: |"]
    for name in FILTERS:
        rows = {label: row for label, row in table.items() if label.startswith(name + "(")}
        if not rows:
            continue
        most = min(rows, key=lambda label: rows[label]["searched_share"])
        for label, note in [(l, "library") for l in rows if l in library] + [(most, "cuts the most")]:
            row = rows[label]
            lines.append(f"| `{name}` | `{FILTER_LABEL.match(label)['settings']}` ({note}) "
                         f"| {100 * (1 - row['searched_share']):.0f}% | {row['lost_share']:.3f} "
                         f"| {row['blind_lost_share']:.3f} |")
    return "\n".join(lines)


def real_runs_table(data: dict, dataset: str) -> str:
    """Every finished run of every filter on *dataset*, next to the run without a filter of the same seed."""
    unit = "points of validation accuracy" if dataset == "cifar10" else "validation loss"
    value = "validation_accuracy" if dataset == "cifar10" else "validation_loss"
    shown = (lambda run: f"{100 * run[value]:.2f}") if dataset == "cifar10" else (lambda run: f"{run[value]:.4f}")
    digits = 2 if dataset == "cifar10" else 4
    lines = [f"| Filter | Seed | {unit.capitalize()}: no filter | With the filter | Lost | Parameters: no filter "
             "| With the filter | Actions searched | Hours: no filter | With the filter |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in filter_arms(data, dataset):
        compared = against_no_filter(data, dataset, arm)
        if not compared:
            continue
        for (run, plain), lost in zip(compared["pairs"], compared["lost"]):
            lines.append(f"| `{short(arm)}` | {run['seed']} | {shown(plain)} | {shown(run)} | {lost:+.{digits}f} "
                         f"| {plain['parameters']:,} | {run['parameters']:,} "
                         f"| {run['actions_searched']:,} of {run['actions_generated']:,} "
                         f"| {plain['seconds'] / 3600:.1f} | {run['seconds'] / 3600:.1f} |")
        lines.append(f"| **`{short(arm)}`** | **seeds: {len(compared['pairs'])}** | | | **{compared['mean_lost']:+.{digits}f}** | | "
                     f"| **{100 * compared['cut']:.0f}% cut** | **{compared['hours_without_filter']:.1f}** "
                     f"| **{compared['hours']:.1f}** |")
    return "\n".join(lines) if len(lines) > 2 else ""


def where_the_runs_parted(run: dict, plain: dict) -> str:
    """The first generation after which a filtered run and the run without a filter differ in size by over 10%."""
    for generation, (with_filter, without) in enumerate(zip(run["by_generation"], plain["by_generation"])):
        if abs(with_filter["parameters"] - without["parameters"]) > .1 * without["parameters"]:
            return (f"The two runs parted after generation {generation - 1}: the search without a filter applied "
                    f"`{plain['chosen_actions'][generation - 1]}` ({without['parameters']:,} parameters), the filtered "
                    f"search applied `{run['chosen_actions'][generation - 1]}` ({with_filter['parameters']:,} parameters).")
    return ""


def kinds_of_actions(run: dict) -> str:
    """How many actions of each type a run applied, the most frequent first."""
    kinds: dict[str, int] = {}
    for action in run["chosen_actions"]:
        kinds[action.split(" ")[0]] = kinds.get(action.split(" ")[0], 0) + 1
    return ", ".join(f"{count} × `{kind}`" for kind, count in sorted(kinds.items(), key=lambda item: -item[1]))


# ---------------------------------------------------------------- the answer

def answer_rows(data: dict, paired: dict | None, limit: float | None) -> list[dict]:
    """One row per filter that was measured in real searches: how much it cut and what it cost."""
    rows = []
    for dataset in DATASETS:
        for arm in filter_arms(data, dataset):
            compared = against_no_filter(data, dataset, arm)
            if not compared:
                continue
            seeds = len(compared["pairs"])
            if dataset == "cifar10":
                # The experiment's rule: rejected when worse on every seed and by more than 2 points on average.
                lost = f"{compared['mean_lost']:+.2f} points of validation accuracy"
                safe = not (all(value > 0 for value in compared["lost"]) and compared["mean_lost"] > CLEAR_POINTS)
            else:
                worse = sum(value > (limit or 0) for value in compared["lost"])
                lost = (f"{compared['mean_lost']:+.4f} validation loss (over the limit on {worse} of {seeds} seeds)"
                        if limit is not None else f"{compared['mean_lost']:+.4f} validation loss")
                safe = None if limit is None else compared["mean_lost"] <= limit
            planned = CIFAR10_SEEDS_PLANNED if dataset == "cifar10" else SEEDS_PLANNED
            rows.append({"filter": f"`{short(arm)}`", "tested": f"{DATASETS[dataset]}, whole runs, {seeds} of {planned} seeds",
                         "cut": compared["cut"], "saved": compared["search_time_saved"], "lost": lost, "safe": safe,
                         "final": seeds >= planned or dataset == "tinystories_larger", "name": short(arm)})
    names = {"within_type": "PlaceBanWithinType()", "place_ban": "PlaceBan()"}
    for key, name in names.items() if paired else ():
        search, accuracy = paired["search"][key], paired["accuracy"][key]["val_acc_last2"]
        rows.append({"filter": f"`{name}`", "tested": f"CIFAR-10, {search['searches']} paired searches",
                     "cut": 1 - search["share_searched"], "saved": search["time_saved"],
                     "lost": f"{-accuracy['mean']:+.2f} points of validation accuracy "
                             f"({-accuracy['high']:+.2f} to {-accuracy['low']:+.2f})",
                     "safe": accuracy["high"] >= 0, "final": True, "name": name})
    return sorted(rows, key=lambda row: -row["cut"])


def answer_table(rows: list[dict]) -> str:
    verdict = {True: "yes", False: "no", None: "not judged"}
    lines = ["| Filter | Tested on | Actions cut | Search time saved | Quality lost | Quality kept? |",
             "| --- | --- | ---: | ---: | --- | --- |"]
    for row in rows:
        kept = verdict[row["safe"]] + ("" if row["final"] else " (seeds missing)")
        lines.append(f"| {row['filter']} | {row['tested']} | **{100 * row['cut']:.0f}%** | {100 * row['saved']:.0f}% "
                     f"| {row['lost']} | {kept} |")
    return "\n".join(lines)


# ---------------------------------------------------------------- report

def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def cifar10_table(data: dict) -> str:
    """Every finished CIFAR-10 run: what it reached and which kinds of actions it applied."""
    order = [NO_FILTER] + filter_arms(data, "cifar10") + [RANDOM]
    lines = ["| Searched with | Seed | Validation accuracy | Parameters | Actions searched | Hours | Actions it applied |",
             "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for run in sorted(runs_of(data, "cifar10"), key=lambda run: (order.index(run["arm"]), run["seed"])):
        lines.append(f"| {NAMES.get(run['arm'], '`' + short(run['arm']) + '`')} | {run['seed']} "
                     f"| {100 * run['validation_accuracy']:.1f}% | {run['parameters']:,} "
                     f"| {run['actions_searched']:,} of {run['actions_generated']:,} "
                     f"| {run['seconds'] / 3600:.1f} | {kinds_of_actions(run)} |")
    return "\n".join(lines)


def cifar10_answer(data: dict) -> str:
    """The answer of the CIFAR-10 check, from its finished runs."""
    full = {run["seed"]: run for run in runs_of(data, "cifar10", NO_FILTER)}
    random_runs = {run["seed"]: run for run in runs_of(data, "cifar10", RANDOM)}
    watching = data.get("watching", {}).get("cifar10") or {}
    channels = lambda run: sum(action.endswith("-> channels") for action in run["chosen_actions"])
    parts = []
    for arm in filter_arms(data, "cifar10"):
        for run in runs_of(data, "cifar10", arm):
            plain = full.get(run["seed"])
            if not plain:
                continue
            lost = 100 * (plain["validation_accuracy"] - run["validation_accuracy"])
            parts.append(f"**Answer: no on the one seed that ran, but the evidence is weak.** With the filter the run "
                         f"ended {lost:.1f} points lower ({100 * run['validation_accuracy']:.1f}% against "
                         f"{100 * plain['validation_accuracy']:.1f}%), which is over the 2 points the check allows. "
                         f"The filtered run stayed small: it chose more channels for a layer "
                         f"{'never' if not channels(run) else str(channels(run)) + ' times'}, the "
                         f"full search {channels(plain)} times, and it ended with {run['parameters']:,} parameters "
                         f"against {plain['parameters']:,}.")
            chance = random_runs.get(run["seed"])
            if chance and chance["validation_accuracy"] > plain["validation_accuracy"]:
                parts.append(f"Two things make this weak. It is one seed of the three planned. And on this seed one "
                             f"random action per generation ended at {100 * chance['validation_accuracy']:.1f}% with "
                             f"{chance['parameters']:,} parameters, "
                             f"{100 * (chance['validation_accuracy'] - plain['validation_accuracy']):.1f} points above "
                             f"the full search: accuracy followed the size of the network, and the full search was not "
                             f"a good reference here.")
        if arm in watching:
            row = watching[arm]
            parts.append(f"The filter's single choices were not the problem: watching the searches of the run without a "
                         f"filter, it kept the best action in {row['kept_best_in_cut_searches']} of the "
                         f"{row['searches_cut']} searches it cut and lost {row['lost_share']:.3f} of the gain. The loss "
                         f"came from the path the filtered run took after its first different choice.")
    return " ".join(parts) or "No CIFAR-10 run with a filter has finished."


def report(data: dict, charts: dict) -> str:
    paired, earlier = read_json(PAIRED_CHECK), read_json(EARLIER_RUNS)
    complete = data["status"] == "complete"
    stages = data["stages"]
    worth = search_worth(data)
    limit = None if worth is None else worth / 10
    rows = answer_rows(data, paired, limit)
    partial = "" if complete else (
        f"\nPartial: {data.get('done', 0)} of {data.get('total', '?')} planned steps of the experiment are finished"
        + (f", `{data['running']}` is running" if data.get("running") else f", status `{data['status']}`")
        + f", updated {data.get('updated_at', '—')}. The summary below is the state so far.\n")
    figure = lambda key, alt, caption: (f"![{alt}](/assets/experiments/{charts[key]})\n\n> [!CAPTION] {caption}\n"
                                        if charts.get(key) else "")
    mean = lambda runs, key: statistics.fmean(run[key] for run in runs)

    # The numbers the text quotes.
    lists = data.get("lists") or []
    budget_label = next((label for label in (lists[0]["filters"] if lists else {}) if label.startswith("ActionBudget")), "")
    watched = (data.get("watching", {}).get("tinystories") or {})
    budget_watched = watched.get(budget_label)
    ban_rows = [row for label, row in watched.items() if label.startswith("PlaceBan")]
    most_ban_cut = max((1 - row["searched_share"] for row in ban_rows), default=None)
    full, random_runs = runs_of(data, "tinystories", NO_FILTER), runs_of(data, "tinystories", RANDOM)
    budget = against_no_filter(data, "tinystories", budget_label) if budget_label else None
    within, place = (paired or {}).get("search", {}).get("within_type"), (paired or {}).get("search", {}).get("place_ban")
    pooled = (earlier or {}).get("mnist48")
    cifar10_row = next((row for row in rows if row["tested"].startswith("CIFAR-10, whole")), None)
    time_decision = stages.get("7 what the saved time buys", {}).get("decision") or ""
    ahead = re.search(r"mean \+?(-?[\d.]+)", time_decision)
    skipped = [item["run"] for info in stages.values() for item in info["skipped"]]

    note = ""
    if budget and within and place:
        note = (f"> [!NOTE] The result: no filter becomes the default. `ActionBudgetFilter` cuts {percent(budget['cut'])} "
                f"of the actions and kept the quality on TinyStories, but one of its four runs there ended clearly worse, "
                f"and it failed the one CIFAR-10 run that finished. The two place ban filters cut "
                f"{percent(1 - within['share_searched'])} and {percent(1 - place['share_searched'])} with no measurable "
                f"loss. All filters stay off by default.")

    background = ""
    if pooled:
        change = pooled["test_acc"]["difference"]
        background = (f"Why these designs and not simply whole runs with and without a filter: that was tried first, and "
                      f"whole runs differ too much from seed to seed. Over {pooled['seeds']} MNIST seeds "
                      f"`PlaceBanWithinTypeFilter` changed test accuracy by {change['mean']:+.1f} points, with a 95% "
                      f"interval from {change['low']:+.1f} to {change['high']:+.1f}. So the ban filters are judged from "
                      f"the same saved models, and the whole runs on TinyStories are judged by a limit set before them.")

    lists_answer = "Not counted yet."
    if lists:
        lists_answer = (f"**Answer: very long, and only the budget filter stops the growth.** A language model of "
                        f"{lists[0]['blocks']} blocks allows {lists[0]['actions']:,} actions, one of {lists[-1]['blocks']} "
                        f"blocks {lists[-1]['actions']:,}. The ban filters leave out a share of the list, so what they "
                        f"pass on still grows with the network. The budget filter always passes 64.")

    watching_answer = "Not measured yet."
    if budget_watched and most_ban_cut is not None:
        watching_answer = (
            f"**Answer: the budget filter.** With 64 actions it cut {percent(1 - budget_watched['searched_share'])} of the "
            f"actions and lost {budget_watched['lost_share']:.3f} of the gain, where a cut of the same size that ignores "
            f"the scores loses {budget_watched['blind_lost_share']:.3f}. The place ban filters lose as little, but no "
            f"setting of them cut more than {percent(most_ban_cut)}. `ActionTypeBanFilter` lost more than the place "
            f"filters at the same cut, and it left whole kinds of actions out of a search.\n\n"
            f"**What goes on:** `ActionBudgetFilter` with 64 actions goes on to whole runs. The place ban filters were "
            f"not run there, because they could not win on the size of the cut; the judgement of their quality is the "
            f"paired check above. `ActionTypeBanFilter` is dropped.")

    runs_answer = "No run with a filter has finished yet."
    if budget and full and random_runs and limit is not None:
        over = [(run, plain, lost) for (run, plain), lost in zip(budget["pairs"], budget["lost"]) if lost > limit]
        runs_answer = (
            f"**Answer: yes on average, but not on every seed.** First the limit. With a full search the runs ended at "
            f"validation loss {mean(full, 'validation_loss'):.4f}; with one random action per generation in place of "
            f"the search, at {mean(random_runs, 'validation_loss'):.4f}. So the search is worth {worth:.4f}, and a filter "
            f"keeps the quality when it loses at most a tenth of that, {limit:.4f}. The budget filter lost "
            f"{budget['mean_lost']:.4f} on average while searching {percent(1 - budget['cut'])} of the actions, and a run "
            f"took {budget['hours']:.1f} hours in place of {budget['hours_without_filter']:.1f}."
            + (f" When a filtered run ended, the run without a filter of the same seed was still {float(ahead[1]):.4f} "
               f"behind it." if ahead else ""))
        for run, plain, lost in over:
            runs_answer += (f"\n\nSeed {run['seed']} is the exception: it lost {lost:.4f}. "
                            f"{where_the_runs_parted(run, plain)} The filtered run never caught up. The run files do not "
                            f"show whether the filter left that action out or the search scored it lower. On the other "
                            f"{len(budget['pairs']) - len(over)} seeds the filter cost nothing.")
        if stages.get("4 how much the winner cuts", {}).get("skipped"):
            runs_answer += " Smaller budgets (32 and 16 actions) were planned and not run: the time did not cover them."

    summary = []
    if budget and cifar10_row:
        summary.append(f"**No filter becomes the default.** `ActionBudgetFilter` is the only filter that changes what a "
                       f"search costs: {percent(budget['cut'])} fewer actions and a run of {budget['hours']:.1f} hours in "
                       f"place of {budget['hours_without_filter']:.1f}. It kept the quality on TinyStories on average, "
                       f"but its risk is one missed action early in a run, which cost one of four seeds "
                       f"{max(budget['lost']):.2f} validation loss. It failed the one CIFAR-10 run, where the full search "
                       f"was itself beaten by random growth, so that failure says little.")
    if within and place:
        summary.append(f"The place ban filters are the safe choice for someone who wants a filter today: "
                       f"{percent(1 - within['share_searched'])} to {percent(1 - place['share_searched'])} fewer actions "
                       f"with no measurable loss. They were judged by a different test than the budget filter (one "
                       f"generation after each choice, not a whole run), so the two results do not compare directly.")
    if skipped:
        summary.append("Still open, because the time ran out: CIFAR-10 seeds 2 and 3, a larger language model, and "
                       "smaller budgets.")

    text = f"""# Experiment 020: which action filter cuts the search the most without losing quality
{partial}
## Context

After every generation the search trains every action the network allows, to pick one. The list of actions grows with the network, and the search time grows with it. A **filter** shortens the list before the search, with what earlier searches measured. This experiment checks which of the library's four filters cuts the most actions without making the grown model worse.

{note}

## Setup

The experiment tests four filters in three ways. The two place ban filters are compared with a full search from the same saved CIFAR-10 models. Then all four filters, in 80 settings, watch the searches of runs without a filter and say what they would have kept. Last, the filter that cut the most is switched on in whole runs: four seeds on a small TinyStories language model and one seed on CIFAR-10.

| Filter | What it does |
| --- | --- |
{chr(10).join(f"| `{name}` | {WHAT_A_FILTER_DOES[name]} |" for name in FILTERS)}

> [!CAPTION] Table 1. The four filters. A place is one action type at one position in the network.

Two numbers describe a filter. **Actions cut** is the share of the allowed actions it did not pass to the search. **Quality lost** is how much worse the grown model ends than with a search of every action, from the same start.

{background}

| Setting | Paired check, CIFAR-10 | Whole runs, TinyStories | Whole runs, CIFAR-10 |
| --- | --- | --- | --- |
| Start | residual network, saved before each of 9 searches of 3 runs without a filter | language model of 2 blocks at width 8 (17,368 parameters, 279 actions) | the network of the CIFAR-10 growth regression (904 parameters) |
| Training | one generation of 20 epochs after each chosen action | 8 generations of 10 epochs, AdamW at 0.003 | 10 generations of 20 epochs |
| Search | Monte Carlo 2, 30 seconds per searched action | trains every action it is given once: 2 epochs on 8,000 windows, scored by validation loss | trains every action it is given once: 5 epochs on 10% of the training images |
| Compared | no filter, the two place ban filters | no filter, one random action, `ActionBudgetFilter` (64 actions) | no filter, one random action, `ActionBudgetFilter` (16 actions) |
| Seeds | 27 saved models | 4 | 1 of 3 planned |

> [!CAPTION] Table 2. The three tests. "One random action" applies an allowed action picked at random after each generation, with no search and no filter. On CIFAR-10 the budget is 16 because its lists are short. Everything ran on a CPU, in 60 hours of training.

## Do the place ban filters cost accuracy?

**What we check: from the same saved model, does a search with a place ban filter choose an action that trains as well as the choice of a full search?**

{paired_check_table(paired)}

> [!CAPTION] Table 3. CIFAR-10, 27 saved models, one search per filter from each. "Accuracy lost" is the validation accuracy of the full search's choice minus the filter's choice after one generation of training (positive: the filter is worse), with a 95% interval.

**Answer: no measurable loss.** Both place ban filters cut more than a third of the actions and of the search time, and their accuracy loss is inside the noise: both intervals contain zero. The interval still leaves room for a loss of up to 0.8 points. A third filter, which cut the actions with the worst last score of their own, lost the most and was removed from the library.

## How long do the action lists get?

**What we check: how many actions does a language model allow as it gets deeper, and how many does each filter pass on?**

{figure("lists", "Action lists", "Figure 1. Actions passed to the fifth search (log scale) by the depth of the language model, width 8, each filter with the library's settings. Black: all actions, without a filter.")}
{lists_answer}

## Which filter loses the least for its cut?

**What we check: on the same searches, how much of the search's gain does each filter setting lose, and how many actions does it cut?**

In the TinyStories runs without a filter, 80 settings of the four filters watched all 28 searches. A full search scores every action, so every setting is graded on the same searches. The **lost share** is 0 when the filter kept the best action and 1 when the best action it kept is no better than a typical one.

{figure("watching", "Watched settings", "Figure 2. TinyStories, 28 searches of 4 runs without a filter: one filled dot per watched setting, colored by filter. X: actions cut. Y: lost share of the search's gain. Hollow dots: what a cut of the same size loses when it ignores the scores. Low and to the right is best.")}
{watching_table(data)}

> [!CAPTION] Table 4. The same searches as Figure 2: each filter with the library's settings and with its setting that cut the most.

{watching_answer}

## Does the budget filter keep the quality in whole TinyStories runs?

**What we check: with the filter switched on, do runs end as well as runs with a full search of the same seed?**

{figure("real-runs", "TinyStories runs", "Figure 3. TinyStories, 4 seeds of each: full search (black), one random action (gray) and the budget filter (blue). Top: next-token loss, training (bold, mean of the seeds) and validation (dotted, every seed). Bottom: parameters of every seed. Gray vertical lines are generation boundaries (10 epochs per generation); a search follows each one.")}
{real_runs_table(data, "tinystories")}

> [!CAPTION] Table 5. Every run with the budget filter next to the run without a filter of the same seed. Validation loss is the mean of a run's last 3 epochs; "Lost" is positive when the filtered run ended worse.

{runs_answer}

## Does it hold on CIFAR-10?

**What we check: does the budget filter also keep the quality on the CIFAR-10 growth run?**

{figure("cifar10", "CIFAR-10 runs", "Figure 4. CIFAR-10, seed 1: full search (black), one random action (gray) and the budget filter with 16 actions (blue). Top: accuracy, training (bold) and validation (dotted). Bottom: parameters (log scale). Gray vertical lines are generation boundaries (20 epochs per generation).")}
{cifar10_table(data)}

> [!CAPTION] Table 6. The three CIFAR-10 runs. Validation accuracy is the mean of a run's last 3 epochs.

{cifar10_answer(data)}

## Summary

{figure("summary", "Cut and quality lost of every filter", "Figure 5. One row per filter that was switched on in real searches. Left: the share of the actions it cut. Right: the quality it lost against a full search, in the unit of its test; right of zero the filter is worse. For whole runs, dots are seeds, the colored line is their mean, the dashed line is the limit and the shaded zone is what the test allows. For the place ban filters, the dot is the mean over 27 saved models with its 95% interval.")}
{answer_table(rows)}

> [!CAPTION] Table 7. Every filter that was switched on in real searches, by how much it cut. On TinyStories the quality is kept when the mean loss is at most {f"{limit:.4f}" if limit is not None else "a tenth of what the search is worth"}; in the paired check, when the 95% interval contains zero; on CIFAR-10, unless the run is more than 2 points worse.

{(chr(10) + chr(10)).join(summary)}
"""
    return re.sub(r"(?<=[\s(|])-(?=\d)", "−", text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("chart", nargs="?", choices=list(CHARTS), help="draw only this chart")
    args = parser.parse_args()
    data = experiment()
    charts = {name: draw(data) for name, draw in CHARTS.items() if args.chart in (None, name)}
    if args.chart:
        return
    REPORT.write_text(report(data, charts), encoding="utf-8")
    snapshot = {key: value for key, value in data.items() if key != "runs"}
    snapshot["runs"] = {name: {key: value for key, value in run.items() if key != "history"}
                        for name, run in data["runs"].items()}
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")
    print(f"wrote {SNAPSHOT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
