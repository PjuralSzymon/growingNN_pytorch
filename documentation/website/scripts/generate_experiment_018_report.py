"""Build the Experiment 018 report (one action type at a time, fixed ratios against factor-finder sizes).

Reads only the run's ``summary.json``, so it also works while the run is going (partial report).
Writes the charts, a data snapshot and the report page. It never imports the experiment script.

Usage: python documentation/website/scripts/generate_experiment_018_report.py [--run RUN_DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "experiments/output/train_cifar10/runs/exp018_action_sizing"
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-018-action-sizing.json"
PAGE = ROOT / "documentation/website/content/experiments/experiment-018-action-sizing.md"
SCRIPT = "experiments/train_cifar10_exp018_action_sizing.py"
RUN_PATH = "experiments/output/train_cifar10/runs/exp018_action_sizing/"
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
ARM_COLORS = {"none": "#0b0b0b", "lowrank": "#6250d6", "del_new": "#eb6834", "del_old": "#f2b28f",
              "add_new": "#2a78d6", "add_old": "#9bc1ee", "widen_new": "#1baf7a", "widen_old": "#8fd9bd"}
ARM_LABELS = {"none": "no action", "lowrank": "LowRankFactorize", "del_new": "DelNeurons new",
              "del_old": "DelNeurons old", "add_new": "AddNeurons new", "add_old": "AddNeurons old",
              "widen_new": "WidenConv new", "widen_old": "WidenConv old"}
BEFORE_AFTER = (("DelNeurons", "shrink", "del_new - del_old"), ("AddNeurons", "grow", "add_new - add_old"),
                ("WidenConv", "grow", "widen_new - widen_old"))
CHARTS = {"shrink_history": "018-shrink-history.png", "shrink_frontier": "018-shrink-accuracy-vs-parameters.png",
          "grow_history": "018-grow-history.png", "before_after": "018-before-after.png"}

# Written after reading the complete results; shown only for a complete run.
CONCLUSIONS = """\
**LowRankFactorize works on the large linear layer and fails on small layers and very low ranks.**

- The first two steps on every seed factorized `linear` (rank 64–65, then 32–33): 656,730 → 229,914–236,160
  parameters (−65%). One generation later validation was 76.50, 77.44 and 76.94%, at or above the value
  before the first step (75.82, 76.74, 75.08%; Table 3).
- The steps on `conv1` (rank 6) and `conv2` (rank 9) removed only 2,300–8,100 parameters each but dropped
  validation to 34.9–53.3% right after the action. The next generation won most of it back (73.6–76.0%).
- The last steps cost the most: `linear` at rank 3–4 took validation from 70.9–71.5% to 55.1–62.7% after
  another generation, and `linear2` at rank 4 did not recover it. Final: 61.31% [53.53, 69.10] with 34,342
  parameters, 14.18 pp [7.93, 20.43] below DelNeurons new on the same seeds (Tables 1, 2).
- At a similar size the two shrink actions are close: after four LowRankFactorize steps (211,884–218,130
  parameters) the mean was 75.24%, against 76.02% for DelNeurons old at 201,260 (Figure 2). The large final
  gap comes from how far LowRankFactorize went, not from its first, large cuts.
- Every round had to apply an action and the score ignores size, so no arm could stop. The low final
  accuracy is partly the design of this experiment, not only the action.

**New sizing against the earlier fixed ratios: no clear difference in accuracy, fewer candidates per search.**

- DelNeurons: −0.53 pp [−2.29, +1.24] final validation; it removed 11.6 pp more of the start network
  (interval [−37.1, +14.0] includes zero) and dropped accuracy more at each action (−10.01 against −6.41 pp).
- AddNeurons: +0.27 pp [−1.60, +2.14]; it grew the network by 78% instead of 155%. Both versions ended below
  no action (new −2.57 pp [−5.57, +0.44], old −2.84 pp [−4.61, −1.07]). The new sizing changed accuracy at
  the action by −0.80 pp [−1.13, −0.47]; the old one by −0.06 pp.
- WidenConv: −0.66 pp [−5.12, +3.80]; both versions grew the network about 130–140 times for +1.07 and
  +1.73 pp over no action, intervals touching or including zero. Accuracy at the action did not change
  (function preserving).
- The new sizing lists one candidate per layer: 1.0 per search for DelNeurons and AddNeurons against 2.8 and
  3.0, so each candidate gets more of the 60 s budget.

**Next experiments**

- Shrink with the size in the score (`weight_countW` > 0) or with "no action" allowed, so the search can stop
  when a cut costs too much; compare LowRankFactorize and DelNeurons at matched parameter counts.
- A lower limit on LowRankFactorize ranks for small convolutions and the classifier, where the steps here
  removed few parameters for large drops.
- More seeds for old against new sizing: three seeds leave every old-new interval wider than the difference.
"""

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": GRID, "font.size": 9.5, "legend.frameon": False,
})


def fmt(value, spec="+.2f", empty="—") -> str:
    return empty if value is None else format(value, spec)


def fmt_stats(s: dict | None, spec="+.2f", scale=1.0, runs: int | None = None) -> str:
    """mean [CI low, CI high], or the mean alone for one value. The number of values is added only
    when it differs from *runs*, the count the table row already shows."""
    if not s:
        return "—"
    text = f"{s['mean'] * scale:{spec}}"
    if s.get("ci"):
        text += f" [{s['ci'][0] * scale:{spec}}, {s['ci'][1] * scale:{spec}}]"
    return text if s["n"] == runs else f"{text} (n={s['n']})"


def _label(arm: dict) -> str:
    return f"{ARM_LABELS.get(arm['arm'], arm['arm'])} (n={len(arm['seeds'])})"


def _save(fig, assets: Path, key: str) -> None:
    assets.mkdir(parents=True, exist_ok=True)
    fig.savefig(assets / CHARTS[key], dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- charts


def _history(axes, arms: list[dict], epochs: int, generations: int) -> None:
    """Validation accuracy (top) and parameters (bottom) by epoch. Point 0 is the pretrained
    network, point k the network after epoch k. Gray lines: the end of each generation, where the
    search applies an action; ticks and the top axis follow the generations."""
    top, bottom = axes
    for arm in arms:
        val, params = arm["mean_val_by_epoch"], arm["mean_params_by_epoch"]
        start = arm.get("start", {})
        xs = list(range(len(val) + 1))
        color = ARM_COLORS.get(arm["arm"], INK)
        top.plot(xs, [start.get("val", val[0])] + val, color=color, lw=1.4, label=_label(arm))
        bottom.plot(xs, [start.get("params", params[0])] + params, color=color, lw=1.4)
    total = epochs * generations
    for ax in (top, bottom):
        ax.set_xlim(0, total)
        ax.xaxis.set_major_locator(MultipleLocator(epochs))
        ax.grid(False, axis="x")
        ax.grid(True, axis="y")
        for boundary in range(epochs, total, epochs):
            ax.axvline(boundary + 0.5, color="#cccccc", lw=0.8, zorder=0)
    labels = top.secondary_xaxis("top")
    labels.set_xticks([epochs * (g + 0.5) + 0.5 for g in range(generations)], [str(g) for g in range(generations)])
    labels.tick_params(length=0, labelsize=7)
    labels.set_xlabel("generation", fontsize=8)
    top.set_ylabel("validation accuracy (%)")
    bottom.set_ylabel("parameters")
    bottom.set_xlabel("epoch after pretraining")


def chart_shrink_history(part: dict, settings: dict, assets: Path) -> bool:
    arms = [a for a in part["arms"] if a["mean_val_by_epoch"]]
    if not arms:
        return False
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.4), sharex=True)
    _history(axes, arms, settings["shrink_epochs"], settings["shrink_generations"])
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    _save(fig, assets, "shrink_history")
    return True


def chart_shrink_frontier(part: dict, assets: Path) -> bool:
    arms = [a for a in part["arms"] if a.get("mean_rounds")]
    if not arms:
        return False
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for arm in arms:
        points = [arm["start"]] + arm["mean_rounds"]
        ax.plot([p["params"] for p in points], [p["val"] for p in points], marker="o", ms=3.5, lw=1.3,
                color=ARM_COLORS.get(arm["arm"], INK), label=_label(arm))
    ax.set_xscale("log")
    ax.set_xlabel("parameters (log scale)")
    ax.set_ylabel("validation accuracy (%)")
    ax.grid(True)
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, assets, "shrink_frontier")
    return True


def chart_grow_history(part: dict, settings: dict, assets: Path) -> bool:
    groups = [("AddNeurons", ("none", "add_old", "add_new")), ("WidenConv", ("none", "widen_old", "widen_new"))]
    by = {a["arm"]: a for a in part["arms"] if a["mean_val_by_epoch"]}
    panels = [(title, [by[n] for n in names if n in by]) for title, names in groups]
    panels = [(title, arms) for title, arms in panels if any(a["arm"] != "none" for a in arms)]
    if not panels:
        return False
    fig, axes = plt.subplots(2, len(panels), figsize=(5.2 * len(panels), 6.2), sharex=True, squeeze=False)
    for col, (title, arms) in enumerate(panels):
        _history((axes[0][col], axes[1][col]), arms, settings["grow_epochs"], settings["grow_generations"])
        axes[0][col].set_title(title, pad=30)
        axes[0][col].legend(fontsize=8)
    fig.tight_layout()
    _save(fig, assets, "grow_history")
    return True


def chart_before_after(parts: dict, assets: Path) -> bool:
    metrics = (("final_val", "final validation (pp)", 1.0), ("param_change", "parameter change (pp of start)", 100.0),
               ("change_at_action", "accuracy change at an action (pp)", 1.0),
               ("candidates_per_search", "candidates per search", 1.0), ("search_seconds", "search time per run (s)", 1.0))
    rows = []
    for action, part, compare in BEFORE_AFTER:
        entry = next((p for p in parts[part]["paired"] if p["compare"] == compare), None)
        if entry and entry["final_val"]:
            rows.append((action, entry))
    if not rows:
        return False
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.0 * len(metrics), 3.4))
    for ax, (key, title, scale) in zip(axes, metrics):
        for i, (action, entry) in enumerate(rows):
            s = entry[key]
            if not s:
                continue
            ax.bar(i, s["mean"] * scale, color="#2a78d6", width=0.6)
            if s.get("ci"):
                ax.plot([i, i], [s["ci"][0] * scale, s["ci"][1] * scale], color=INK, lw=1.2)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([r[0] for r in rows], fontsize=8, rotation=20)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y")
    fig.suptitle("new − old, mean over seeds with 95% interval", fontsize=10)
    fig.tight_layout()
    _save(fig, assets, "before_after")
    return True


# ----------------------------------------------------------------------------- page


def _partial(done: int, total: int, updated: str) -> list[str]:
    return [] if done >= total else [f"Partial: {done} of {total} units in this part, updated {updated}.", ""]


def _image(made: bool, key: str, alt: str, caption: str) -> list[str]:
    if not made:
        return ["Pending: no finished run in this part yet.", ""]
    return [f"![{alt}](/assets/experiments/{CHARTS[key]})", "", f"> [!CAPTION] {caption}", ""]


def _pretrain_table(part: dict, target: str) -> list[str]:
    if not part["pretrain"]:
        return []
    lines = ["| Seed | Epochs | " + target + " | Validation (%) | Test (%) | Parameters |",
             "| ---: | ---: | --- | ---: | ---: | ---: |"]
    for unit in part["pretrain"]:
        reached = unit.get("reached_at_epoch")
        lines.append(f"| {unit['seed']} | {len(unit['epochs'])} | "
                     f"{'—' if target == '—' else ('epoch ' + str(reached) if reached else 'not reached')} | "
                     f"{unit['val']:.2f} | {unit['test']:.2f} | {unit['params']:,} |")
    return lines + [""]


def _arms_table(part: dict) -> list[str]:
    lines = ["| Arm | Runs | Final validation (%) | Final test (%) | Final parameters | Parameter change (%) | "
             "Accuracy change at an action (pp) | Candidates per search | Actions chosen |",
             "| --- | ---: | --- | --- | --- | --- | --- | --- | --- |"]
    for arm in part["arms"]:
        chosen = ", ".join(f"{k} {v}" for k, v in sorted(arm["actions_chosen"].items(), key=lambda kv: -kv[1]))
        if arm["no_action"]:
            chosen += f"{', ' if chosen else ''}no candidate {arm['no_action']}"
        n = len(arm["seeds"])
        lines.append(f"| {ARM_LABELS.get(arm['arm'], arm['arm'])} | {n} | "
                     f"{fmt_stats(arm['final_val'], '.2f', runs=n)} | {fmt_stats(arm['final_test'], '.2f', runs=n)} | "
                     f"{fmt_stats(arm['final_params'], ',.0f', runs=n)} | "
                     f"{fmt_stats(arm['param_change'], '+.1f', 100.0, runs=n)} | "
                     f"{fmt_stats(arm['change_at_action'], runs=n)} | "
                     f"{fmt_stats(arm['candidates_per_search'], '.1f', runs=n)} | {chosen or '—'} |")
    return lines + [""]


def _paired_table(part: dict) -> list[str]:
    lines = ["| Comparison | Pairs | Final validation (pp) | Final test (pp) | Parameter change (pp of start) | "
             "Search time per run (s) |", "| --- | ---: | --- | --- | --- | --- |"]
    for p in part["paired"]:
        n = len(p["seeds"])
        lines.append(f"| {p['compare']} | {n} | {fmt_stats(p['final_val'], runs=n)} | "
                     f"{fmt_stats(p['final_test'], runs=n)} | {fmt_stats(p['param_change'], '+.1f', 100.0, runs=n)} | "
                     f"{fmt_stats(p['search_seconds'], '+.0f', runs=n)} |")
    return lines + [""]


def _lowrank_log(part: dict) -> list[str]:
    runs = [r for r in part["runs"] if r["arm"] == "lowrank"]
    if not runs:
        return []
    lines = ["| Seed | After generation | Action | Parameters | Validation before → right after → end of next "
             "generation (%) |", "| ---: | ---: | --- | --- | --- |"]
    for run in runs:
        for d in run["decisions"]:
            params = f"{d['params_before']:,} → {fmt(d.get('params_after'), ',')}"
            lines.append(f"| {run['seed']} | {d['generation']} | {d['action'] or 'no candidate'} | {params} | "
                         f"{fmt(d.get('val_before'), '.2f')} → {fmt(d.get('val_after'), '.2f')} → "
                         f"{fmt(d.get('val_end_of_next_generation'), '.2f')} |")
    return lines + ["", "> [!CAPTION] Table 3. Every LowRankFactorize step: the parameters it removed, the "
                    "accuracy right after it, and what one more generation of training won back.", ""]


def shrink_section(summary: dict, made: dict) -> list[str]:
    part, s = summary["parts"]["shrink"], summary["settings"]
    lines = ["## Question 1: can LowRankFactorize shrink a trained network?", ""]
    if not part["total"]:
        return lines + ["Not part of this run.", ""]
    lines += _partial(part["done"], part["total"], summary["updated_at"])
    lines += [f"The Experiment 011 `top05` architecture (grown by the Experiment 009 search) with fresh weights, "
              f"trained with a constant learning rate of {s['lr']} until it classified {s['pretrain_train_acc']:g}% of "
              f"{s['clean_check']:,} clean training images correctly. Every arm of a seed continues from that "
              f"network: {s['shrink_generations']} generations of {s['shrink_epochs']} epochs (cosine learning rate), "
              "and after each generation but the last the search applies one action of the arm's kind.", ""]
    lines += _pretrain_table(part, "80% clean training accuracy")
    lines += _image(made.get("shrink_history"), "shrink_history", "Shrinking: training history",
                    "Figure 1. Mean validation accuracy (top) and parameters (bottom) after pretraining, per arm. "
                    f"A generation has {s['shrink_epochs']} epochs; the gray lines are the generation ends, where "
                    "the search applies an action.")
    lines += _image(made.get("shrink_frontier"), "shrink_frontier", "Accuracy against parameters",
                    "Figure 2. Validation accuracy against parameters: the pretrained network (first point) and "
                    "the end of each generation, mean over seeds. A curve further left at the same height keeps "
                    "the accuracy with fewer parameters.")
    lines += _arms_table(part)
    lines += ["> [!CAPTION] Table 1. Mean over seeds with the 95% confidence interval. Test accuracy is only "
              "reported; comparisons use validation.", ""]
    lines += _paired_table(part)
    lines += ["> [!CAPTION] Table 2. Differences on the same seed (same pretrained network).", ""]
    return lines + _lowrank_log(part)


def grow_section(summary: dict, made: dict) -> list[str]:
    part, s = summary["parts"]["grow"], summary["settings"]
    lines = ["## Question 2: what did the new sizing change for each action?", ""]
    lines += ["`AddNeurons`, `WidenConv` and `DelNeurons` now offer one size per layer from the factor finder "
              "(new) instead of the earlier fixed ratios (old); their weight initialization did not change. "
              "`DelNeurons` is compared in the shrink part above.", ""]
    if not part["total"]:
        return lines + ["The grow part is not part of this run.", ""]
    lines += _partial(part["done"], part["total"], summary["updated_at"])
    lines += [f"`MinimalCifarNet` ({s['grow_channels']} channels, {s['grow_hidden']} hidden neurons) trained for "
              f"{s['grow_pretrain_epochs']} epochs, then {s['grow_generations']} generations of {s['grow_epochs']} "
              "epochs with one action of the arm's kind after each generation but the last.", ""]
    lines += _pretrain_table(part, "—")
    lines += _image(made.get("grow_history"), "grow_history", "Growing: training history",
                    "Figure 3. Mean validation accuracy (top) and parameters (bottom) per arm, old against new "
                    f"sizing, with no action as the reference. A generation has {s['grow_epochs']} epochs; the gray "
                    "lines are the generation ends.")
    lines += _arms_table(part)
    lines += ["> [!CAPTION] Table 4. Mean over seeds with the 95% confidence interval.", ""]
    lines += _paired_table(part)
    lines += ["> [!CAPTION] Table 5. Differences on the same seed (same pretrained network).", ""]
    return lines


def page(summary: dict, made: dict) -> str:
    s = summary["settings"]
    lines = ["# Experiment 018: one action type at a time, before and after", ""]
    if summary["status"] != "complete":
        lines += [f"Partial: {summary['done']} of {summary['total']} units, status `{summary['status']}`, "
                  f"updated {summary['updated_at']}.", ""]
    lines += [
        "## Purpose", "",
        "1. Does the new `LowRankFactorize` work: can it shrink an already trained network without losing much "
        "accuracy, and does it do better than `DelNeurons`?",
        "2. What did the factor finder change for each action it sizes (`AddNeurons`, `WidenConv`, "
        "`DelNeurons`: one size per layer instead of the earlier fixed ratios)?", "",
        "Method: train a network, then let the search use only one kind of action and follow the training "
        "history. Arms of the same seed start from the same trained network.", "",
        "## Setup", "",
        f"Script: `{SCRIPT}`. Run data: `{RUN_PATH}` (`shrink/units/`, `grow/units/`, `summary.json`). "
        "Snapshot: `documentation/website/data/experiments/experiment-018-action-sizing.json`.", "",
        "| | |", "| --- | --- |",
        "| Dataset | CIFAR-10: 45,000 training images (crops and flips), 5,000 held-out validation images used for "
        "every decision and comparison, the 10,000 test images only reported |",
        f"| Training | SGD, momentum {s['momentum']}, weight decay {s['weight_decay']}, batch {s['batch_size']}, "
        f"learning rate {s['lr']} |",
        f"| Search | `montecarlo_alg_2`, accuracy only, {s['simulation_time']:g} s budget, every root candidate "
        f"scored, {s['simulation_epochs']} epochs on {s['simulation_set_size']} images per score; the arm's "
        "candidates only, also in rollouts |",
        "| Old sizes | `AddNeurons` ×1.1/×1.5/×2.0, `WidenConv` ×2/×4, `DelNeurons` keep 10/50/90%, one candidate "
        "per layer and ratio |",
        "| New sizes | one candidate per layer, sized by the factor finder (ranges in `growingnn/core/config.py`) |",
        f"| Seeds | {s['seeds']} |", ""]
    lines += shrink_section(summary, made)
    lines += grow_section(summary, made)
    lines += ["## Before and after", ""]
    lines += _image(made.get("before_after"), "before_after", "New minus old per action",
                    "Figure 4. New sizing minus old sizing on the same seed, per action: final validation accuracy, "
                    "parameter change, accuracy change at each action, candidates per search and search time.")
    lines += [
        "## Limitations", "",
        "- One dataset and one start network per part; three seeds.",
        "- Every round applies one action of the arm's kind (accuracy-only score); the experiment does not show "
        "how often the full search would choose these actions among all others.",
        "- The pretrained shrink network is still improving at 80% training accuracy; the no-action arm is the "
        "reference for that.", ""]
    lines += ["## Conclusions", ""]
    if summary["status"] == "complete" and CONCLUSIONS.strip():
        lines += [CONCLUSIONS.strip(), ""]
    else:
        lines += ["Written once the run is complete; the numbers above are what the run has measured so far.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--page", type=Path, default=PAGE)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    args = parser.parse_args(argv)
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    parts, settings = summary["parts"], summary["settings"]
    made = {"shrink_history": chart_shrink_history(parts["shrink"], settings, args.assets),
            "shrink_frontier": chart_shrink_frontier(parts["shrink"], args.assets),
            "grow_history": chart_grow_history(parts["grow"], settings, args.assets),
            "before_after": chart_before_after(parts, args.assets)}
    args.snapshot.parent.mkdir(parents=True, exist_ok=True)
    args.snapshot.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    args.page.parent.mkdir(parents=True, exist_ok=True)
    args.page.write_text(page(summary, made), encoding="utf-8", newline="\n")
    print(f"status {summary['status']}: {summary['done']} of {summary['total']} units -> {args.page}")


if __name__ == "__main__":
    main()
