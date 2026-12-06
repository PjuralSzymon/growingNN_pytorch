"""Build the Experiment 019 report (shrinking a trained network when the search may stop).

Reads only the run's ``summary.json``, so it also works while the run is going (partial report).
Writes the charts, a data snapshot and the report page. It never imports the experiment script.

Usage: python documentation/website/scripts/generate_experiment_019_report.py [--run RUN_DIR]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "experiments/output/train_cifar10/runs/exp019_shrink_with_stop"
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-019-shrink-with-stop.json"
PAGE = ROOT / "documentation/website/content/experiments/experiment-019-shrink-with-stop.md"
SCRIPT = "experiments/train_cifar10_exp019_shrink_with_stop.py"
RUN_PATH = "experiments/output/train_cifar10/runs/exp019_shrink_with_stop/"
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
ACTION_COLORS = {"lowrank": "#6250d6", "del": "#eb6834", "both": "#1baf7a"}
ACTION_LABELS = {"lowrank": "LowRankFactorize", "del": "DelNeurons", "both": "both"}
GROUP_LABELS = {"forced": "forced (no keep, accuracy only)", "w10": "keep, size weight 0.1",
                "w50": "keep, size weight 0.5"}
CHARTS = {"history": "019-history.png", "frontier": "019-accuracy-vs-parameters.png"}

# Written after reading the complete results; shown only for a complete run.
CONCLUSIONS = ""

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "xtick.color": MUTED, "ytick.color": MUTED,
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


def _split(arm: str) -> tuple[str, str]:
    """'lowrank_w10' -> ('lowrank', 'w10'); 'none' -> ('none', '')."""
    action, _, group = arm.partition("_")
    return action, group


def arm_label(arm: str) -> str:
    action, group = _split(arm)
    if action == "none":
        return "no action"
    setting = "forced" if group == "forced" else f"keep, w = {int(group[1:]) / 100:g}"  # 'w10' -> 0.1
    return f"{ACTION_LABELS.get(action, action)}, {setting}"


def _color(arm: str) -> str:
    return ACTION_COLORS.get(_split(arm)[0], INK)


def _save(fig, assets: Path, key: str) -> None:
    assets.mkdir(parents=True, exist_ok=True)
    fig.savefig(assets / CHARTS[key], dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def mean_rounds(runs: list[dict]) -> list[dict]:
    """Start and end of every generation, mean over the runs (validation %, parameters)."""
    if not runs:
        return []
    count = min(len(r["rounds"]) for r in runs)
    points = [{"val": statistics.fmean(r["start"]["val"] for r in runs),
               "params": statistics.fmean(r["start"]["params"] for r in runs)}]
    return points + [{"val": statistics.fmean(r["rounds"][g]["val"] for r in runs),
                      "params": statistics.fmean(r["rounds"][g]["params"] for r in runs)} for g in range(count)]


# ----------------------------------------------------------------------------- charts


def chart_history(summary: dict, assets: Path) -> bool:
    """One column per group (forced, w = 0.1, w = 0.5), each with no action as the reference."""
    s = summary["settings"]
    epochs, generations = s["epochs"], s["generations"]
    by = {a["arm"]: a for a in summary["arms"] if a["mean_val_by_epoch"]}
    starts = {arm: mean_rounds([r for r in summary["runs"] if r["arm"] == arm])[:1] for arm in by}
    panels = [(group, [a for a in by if _split(a)[1] == group]) for group in GROUP_LABELS]
    panels = [(group, arms) for group, arms in panels if arms]
    if not panels:
        return False
    fig, axes = plt.subplots(2, len(panels), figsize=(4.6 * len(panels), 6.2), sharex=True, sharey="row",
                             squeeze=False)
    total = epochs * generations
    for col, (group, arms) in enumerate(panels):
        top, bottom = axes[0][col], axes[1][col]
        for arm in (["none"] if "none" in by else []) + arms:
            val, params = by[arm]["mean_val_by_epoch"], by[arm]["mean_params_by_epoch"]
            start = starts[arm][0]
            xs = list(range(len(val) + 1))
            style = {"color": _color(arm), "lw": 1.4, "ls": ":" if arm == "none" else "-"}
            top.plot(xs, [start["val"]] + val, label=f"{arm_label(arm)} (n={len(by[arm]['seeds'])})", **style)
            bottom.plot(xs, [start["params"]] + params, **style)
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
        top.set_title(GROUP_LABELS[group], pad=28)
        top.legend(fontsize=7, loc="lower left")
        bottom.set_yscale("log")
        bottom.set_xlabel("epoch after pretraining")
    axes[0][0].set_ylabel("validation accuracy (%)")
    axes[1][0].set_ylabel("parameters (log scale)")
    fig.tight_layout()
    _save(fig, assets, "history")
    return True


def chart_frontier(summary: dict, assets: Path) -> bool:
    """Accuracy against parameters through the generations, one panel per group."""
    runs_by = {}
    for run in summary["runs"]:
        runs_by.setdefault(run["arm"], []).append(run)
    panels = [(group, [a for a in runs_by if _split(a)[1] == group]) for group in GROUP_LABELS]
    panels = [(group, arms) for group, arms in panels if arms]
    if not panels:
        return False
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.0), sharex=True, sharey=True,
                             squeeze=False)
    for ax, (group, arms) in zip(axes[0], panels):
        for arm in (["none"] if "none" in runs_by else []) + arms:
            points = mean_rounds(runs_by[arm])
            ax.plot([p["params"] for p in points], [p["val"] for p in points], marker="o", ms=3, lw=1.2,
                    color=_color(arm), ls=":" if arm == "none" else "-",
                    label=f"{arm_label(arm)} (n={len(runs_by[arm])})")
            # Each run's final network.
            ax.scatter([r["final_params"] for r in runs_by[arm]], [r["final_val"] for r in runs_by[arm]],
                       s=14, color=_color(arm), alpha=0.45, zorder=3)
        ax.set_xscale("log")
        ax.set_title(GROUP_LABELS[group])
        ax.set_xlabel("parameters (log scale)")
        ax.grid(True)
        ax.legend(fontsize=7, loc="lower right")
    axes[0][0].set_ylabel("validation accuracy (%)")
    fig.tight_layout()
    _save(fig, assets, "frontier")
    return True


# ----------------------------------------------------------------------------- page


def _image(made: bool, key: str, alt: str, caption: str) -> list[str]:
    if not made:
        return ["Pending: no finished arm yet.", ""]
    return [f"![{alt}](/assets/experiments/{CHARTS[key]})", "", f"> [!CAPTION] {caption}", ""]


def _pretrain_table(summary: dict) -> list[str]:
    if not summary["pretrain"]:
        return ["Pending: no pretrained network yet.", ""]
    lines = ["| Seed | Epochs | 80% clean training accuracy | Validation (%) | Test (%) | Parameters |",
             "| ---: | ---: | --- | ---: | ---: | ---: |"]
    for unit in summary["pretrain"]:
        reached = unit.get("reached_at_epoch")
        lines.append(f"| {unit['seed']} | {len(unit['epochs'])} | {'epoch ' + str(reached) if reached else 'not reached'} "
                     f"| {unit['val']:.2f} | {unit['test']:.2f} | {unit['params']:,} |")
    return lines + ["", "> [!CAPTION] Table 1. The pretrained network of each seed, where every arm of that "
                    "seed starts.", ""]


def _arms_table(summary: dict) -> list[str]:
    lines = ["| Arm | Runs | Final validation (%) | Final test (%) | Final parameters | Parameter change (%) | "
             "Cuts | Keeps | Accuracy change at a cut (pp) | Cuts by layer (all runs) |",
             "| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for arm in summary["arms"]:
        n = len(arm["seeds"])
        if not n:
            continue
        layers = ", ".join(f"{k} {v}" for k, v in sorted(arm["cuts_by_layer"].items(), key=lambda kv: -kv[1]))
        lines.append(f"| {arm_label(arm['arm'])} | {n} | {fmt_stats(arm['final_val'], '.2f', runs=n)} | "
                     f"{fmt_stats(arm['final_test'], '.2f', runs=n)} | {fmt_stats(arm['final_params'], ',.0f', runs=n)} | "
                     f"{fmt_stats(arm['param_change'], '+.1f', 100.0, runs=n)} | {fmt_stats(arm['cuts'], '.1f', runs=n)} | "
                     f"{fmt_stats(arm['keeps'], '.1f', runs=n)} | {fmt_stats(arm['change_at_action'], runs=n)} | "
                     f"{layers or '—'} |")
    return lines + ["", "> [!CAPTION] Table 2. Mean over seeds with the 95% confidence interval. A cut is an "
                    "applied action; a keep is a search that chose to keep the network. Test accuracy is only "
                    "reported; comparisons use validation.", ""]


def _paired_table(summary: dict) -> list[str]:
    rows = [p for p in summary["paired"] if p["seeds"]]
    if not rows:
        return []
    lines = ["| Comparison (a − b) | Pairs | Final validation (pp) | Final test (pp) | Final parameters | "
             "Parameter change (pp of start) |", "| --- | ---: | --- | --- | --- | --- |"]
    for p in rows:
        n = len(p["seeds"])
        lines.append(f"| {arm_label(p['a'])} − {arm_label(p['b'])} | {n} | {fmt_stats(p['final_val'], runs=n)} | "
                     f"{fmt_stats(p['final_test'], runs=n)} | {fmt_stats(p['final_params'], '+,.0f', runs=n)} | "
                     f"{fmt_stats(p['param_change'], '+.1f', 100.0, runs=n)} |")
    return lines + ["", "> [!CAPTION] Table 3. Differences on the same seed (same pretrained network), mean with "
                    "the 95% confidence interval.", ""]


def _short(decision: dict) -> str:
    """'LR linear 64', 'Del linear 0.42' or 'keep'."""
    if decision["action_type"] == "Keep":
        return "keep"
    if decision["action"] is None:
        return "no candidate"
    short = {"LowRankFactorize": "LR", "DelNeurons": "Del"}.get(decision["action_type"], decision["action_type"])
    text = decision["action"]
    value = text[text.rfind(",") + 1:].strip(" ])").strip() if "," in text else ""
    return f"{short} {decision['layer']} {value}".strip()


def _measured_cost(decision: dict) -> float | None:
    """What the search measured for the chosen cut against keep: keep's accuracy minus the cut's (pp),
    from the finalist measurements when both have them, else from the search's own measurements."""
    rows = {r["action"]: r for r in decision.get("candidate_rows", [])}
    keep, cut = rows.get("Keep"), rows.get(decision["action"])
    if not keep or not cut or not decision["executed"]:
        return None
    key = "finalist_accuracy" if keep.get("finalist_accuracy") is not None and cut.get(
        "finalist_accuracy") is not None else "accuracy"
    return None if keep.get(key) is None or cut.get(key) is None else keep[key] - cut[key]


def _step_log(summary: dict) -> list[str]:
    runs = [r for r in summary["runs"] if r["arm"] != "none"]
    if not runs:
        return []
    lines = ["| Arm | Seed | Decisions after generations 0, 1, ... | Final parameters | Final validation (%) | "
             "Measured cost of the cuts (pp) |", "| --- | ---: | --- | ---: | ---: | --- |"]
    for run in sorted(runs, key=lambda r: (list(summary["settings"]["arms"]).index(r["arm"]), r["seed"])):
        costs = [_measured_cost(d) for d in run["decisions"]]
        costs = [f"{c:+.1f}" for c in costs if c is not None]
        lines.append(f"| {arm_label(run['arm'])} | {run['seed']} | {'; '.join(_short(d) for d in run['decisions'])} | "
                     f"{run['final_params']:,} | {run['final_val']:.2f} | {', '.join(costs) or '—'} |")
    return lines + ["", "> [!CAPTION] Table 4. Every search decision per run (LR: LowRankFactorize layer and "
                    "rank; Del: DelNeurons layer and share of neurons kept). Measured cost: keep's accuracy minus "
                    "the chosen cut's in the search's own measurement (the finalist step on the whole validation "
                    "set where both were finalists), for arms with keep.", ""]


def page(summary: dict, made: dict) -> str:
    s = summary["settings"]
    lines = ["# Experiment 019: shrinking that can stop", ""]
    if summary["status"] != "complete":
        lines += [f"Partial: {summary['done']} of {summary['total']} units, status `{summary['status']}`, "
                  f"updated {summary['updated_at']}.", ""]
    lines += [
        "## Purpose", "",
        "In Experiment 018 every round had to apply a shrink action and the score ignored size, so no arm could "
        "stop: `LowRankFactorize` ended at 61% validation with 34,342 parameters. Here the search also gets a "
        "*keep* candidate (the network as it is, measured like every other candidate) and a score that counts "
        "parameters, so a cut is taken only when its size pays for its measured accuracy cost.", "",
        "1. With keep allowed and size in the score, where does shrinking stop, and how much accuracy does the "
        "network keep at that size? Does `LowRankFactorize` or `DelNeurons` give the better accuracy for the "
        "parameters it leaves?",
        "2. Does the search leave out the cuts that were harmful in Experiment 018 (`LowRankFactorize` on the "
        "small convolutions and the classifier, and at very low ranks)?",
        "3. Which shrink action does the search choose when it has both?", "",
        "## Setup", "",
        f"Script: `{SCRIPT}`. Run data: `{RUN_PATH}` (`units/`, `summary.json`). Snapshot: "
        "`documentation/website/data/experiments/experiment-019-shrink-with-stop.json`.", "",
        "| | |", "| --- | --- |",
        "| Dataset | CIFAR-10: 45,000 training images (crops and flips), 5,000 held-out validation images used for "
        "every decision and comparison, the 10,000 test images only reported |",
        f"| Start network | Experiment 018's: the Experiment 011 `top05` architecture with fresh weights, trained "
        f"with a constant learning rate of {s['lr']} until it classified {s['pretrain_train_acc']:g}% of "
        f"{s['clean_check']:,} clean training images correctly; one per seed, shared by all arms of the seed |",
        f"| Arms | {s['generations']} generations of {s['epochs']} epochs (cosine learning rate); one search after "
        "each generation but the last |",
        f"| Training | SGD, momentum {s['momentum']}, weight decay {s['weight_decay']}, batch {s['batch_size']} |",
        f"| Search | `montecarlo_alg_2` with the finalist step, {s['simulation_time']:g} s budget, every root "
        f"candidate scored, {s['simulation_epochs']} epochs on {s['simulation_set_size']} Moderate-sampled images "
        "per score; the arm's candidates only, also in rollouts |",
        "| Score | (accuracy + w · size) / (1 + w), size = 1 / (1 + parameters / 1,000,000); w = 0 for the forced "
        "arms, 0.1 or 0.5 for the arms with keep |",
        f"| Seeds | {s['seeds']} |", "",
        "What a cut may cost: the first large cut (656,730 to about 230,000 parameters) raises the size term from "
        "0.60 to 0.81, so it wins at w = 0.1 if it loses less than about 2 pp of measured accuracy, at w = 0.5 "
        "less than about 10 pp. A cut of 8,000 parameters may cost 0.05 or 0.25 pp.", "",
        "## Pretraining", ""]
    lines += _pretrain_table(summary)
    lines += ["## Results", ""]
    lines += _image(made.get("history"), "history", "Training history per group",
                    "Figure 1. Mean validation accuracy (top) and parameters (bottom, log scale) after "
                    f"pretraining, per arm; no action (dotted) in every panel. A generation has {s['epochs']} "
                    "epochs; the gray lines are the generation ends, where the search may cut.")
    lines += _image(made.get("frontier"), "frontier", "Accuracy against parameters",
                    "Figure 2. Validation accuracy against parameters: the pretrained network (first point) and the "
                    "end of each generation, mean over seeds; dots are the final networks of single runs. A curve "
                    "further left at the same height keeps the accuracy with fewer parameters.")
    lines += _arms_table(summary)
    lines += _paired_table(summary)
    lines += _step_log(summary)
    lines += [
        "## Limitations", "",
        "- One dataset, one start network and three seeds.",
        "- The score's size term has one fixed scale (1,000,000 parameters); other networks would need another "
        "scale or weight.",
        "- The search measures each candidate after a few epochs on 2,000 images; a cut whose cost only shows "
        "after longer training is not seen.", ""]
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
    made = {"history": chart_history(summary, args.assets), "frontier": chart_frontier(summary, args.assets)}
    args.snapshot.parent.mkdir(parents=True, exist_ok=True)
    args.snapshot.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    args.page.parent.mkdir(parents=True, exist_ok=True)
    args.page.write_text(page(summary, made), encoding="utf-8", newline="\n")
    print(f"status {summary['status']}: {summary['done']} of {summary['total']} units -> {args.page}")


if __name__ == "__main__":
    main()
