"""Build the Experiment 016 report (AddNeurons initialization) from the saved run files.

Reads only ``summary.json`` of the run, so it can be run while the experiment is going: a partial
summary gives a partial report. Writes the charts, a data snapshot and the report page.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "experiments/output/train_cifar10/runs/exp016_add_neurons_init"
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-016-add-neurons-initialization.json"
PAGE = ROOT / "documentation/website/content/experiments/experiment-016-add-neurons-initialization.md"
COLORS = {"none": "#8a8984", "rescale": "#eb6834", "preserve": "#2a78d6"}
LABELS = {"none": "no growth", "rescale": "rescale (AddNeurons)", "preserve": "preserve (function-preserving)"}
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
# Two-sided 95% Student t critical values by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 19: 2.093, 24: 2.064, 29: 2.045}

# Written after reading the complete results; shown only for a complete run.
CONCLUSIONS = """
**The experiment does not confirm that the function-preserving version is better.** It is better at the growth
step, and worse or equal after training, depending on the ratio.

1. **At the growth step, `preserve` loses nothing and `rescale` loses 1.8 to 6.7 pp** of test accuracy (Table 1).
   Rescaling changes the logits by 50% to 73% of their size.
2. **One epoch later the two are not separated.** `preserve` is 0.2 to 0.3 pp higher at every ratio, but all three
   confidence intervals contain zero (Table 2). `rescale` recovers its loss within one epoch.
3. **At the end of the run the answer depends on the ratio.** `rescale` is higher at ×1.1 (0.67 pp, 8 of 10 seeds)
   and at ×1.5 (1.33 pp, 10 of 10 seeds). `preserve` is higher at ×2.0 (0.44 pp, 8 of 10 seeds).
4. **The training loss moves the same way as test accuracy.** At ×1.5 `rescale` ends with a training loss of 0.492
   and `preserve` with 0.544; at ×2.0 it is 0.592 against 0.521. So the difference is in how well the grown network
   trains in the 5 epochs after each step, not in generalization.
5. **Growing helped in every arm** compared with no growth (+0.2 to +1.9 pp at the end), most with `rescale` ×1.5.

Not explained by this experiment: why `preserve` trains more slowly at ×1.1 and ×1.5, and why `rescale` is worst
at ×2.0 although it is best at ×1.5. The loss at the growth step is also not monotonic in the ratio
(−4.4, −1.8, −6.7 pp).

Useful next experiments:

- The same comparison with 20 or more epochs after each growth step, to see whether `preserve` catches up or
  stays behind.
- `preserve` with small random outgoing weights instead of zeros, and with new incoming weights scaled to the
  old neurons' norm, to test whether the new neurons start learning too slowly.
- One growth step of one layer (a single AddNeurons action) on the trained Experiment 011 networks, and the two
  versions inside `train_generations` with the search choosing the actions.
"""

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": GRID, "font.size": 9.5, "legend.frameon": False,
})


def _save(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def interval(stats: dict | None) -> float | None:
    """Half-width of the 95% confidence interval of a mean of paired differences."""
    if not stats or stats["sd"] is None or stats["n"] - 1 not in T95:
        return None
    return T95[stats["n"] - 1] * stats["sd"] / math.sqrt(stats["n"])


def fmt(stats: dict | None, digits: int = 2, sign: bool = False) -> str:
    if not stats:
        return "—"
    spec = f"{'+' if sign else ''}.{digits}f"
    text = format(stats["mean"], spec)
    return text if stats["sd"] is None else f"{text} ± {stats['sd']:.{digits}f}"


def curves_chart(summary: dict) -> None:
    settings = summary["settings"]
    arms = {a["arm"]: a for a in summary["arms"] if a.get("mean_test_acc_by_epoch")}
    ratios = settings["ratios"]
    fig, axes = plt.subplots(1, len(ratios), figsize=(4.4 * len(ratios), 3.6), sharey=True, squeeze=False)
    first = max(0, settings["base_epochs"] - 3)
    for ax, ratio in zip(axes[0], ratios):
        for method in ("none", "rescale", "preserve"):
            arm = arms.get("none" if method == "none" else f"{method}_x{ratio}")
            if not arm:
                continue
            values = arm["mean_test_acc_by_epoch"]
            ax.plot(range(first + 1, len(values) + 1), values[first:], color=COLORS[method], marker="o",
                    markersize=3, linewidth=1.6, label=f"{LABELS[method]} (n={len(arm['seeds'])})")
        for growth in range(settings["growths"]):
            ax.axvline(settings["base_epochs"] + growth * settings["epochs_per_growth"] + 0.5,
                       color=MUTED, linestyle=":", linewidth=1)
        ax.set_title(f"growth ×{ratio} per step")
        ax.set_xlabel("epoch")
        ax.grid(axis="y")
    axes[0][0].set_ylabel("test accuracy (%)")
    axes[0][0].legend(loc="upper left", fontsize=8)
    _save(fig, "016-test-accuracy-by-epoch.png")


def effect_chart(summary: dict) -> None:
    metrics = [("test_acc_change_at_growth", "right after growth\n(no training)"),
               ("test_acc_after_1_epoch_vs_before", "one epoch after growth"),
               ("final_test_acc", "end of run")]
    paired = summary["paired_preserve_minus_rescale"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.4), squeeze=False)
    for ax, (name, title) in zip(axes[0], metrics):
        for i, entry in enumerate(paired):
            stats = entry["metrics"].get(name)
            if not stats:
                continue
            ax.scatter([i] * stats["n"], stats["values"], color=MUTED, s=14, alpha=0.6, zorder=2)
            half = interval(stats)
            ax.errorbar([i], [stats["mean"]], yerr=None if half is None else [[half], [half]], color=COLORS["preserve"],
                        marker="D", markersize=7, capsize=5, linewidth=1.8, zorder=3)
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_xticks(range(len(paired)), [f"×{e['ratio']}" for e in paired])
        ax.set_xlim(-0.6, len(paired) - 0.4)
        ax.set_title(title)
        ax.set_xlabel("growth per step")
        ax.grid(axis="y")
    axes[0][0].set_ylabel("test accuracy, preserve − rescale (pp)")
    _save(fig, "016-preserve-minus-rescale.png")


def page(summary: dict) -> str:
    s = summary["settings"]
    complete = summary["status"] == "complete"
    total_epochs = s["base_epochs"] + s["growths"] * s["epochs_per_growth"]
    lines = ["# Experiment 016: AddNeurons initialization — weight rescaling or function-preserving", ""]
    if not complete:
        lines += [f"Partial: {summary['done']} of {summary['total']} units (seed × arm), status "
                  f"`{summary['status']}`, updated {summary['updated_at']}.", ""]
    lines += [
        "## Purpose",
        "",
        "AddNeurons widens a dense layer by blending the old weights into the wider matrix (quasi-identity "
        "**rescaling**, `resize_layer_output`). The alternative keeps every old weight in place, gives the new "
        "neurons random incoming weights and zero weights where they are read (**preserve**, `grow_layer_output` in "
        "the experiment script), so the network's output does not change at the growth step. Commit `1cb211c` "
        "switched AddNeurons to preserve; after this experiment the switch was undone and AddNeurons kept the "
        "rescaling.",
        "",
        "Questions:",
        "",
        "1. How much accuracy does each version lose at the growth step itself?",
        "2. After training continues, which version reaches higher test accuracy: one epoch later (what a short "
        "simulation sees) and at the end of the run?",
        "3. Does growing help at all compared with not growing?",
        "",
        "## Setup",
        "",
        "Script: `experiments/train_cifar10_exp016_add_neurons_init.py`. Run data: "
        "`experiments/output/train_cifar10/runs/exp016_add_neurons_init/` (`units/`, `summary.json`). "
        "Snapshot: `documentation/website/data/experiments/experiment-016-add-neurons-initialization.json`.",
        "",
        "| | |",
        "| --- | --- |",
        "| Dataset | CIFAR-10, 50,000 training images, horizontal flips; accuracy on the 10,000 test images "
        "(never used for training or for choosing anything) |",
        f"| Network | `Conv 3→16` + BN + ReLU + pool, `Conv 16→32` + ReLU + pool, `Linear 2048→{s['width']}` + ReLU, "
        f"`Linear {s['width']}→{s['width']}` + ReLU, `Linear {s['width']}→10` |",
        f"| Schedule | {s['base_epochs']} base epochs, then {s['growths']} growth steps, each followed by "
        f"{s['epochs_per_growth']} epochs ({total_epochs} epochs) |",
        "| Growth step | both dense hidden layers grow by the same ratio |",
        f"| Tested | method (`rescale`, `preserve`) × ratio ({', '.join('×' + str(r) for r in s['ratios'])}), "
        "and `none` (no growth) |",
        f"| Fixed | SGD, learning rate {s['lr']}, momentum 0.9, weight decay 5e-4, batch {s['batch_size']}; "
        "a new optimizer at every growth point in every arm, as in `train_generations` |",
        f"| Seeds | {len(s['seeds'])} ({', '.join(map(str, s['seeds']))}) |",
        "",
        "The comparison is paired. Each seed trains one base network; every arm of that seed starts from that "
        "checkpoint and sees the same batches in the same order. Arms differ only in the growth step, so differences "
        "are reported per seed as `preserve − rescale`.",
        "",
        "## Results",
        "",
        "![Mean test accuracy by epoch for each growth ratio](/assets/experiments/016-test-accuracy-by-epoch.png)",
        "",
        "> [!CAPTION] Figure 1. Mean test accuracy over seeds after each epoch, one panel per growth ratio. Dotted "
        "lines mark the growth steps. The gray line (no growth) is the same in all panels.",
        "",
        "| Arm | Seeds | Final parameters | Output change at growth (relative) | Test acc. change at growth (pp) | "
        "Test acc. one epoch after vs before growth (pp) | Final test acc. (%) | Best test acc. (%) | "
        "Final training loss |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm in summary["arms"]:
        params = "—" if arm["final_params"] is None else f"{arm['final_params']:,}"
        lines.append(
            f"| `{arm['arm']}` | {len(arm['seeds'])} | {params} | {fmt(arm['relative_logit_change'], 3)} | "
            f"{fmt(arm['test_acc_change_at_growth'], 2, True)} | "
            f"{fmt(arm['test_acc_after_1_epoch_vs_before'], 2, True)} | {fmt(arm['final_test_acc'])} | "
            f"{fmt(arm['best_test_acc'])} | {fmt(arm['final_train_loss'], 3)} |")
    lines += [
        "",
        "> [!CAPTION] Table 1. Mean ± standard deviation over seeds. \"Output change\" is the mean absolute change of "
        "the logits on 5,000 training images divided by their mean absolute value, averaged over the growth steps. "
        "Changes at growth are averaged over the growth steps of a run. Training loss is the running mean of the "
        "last epoch.",
        "",
        "![Paired difference preserve minus rescale](/assets/experiments/016-preserve-minus-rescale.png)",
        "",
        "> [!CAPTION] Figure 2. Test accuracy of `preserve` minus `rescale` on the same seed, in percentage points. "
        "Gray dots are seeds, the diamond is the mean, bars are the 95% confidence interval of the mean (paired, "
        "Student t). Above zero means `preserve` is better.",
        "",
        "| Ratio | Seeds | At growth (pp) | One epoch after (pp) | Mean over all epochs after base (pp) | "
        "Final test acc. (pp) | Seeds where preserve is higher at the end |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    def cell(stats):
        if not stats:
            return "—"
        half = interval(stats)
        return f"{stats['mean']:+.2f}" + ("" if half is None else f" [{stats['mean'] - half:+.2f}, {stats['mean'] + half:+.2f}]")

    for entry in summary["paired_preserve_minus_rescale"]:
        m = entry["metrics"]
        final = m.get("final_test_acc")
        wins = "—" if not final else f"{final['preserve_higher']} of {final['n']}"
        lines.append(
            f"| ×{entry['ratio']} | {len(entry['seeds'])} | {cell(m.get('test_acc_change_at_growth'))} | "
            f"{cell(m.get('test_acc_after_1_epoch_vs_before'))} | {cell(m.get('mean_test_acc_after_base'))} | "
            f"{cell(final)} | {wins} |")
    lines += [
        "",
        "> [!CAPTION] Table 2. `preserve − rescale`, mean over seeds with the 95% confidence interval in brackets. "
        "An interval that contains zero means the experiment does not separate the two versions on that measure.",
        "",
        "## Limitations",
        "",
        "- One dataset, one small network, dense layers only, a fixed learning rate and a fixed growth schedule. "
        "The growth steps are scripted; no search chooses them.",
        "- Both dense layers grow together, so the two versions are compared on a larger change than a single "
        "AddNeurons action.",
        f"- Each growth step is followed by only {s['epochs_per_growth']} epochs, and the run ends "
        f"{s['epochs_per_growth']} epochs after the last growth.",
        "- Test accuracy is used only for reporting; there is no separate validation split in this experiment.",
        "",
        "## Conclusions",
        "",
        CONCLUSIONS.strip() if complete and CONCLUSIONS.strip() else
        "Conclusions need all seeds; they are written when the run is complete.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    summary = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
    curves_chart(summary)
    effect_chart(summary)
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    PAGE.write_text(page(summary), encoding="utf-8", newline="\n")
    print(f"status {summary['status']}: {summary['done']} of {summary['total']} units -> {PAGE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
