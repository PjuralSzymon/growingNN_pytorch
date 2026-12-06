"""Build the Experiment 017 report (LowRankFactorize: decomposition, amount rule, training after).

Reads only the run's ``summary.json``, so it also works while the run is going (partial report).
Writes the charts, a data snapshot and the report page.
"""

from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "experiments/output/train_cifar10/runs/exp017_low_rank_factorize"
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-017-low-rank-factorize.json"
PAGE = ROOT / "documentation/website/content/experiments/experiment-017-low-rank-factorize.md"
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
METHOD_COLORS = {"svd": "#eb6834", "data_unweighted": "#8a8984", "data": "#2a78d6"}
METHOD_LABELS = {"svd": "truncated SVD (before)", "data_unweighted": "data-aware, no BatchNorm weighting",
                 "data": "data-aware (now)"}
NET_COLORS = {"vgg_s1": "#2a78d6", "vgg_s2": "#6fa8e8", "starter_deep": "#eb6834", "top01": "#1baf7a",
              "top05": "#eda100"}
ARM_COLORS = {"none": "#0b0b0b", "svd_50": "#eb6834", "data_50": "#2a78d6", "data_50_unbalanced": "#9bc1ee",
              "data_70": "#6250d6", "data_85": "#e34948"}
ARM_LABELS = {"none": "no change", "svd_50": "SVD, 50% of the layer", "data_50": "data-aware, 50%",
              "data_50_unbalanced": "data-aware, 50%, unbalanced split", "data_70": "data-aware, 70%",
              "data_85": "data-aware, 85%"}
OLD_RULE, NEW_RULE = ("svd", "train_rel_loss", 0.05), ("data", "train_kl", 0.005)

# Written after reading the complete results; shown only for a complete run.
CONCLUSIONS = """
1. **The data-aware decomposition is the better rank-r map for a trained network.** At the same rank it lost
   less test accuracy in 23–24 of 26 layers for cuts up to 65% of the layer (median at 50%: −1.54 pp against
   −3.91 pp for the truncated SVD). The BatchNorm weighting matters little in these networks. The action now
   uses it whenever a calibration batch exists.
2. **The amount rule now uses KL divergence instead of the relative loss rise.** The relative loss rise ranks
   cuts poorly (Spearman 0.81) because it depends on how well the network fits its training data: the two VGG
   networks have a training loss of 0.015, so 5% of it allowed none of their eight convolutions to be
   factorized. KL from the original predictions puts all five networks on one curve (0.98, Figure 2), on
   training and held-out images alike. With the default of 0.005 nats, 17 of 26 layers are offered and 31% of
   each network's parameters can go, at a mean immediate cost of −0.14 pp (worst −0.46 pp). The old rule
   offered 6 layers and 12%. Removing the same share of parameters, the new rule costs less immediate
   accuracy at every level (Figure 3).
3. **Training does not erase the cut.** After three epochs a 50% cut stayed 0.6–0.8 pp below the unchanged
   network, which also kept improving, and larger cuts cost more (70%: 1.3–1.9 pp, 85%: 1.9–3.9 pp). At the
   same rank the data-aware and SVD splits ended equal (difference 0.00 and 0.02 pp). The data-aware split's
   gain is the smaller immediate damage, which is what the rule and a short simulation see. Over longer
   training, what a cut costs depends on how much it removes; the score must decide whether that is worth
   it.
4. **The split between the two layers matters for training.** The balanced split (√S on each side) ended
   0.34 and 1.32 pp above the split that puts all of the scale in one layer, so the action uses it for both
   methods.

Next experiments:

- Run growth with the action on and a score that rewards fewer parameters (`weight_countW > 0`), to see how
  often the search picks it and what it does to the final accuracy-per-parameter.
- Repeat the training-after-the-cut comparison with more seeds and longer training, and on half-trained
  networks during growth.
- Input-side factorization of convolutions with few output and many input channels (`conv2` of the
  Experiment 011 networks), which the output-side form cannot shrink.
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


def is_conv(unit) -> bool:
    return unit["layer"].startswith("conv")


def spearman(xs, ys) -> float | None:
    if len(xs) < 3:
        return None

    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(order):
            r[i] = float(k)
        return r

    a, b = ranks(xs), ranks(ys)
    ma, mb = st.fmean(a), st.fmean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den if den else None


def measure_key(method: str, measure: str) -> str:
    return measure if method == "data" else f"svd_{measure}"


def apply_rule(units, method: str, measure: str, threshold: float):
    """Per layer: the largest swept saving whose measure (and every smaller one's) is within the threshold."""
    chosen = []
    for unit in units:
        best = None
        for row in sorted(unit["rows"], key=lambda r: r["saving"]):
            value = row.get(measure_key(method, measure))
            if value is None or value > threshold:
                break
            best = row
        if best is not None:
            chosen.append((unit, best))
    return chosen


def rule_outcome(units, rule) -> dict | None:
    method, measure, threshold = rule
    chosen = apply_rule(units, method, measure, threshold)
    nets = sorted({u["net"] for u in units})
    if not chosen:
        return {"layers": 0, "convs": 0, "model_saving": 0.0, "mean": None, "worst": None}
    per_net = [sum(r["model_saving"] for u, r in chosen if u["net"] == n) for n in nets]
    accs = [r[f"{method}_d_acc"] for _, r in chosen]
    return {"layers": len(chosen), "convs": sum(is_conv(u) for u, _ in chosen),
            "model_saving": st.fmean(per_net), "mean": st.fmean(accs), "worst": min(accs)}


# ----------------------------------------------------------------------------- charts


def chart_decomposition(units) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, convs, title in ((axes[0], True, "convolutions"), (axes[1], False, "dense layers")):
        group = [u for u in units if is_conv(u) == convs]
        for method in ("svd", "data_unweighted", "data"):
            savings = sorted({r["saving"] for u in group for r in u["rows"]})
            medians = [st.median([r[f"{method}_d_acc"] for u in group for r in u["rows"] if r["saving"] == s])
                       for s in savings]
            ax.plot([100 * s for s in savings], medians, marker="o", color=METHOD_COLORS[method],
                    label=METHOD_LABELS[method], linewidth=1.8)
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_title(f"{title} (n={len(group)} layers)")
        ax.set_xlabel("parameters removed from the layer (%)")
        ax.grid(axis="y")
    axes[0].set_ylabel("test accuracy change, median over layers (pp)")
    axes[1].legend(loc="lower left", fontsize=8)
    _save(fig, "017-decomposition-at-equal-rank.png")


def chart_criteria(units) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    correlations = {}
    for ax, measure, label in ((axes[0], "train_rel_loss", "relative training-loss rise"),
                               (axes[1], "train_kl", "KL from the original predictions (nats)")):
        xs, ys = [], []
        for unit in units:
            for row in unit["rows"]:
                value = row[measure]
                xs.append(value)
                ys.append(row["data_d_acc"])
                ax.scatter(max(value, 1e-5), row["data_d_acc"], s=12, alpha=0.75,
                           color=NET_COLORS.get(unit["net"], MUTED))
        rho = spearman(xs, [-y for y in ys])
        correlations[measure] = rho
        ax.set_xscale("log")
        ax.set_xlabel(f"{label}, 1000 training images")
        ax.set_title(f"rank correlation with the cost {rho:.2f}" if rho is not None else label)
        ax.grid(axis="y")
    axes[0].set_ylabel("test accuracy change (pp)")
    for net, color in NET_COLORS.items():
        axes[1].scatter([], [], color=color, label=net, s=14)
    axes[1].legend(loc="lower left", fontsize=8)
    _save(fig, "017-selection-measures.png")
    return correlations


def chart_frontier(units) -> None:
    sweeps = {"train_rel_loss": [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4],
              "train_kl": [0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05]}
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for method, measure, color, label in (("svd", "train_rel_loss", "#eb6834", "SVD + loss rise (before)"),
                                          ("data", "train_rel_loss", "#9bc1ee", "data-aware + loss rise"),
                                          ("svd", "train_kl", "#f2b48e", "SVD + KL"),
                                          ("data", "train_kl", "#2a78d6", "data-aware + KL (now)")):
        points = [rule_outcome(units, (method, measure, t)) for t in sweeps[measure]]
        points = [p for p in points if p["layers"]]
        ax.plot([100 * p["model_saving"] for p in points], [p["mean"] for p in points], marker="o",
                color=color, label=label, linewidth=1.8)
    for rule, marker in ((OLD_RULE, "s"), (NEW_RULE, "D")):
        p = rule_outcome(units, rule)
        if p["layers"]:
            ax.scatter([100 * p["model_saving"]], [p["mean"]], marker=marker, s=70, color=INK, zorder=4)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_xlabel("parameters removed per network, summed over its layers (%)")
    ax.set_ylabel("test accuracy change, mean over chosen cuts (pp)")
    ax.grid(axis="y")
    ax.legend(loc="lower left", fontsize=8)
    _save(fig, "017-rule-frontier.png")


def chart_finetune(units) -> None:
    pairs = sorted({(u["net"], u["layer"]) for u in units})
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.4 * len(pairs), 3.8), squeeze=False)
    for ax, (net, layer) in zip(axes[0], pairs):
        for unit in sorted((u for u in units if (u["net"], u["layer"]) == (net, layer)),
                           key=lambda u: list(ARM_COLORS).index(u["arm"])):
            accs = unit["test_acc_by_epoch"]
            ax.plot(range(len(accs)), accs, marker="o", color=ARM_COLORS[unit["arm"]],
                    label=ARM_LABELS[unit["arm"]], linewidth=1.6)
        ax.set_title(f"{net} {layer}")
        ax.set_xlabel("epochs of training after the change")
        ax.set_xticks(range(len(accs)))
        ax.grid(axis="y")
    axes[0][0].set_ylabel("test accuracy (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.12))
    _save(fig, "017-training-after-the-cut.png")


# ----------------------------------------------------------------------------- page


def fmt(value, spec="+.2f", empty="—"):
    return empty if value is None else format(value, spec)


def page(summary: dict, correlations: dict) -> str:
    units = summary["decomposition"]
    rules = summary["rule"]
    tunes = summary["finetune"]
    complete = summary["status"] == "complete"
    lines = ["# Experiment 017: LowRankFactorize — how to split a layer, and how much", ""]
    if not complete:
        lines += [f"Partial: {summary['done']} of {summary['total']} units, status `{summary['status']}`, "
                  f"updated {summary['updated_at']}.", ""]
    lines += [
        "## Purpose",
        "",
        "`LowRankFactorize` replaces a layer by two smaller ones (`Linear(in → r) → Linear(r → out)`, or a "
        "`k×k` convolution to `r` channels followed by a `1×1` convolution). This experiment checks each choice "
        "the action makes, on trained networks:",
        "",
        "1. **Which rank-r map**: the truncated SVD of the weights, or a data-aware decomposition that keeps the "
        "directions in which the layer's outputs vary?",
        "2. **How much**: which measure on a calibration batch should decide the rank? Until now: the largest cut "
        "whose training loss rises by at most 5%.",
        "3. **Training after the cut**: do the cut networks recover, and does the split between the two layers "
        "matter?",
        "",
        "## Setup",
        "",
        "Script: `experiments/train_cifar10_exp017_low_rank_factorize.py`. Run data: "
        "`experiments/output/train_cifar10/runs/exp017_low_rank_factorize/` (`units/`, `summary.json`). Snapshot: "
        "`documentation/website/data/experiments/experiment-017-low-rank-factorize.json`.",
        "",
        "| | |",
        "| --- | --- |",
        "| Networks | `vgg_s1`, `vgg_s2`: four 3×3 convolutions with BatchNorm (32-64-128-128 channels), dense "
        "2048→256→256→10, 20 epochs (SGD with Nesterov momentum, one-cycle learning rate up to 0.1, flips; seeds 1, "
        "2). `vgg_s1` was trained by this run; `vgg_s2` by the exploration script with the same recipe and loaded "
        "from `networks/` to save GPU time (`networks/README.txt`). `starter_deep`, `top01`, `top05`: grown networks "
        "from Experiment 011 (two convolutions, one large dense layer) |",
        "| Layers | every `Linear` and ungrouped `Conv2d` of each network |",
        "| Calibration | 1000 CIFAR-10 training images (seed 0), as `train_generations` uses; for comparison 1000 "
        "held-out images (from the first 5000 test images) |",
        "| Measurement | test accuracy on the last 5000 test images, which nothing else uses; no training unless "
        "stated |",
        f"| Training after the cut | {summary['finetune_epochs']} epochs, SGD with momentum 0.9, weight decay 5e-4, "
        f"learning rate {summary['finetune_lr']} with cosine decay to 0, fresh optimizer; every arm sees the same "
        "batches; one seed |",
        "",
        "Data-aware decomposition, with `z = W x` the layer's output without bias on the calibration batch and `D` "
        "the scale of a following BatchNorm (`|γ| / sqrt(running_var + eps)`, identity without one): keep the top-r "
        "eigenvectors `U` of `D · Cov(z) · D`, set `W' = D⁻¹ U Uᵀ D W`, and move the mean of the dropped part into "
        "the second layer's bias. Both methods split the product evenly between the two layers.",
        "",
    ]

    # ---------------- question 1
    lines += ["## 1. Which rank-r map", ""]
    if units:
        lines += [
            "![Accuracy change at equal rank](/assets/experiments/017-decomposition-at-equal-rank.png)",
            "",
            "> [!CAPTION] Figure 1. Test accuracy change when one layer is replaced by its factorization, without "
            "training, by the share of the layer's parameters removed. Median over layers; left the convolutions, "
            "right the dense layers (including the classifiers).",
            "",
            "| Parameters removed from the layer | Layers | SVD: median (pp) | Data-aware: median (pp) | Layers where "
            "data-aware is better |",
            "| --- | --- | --- | --- | --- |",
        ]
        for saving in summary["savings"]:
            rows = [r for u in units for r in u["rows"] if r["saving"] == saving]
            better = sum(r["data_d_acc"] > r["svd_d_acc"] for r in rows)
            lines.append(f"| {100 * saving:.0f}% | {len(rows)} | {st.median(r['svd_d_acc'] for r in rows):+.2f} | "
                         f"{st.median(r['data_d_acc'] for r in rows):+.2f} | {better} of {len(rows)} |")
        lines += ["", "> [!CAPTION] Table 1. Test accuracy change at equal rank (same parameter count).", ""]
    else:
        lines += ["Pending.", ""]

    # ---------------- question 2
    lines += ["## 2. How much: the rule that picks the rank", ""]
    if units:
        rows = [r for u in units for r in u["rows"]]
        cost = [-r["data_d_acc"] for r in rows]
        lines += [
            "![Selection measures against the accuracy cost](/assets/experiments/017-selection-measures.png)",
            "",
            "> [!CAPTION] Figure 2. Every trial cut of Question 1 (data-aware), measured on the 1000 training "
            "calibration images (x, log scale) against its test accuracy change (y). Left: relative rise of the "
            "training loss, the old rule's measure. Right: mean KL divergence from the original predictions.",
            "",
            "| Measure on the calibration batch | Training images | Held-out images |",
            "| --- | --- | --- |",
        ]
        for measure, label in (("rel_loss", "relative loss rise"), ("kl", "KL from the original predictions"),
                               ("changed", "share of changed predictions")):
            cells = [fmt(spearman([r[f"{src}_{measure}"] for r in rows], cost), ".3f") for src in ("train", "held")]
            lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
        lines += [
            "",
            "> [!CAPTION] Table 2. Rank correlation (Spearman) between the measure and the test accuracy cost, over "
            f"all {len(rows)} data-aware trial cuts.",
            "",
            "![Parameters removed against accuracy cost for each rule](/assets/experiments/017-rule-frontier.png)",
            "",
            "> [!CAPTION] Figure 3. Each line is one rule over a range of thresholds: for every layer, the largest "
            "cut of the sweep (20, 35, 50, 65, 80, 90%) that the measure allows. x: parameters removed per network, "
            "summed over its layers (one candidate per layer, so this is what the search could remove, not one "
            "action). y: mean test accuracy change of the chosen cuts. Square: the old rule (SVD, loss rise ≤ 5%). "
            "Diamond: the new rule (data-aware, KL ≤ 0.005 nats).",
            "",
            "| Rule | Layers offered | Convolutions offered | Removed per network | Mean accuracy change | Worst |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for label, rule in (("SVD, loss rise ≤ 5% (before)", OLD_RULE),
                            ("data-aware, loss rise ≤ 5%", ("data", "train_rel_loss", 0.05)),
                            ("SVD, KL ≤ 0.005", ("svd", "train_kl", 0.005)),
                            ("data-aware, KL ≤ 0.005 (now)", NEW_RULE)):
            o = rule_outcome(units, rule)
            lines.append(f"| {label} | {o['layers']} of {len(units)} | {o['convs']} of "
                         f"{sum(is_conv(u) for u in units)} | {100 * o['model_saving']:.1f}% | "
                         f"{fmt(o['mean'])} pp | {fmt(o['worst'])} pp |")
        lines += [
            "",
            "> [!CAPTION] Table 3. The rules on the swept cuts (coarser than the action's binary search over ranks). "
            "Parameters removed are counted for the data-aware split, which adds a bias where the layer had none. The "
            "action's minimum of 1% of the network is not applied here, so tiny layers such as `conv1` are counted.",
            "",
            "| Network | Training loss on the calibration batch | Training accuracy | Test accuracy |",
            "| --- | --- | --- | --- |",
        ]
        seen = set()
        for unit in units:
            if unit["net"] in seen:
                continue
            seen.add(unit["net"])
            lines.append(f"| `{unit['net']}` | {unit['calibration_loss']:.3f} | {unit['calibration_acc']:.1f}% | "
                         f"{unit['base_acc']:.2f}% |")
        lines += ["", "> [!CAPTION] Table 4. How well each network fits its training data. A 5% rise of a loss of "
                  "0.02 is 0.001 nats.", ""]
    else:
        lines += ["Pending.", ""]

    lines += ["### The implemented rule on each network", ""]
    if rules:
        lines += [
            "The action code with its defaults (data-aware, KL ≤ 0.005 nats, at least 20% of the layer and 1% of "
            "the network) and, for comparison, `DelNeurons` with the same budget and mean compensation. Each "
            "candidate is executed alone on the trained network.",
            "",
            "| Network | Action | Layer | Rank or neurons kept | Removed from the network | Test accuracy change |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for unit in rules:
            for a in unit["actions"]:
                amount = f"rank {a['rank']} of {a['width']}" if "rank" in a else f"{a['kept']} of {a['width']}"
                lines.append(f"| `{unit['net']}` | {a['action']} | `{a['layer']}` | {amount} | "
                             f"{100 * a['model_saving']:.1f}% | {a['d_acc']:+.2f} pp |")
        lines += ["", "> [!CAPTION] Table 5. Candidates generated by the current code, one per layer and action.", "",
                  "| Network | Generation time, LowRankFactorize | DelNeurons |", "| --- | --- | --- |"]
        for unit in rules:
            g = unit["generation_seconds"]
            lines.append(f"| `{unit['net']}` | {g['LowRankFactorize']:.1f} s | {g['DelNeurons']:.1f} s |")
        lines += ["", "> [!CAPTION] Table 6. Time to generate the candidates once (GPU shared with other runs).", ""]
    else:
        lines += ["Pending.", ""]

    # ---------------- question 3
    lines += ["## 3. Training after the cut", ""]
    if tunes:
        lines += [
            "![Test accuracy while training after the cut](/assets/experiments/017-training-after-the-cut.png)",
            "",
            "> [!CAPTION] Figure 4. Test accuracy before training (epoch 0) and after each epoch of training "
            "after the change. One seed. The first epoch at learning rate 0.02 lowers every arm, including no "
            "change.",
            "",
            "| Network, layer | Arm | Parameters | Epoch 0 | Final | Final − no change |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        by_pair = defaultdict(dict)
        for u in tunes:
            by_pair[(u["net"], u["layer"])][u["arm"]] = u
        for (net, layer), arms in by_pair.items():
            none = arms.get("none")
            for arm in ARM_COLORS:
                u = arms.get(arm)
                if u is None:
                    continue
                diff = None if none is None else u["test_acc_by_epoch"][-1] - none["test_acc_by_epoch"][-1]
                lines.append(f"| `{net}` `{layer}` | {ARM_LABELS[arm]} | {u['params']:,} | "
                             f"{u['test_acc_by_epoch'][0]:.2f}% | {u['test_acc_by_epoch'][-1]:.2f}% | "
                             f"{fmt(diff)} pp |")
        lines += ["", "> [!CAPTION] Table 7. Test accuracy after training. Differences below about 0.3 pp are "
                  "within what one seed can show.", ""]
    else:
        lines += ["Pending.", ""]

    lines += [
        "## Limitations",
        "",
        "- Five networks, all CIFAR-10, all trained to the end; the action also runs on half-trained networks "
        "during growth, which this experiment does not test.",
        "- The rule comparison (Table 3, Figure 3) uses six swept cuts per layer; the action searches all ranks.",
        "- Training after the cut: one seed, three epochs, one learning rate.",
        "- The thresholds (KL 0.005 nats) were chosen from exploration runs on the same kind of networks before "
        "this run; this run confirms them but is not an independent test set of networks.",
        "- A search with `SimulationScore(weight_countW=0.0)` still chooses a shrink only when it raises the "
        "short-run score; this experiment says nothing about how often the search picks the action.",
        "",
        "## Conclusions",
        "",
        CONCLUSIONS.strip() if complete and CONCLUSIONS.strip() else
        "Conclusions need the complete run; they are written when it ends.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    summary = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
    correlations = {}
    if summary["decomposition"]:
        chart_decomposition(summary["decomposition"])
        correlations = chart_criteria(summary["decomposition"])
        chart_frontier(summary["decomposition"])
    if summary["finetune"]:
        chart_finetune(summary["finetune"])
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    PAGE.write_text(page(summary, correlations), encoding="utf-8", newline="\n")
    print(f"status {summary['status']}: {summary['done']} of {summary['total']} units -> {PAGE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
