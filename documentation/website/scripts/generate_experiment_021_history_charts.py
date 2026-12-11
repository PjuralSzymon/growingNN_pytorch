"""Charts and data snapshot for the "How we got here" sections of the Experiment 021 report: the full growth runs
of steps 1-8 that led to the root-action filter (GroupBanFilter).

Reads only finished run files (result.json and board/metrics/training.json) under experiments/output. The scripts
of these steps were removed from the branch once the paired check replaced them (they are in commits ba31b07
and ad477ef, under their old numbers 019-026); their output folders stay,
renamed exp021_<step>_*. A run without result.json (a stopped run) is left out.

Charts (one argument picks one; no argument draws all), written as 021-history-<name>.png:
  step1        MNIST, 3 seeds: test accuracy per run and actions searched per search, no filter and type ban
  step2        CIFAR-10, 2 seeds: validation accuracy per epoch and actions searched per search
  step3        CIFAR-10: as step2, plus the place ban with one ranking (seed 1 only)
  step4        MNIST seeds 0-15: no filter, type ban, place ban with one ranking
  step5        MNIST seeds 0-15: the three arms of step4 plus the place ban ranked inside each type
  step6        CIFAR-10, 2 seeds: the place ban inside each type (CPU) against the step2 runs
  step7        MNIST seeds 16-31: no filter and the place ban inside each type
  step8        MNIST seeds 32-47: as step7
  mnist48      the 48 paired MNIST seeds of step5, step7 and step8: test accuracy by block, actions per search

Run:  python documentation/website/scripts/generate_experiment_021_history_charts.py [step1 step2 ...]
"""

from __future__ import annotations

import json
import random
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
RUNS = REPO / "experiments/output"
ASSETS = REPO / "documentation/website/app/public/assets/experiments"
DATA = REPO / "documentation/website/data/experiments/experiment-021-action-filter-history.json"

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MNIST = RUNS / "train_mnist/runs"
CIFAR = RUNS / "train_cifar10/runs"
FOLDERS = {
    "step1": MNIST / "exp021_1_group_ban_filter/v1",
    "step2": CIFAR / "exp021_2_group_ban_filter/v1",
    "step3": CIFAR / "exp021_3_place_ban_filter/v1",
    "step4": MNIST / "exp021_4_place_ban_many_seeds/v1",
    "step5": MNIST / "exp021_5_within_type_ban/v1",
    "step6": CIFAR / "exp021_6_within_type_ban/v2_cpu",
    "step7": MNIST / "exp021_7_within_type_more_seeds/v1",
    "step8": MNIST / "exp021_8_within_type_third_block/v1",
}
# arm -> (label, color, marker, line style)
ARMS = {
    "mc2": ("No filter", "#6f6e6a", "o", "--"),
    "mc2_group_ban_50": ("Type ban", "#c98a12", "s", ":"),
    "mc2_place_ban": ("Place ban, one ranking", "#8a4fc4", "^", "-."),
    "mc2_within_type": ("Place ban, inside each type", "#2a78d6", "D", "-"),
}


def results(folder: Path, arm: str) -> dict[int, dict]:
    """Finished runs of one arm, by seed."""
    out = {}
    for path in sorted((folder / arm).glob("seed_*/result.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        out[row["seed"]] = row
    return out


def training(folder: Path, arm: str, seed: int) -> list[dict]:
    """Per-epoch history of a run. Runs reused from step 2 keep it only in the step 2 folder."""
    for f in (folder, FOLDERS["step2"]):
        path = f / arm / f"seed_{seed}" / "board/metrics/training.json"
        if path.exists() and (f / arm / f"seed_{seed}" / "result.json").exists():
            return json.loads(path.read_text(encoding="utf-8"))["epochs"]
    return []


def conv_added(row: dict) -> bool:
    return any(a.startswith(("AddResConv", "AddSeqConv")) for a in row["actions_taken"])


def paired(a: list[float], b: list[float], reps: int = 20000) -> dict:
    """Mean of b - a with a bootstrap 95% interval and a sign-flip p-value (fixed seed, so the numbers repeat)."""
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(0)
    boot = sorted(st.fmean(rng.choices(d, k=len(d))) for _ in range(reps))
    mean = st.fmean(d)
    flips = sum(abs(st.fmean([x * rng.choice((-1, 1)) for x in d])) >= abs(mean) - 1e-12 for _ in range(reps))
    return {"mean": mean, "low": boot[int(0.025 * reps)], "high": boot[int(0.975 * reps) - 1], "p": flips / reps,
            "n": len(d)}


def style(ax) -> None:
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def arm_table(rows: dict[int, dict]) -> dict:
    r = [rows[s] for s in sorted(rows)]
    gen, done = sum(x["actions_generated"] for x in r), sum(x["actions_searched"] for x in r)
    return {"runs": len(r), "seeds": sorted(rows),
            "test_acc_each": [round(x["final_test_acc"] * 100, 2) for x in r],
            "test_acc": st.fmean(x["final_test_acc"] * 100 for x in r),
            "under_60": sum(x["final_test_acc"] < 0.6 for x in r),
            "no_conv_layer_added": sum(not conv_added(x) for x in r),
            "actions_generated": gen, "actions_searched": done, "cut": 1 - done / gen,
            "search_s": st.fmean(x["search_seconds"] for x in r), "run_s": st.fmean(x["seconds"] for x in r),
            "params": st.fmean(x["params_after"] for x in r)}


def mnist_arms(name: str, arms: list[str]) -> dict:
    """Left: test accuracy of every run per arm, with the arm mean. Right: mean root actions searched per search."""
    folder = FOLDERS[name]
    rows = {arm: results(folder, arm) for arm in arms}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=150, gridspec_kw={"width_ratios": [1, 1.2]})
    table = {}
    for k, arm in enumerate(arms):
        label, color, marker, ls = ARMS[arm]
        r = [rows[arm][s] for s in sorted(rows[arm])]
        acc = [x["final_test_acc"] * 100 for x in r]
        xs = [k + (j % 5 - 2) * 0.05 for j in range(len(acc))]
        ax.scatter(xs, acc, s=30, color=color, marker=marker, edgecolor="white", linewidth=0.7, zorder=3)
        ax.plot([k - 0.22, k + 0.22], [st.fmean(acc)] * 2, color=INK, lw=2, zorder=4)
        ax.annotate(f"mean {st.fmean(acc):.1f}", (k + 0.24, st.fmean(acc)), va="center", fontsize=8.5, color=INK)
        n = min(len(x["searches"]) for x in r)
        per = [st.fmean(x["searches"][i]["actions_searched"] for x in r) for i in range(n)]
        bx.plot(range(1, n + 1), per, color=color, ls=ls, lw=2, marker=marker, ms=5, mec="white",
                label=f"{label} ({len(r)} runs)")
        table[arm] = {"label": label, **arm_table(rows[arm]), "searched_per_search": per}
    ax.axhline(60, color=MUTED, lw=1, ls=":")
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([ARMS[a][0].replace(", ", ",\n") for a in arms], fontsize=8.5)
    ax.set_ylabel("Test accuracy after the last generation (%)")
    ax.set_xlim(-0.6, len(arms) - 0.4)
    bx.set_xlabel("Search number in the run")
    bx.set_ylabel("Root actions searched (mean of runs)")
    bx.set_ylim(0, None)
    bx.legend(frameon=False, fontsize=8.5)
    for a in (ax, bx):
        style(a)
    fig.tight_layout()
    fig.savefig(ASSETS / f"021-history-{name}.png")
    plt.close(fig)
    return table


def cifar_runs(name: str, arms: list[str], device: dict[str, str]) -> dict:
    """One row per seed. Left: validation accuracy per training epoch. Right: root actions searched per search."""
    folder = FOLDERS[name]
    rows = {arm: results(folder, arm) for arm in arms}
    seeds = sorted({s for r in rows.values() for s in r})
    out = {"seeds": {}, "arms": {}}
    fig, axes = plt.subplots(len(seeds), 2, figsize=(11, 3.9 * len(seeds)), dpi=150, squeeze=False)
    for row, seed in enumerate(seeds):
        ax, bx = axes[row]
        for arm in arms:
            if seed not in rows[arm]:
                continue
            r = rows[arm][seed]
            label, color, marker, ls = ARMS[arm]
            label = f"{label} ({device[arm]})"
            epochs = training(folder, arm, seed)
            ax.plot([e["globalEpoch"] for e in epochs], [e["valAcc"] * 100 for e in epochs], color=color, ls=ls,
                    lw=1.6, label=label)
            per = [s["actions_searched"] for s in r["searches"]]
            bx.plot(range(1, len(per) + 1), per, color=color, ls=ls, lw=1.8, marker=marker, ms=5, mec="white",
                    label=label)
            out["seeds"].setdefault(str(seed), {})[arm] = {
                "test_acc": r["final_test_acc"] * 100, "best_val_acc": r["best_val_acc"] * 100,
                "params": r["params_after"], "generated": r["actions_generated"], "searched": r["actions_searched"],
                "search_s": r["search_seconds"], "rollouts": sum(s["rollouts"] or 0 for s in r["searches"]),
                "searched_per_search": per, "device": device[arm]}
        ax.set_xlabel("Training epoch (20 per generation)")
        ax.set_ylabel("Validation accuracy (%)")
        ax.set_title(f"Seed {seed}: validation accuracy", fontsize=10)
        bx.set_xlabel("Search number in the run")
        bx.set_ylabel("Root actions searched")
        bx.set_ylim(0, None)
        bx.set_title(f"Seed {seed}: actions searched per search", fontsize=10)
        for a in (ax, bx):
            style(a)
            a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / f"021-history-{name}.png")
    plt.close(fig)
    for arm in arms:
        if rows[arm]:
            out["arms"][arm] = {"label": ARMS[arm][0], **arm_table(rows[arm])}
    return out


def mnist48() -> dict:
    """The 48 paired seeds of the place ban inside each type (step5 seeds 0-15, step7 16-31, step8 32-47)."""
    blocks = ("step5", "step7", "step8")
    pairs = []
    for name in blocks:
        base, filt = results(FOLDERS[name], "mc2"), results(FOLDERS[name], "mc2_within_type")
        pairs += [(name, s, base[s], filt[s]) for s in sorted(set(base) & set(filt))]
    acc0 = [b["final_test_acc"] * 100 for _, _, b, _ in pairs]
    acc1 = [f["final_test_acc"] * 100 for _, _, _, f in pairs]
    both = [(b["final_test_acc"] * 100, f["final_test_acc"] * 100) for _, _, b, f in pairs
            if conv_added(b) and conv_added(f)]
    out = {"seeds": len(pairs),
           "test_acc": {"no_filter": st.fmean(acc0), "filter": st.fmean(acc1), "median_no_filter": st.median(acc0),
                        "median_filter": st.median(acc1), "difference": paired(acc0, acc1)},
           "test_acc_both_added_conv": {"seeds": len(both), "difference": paired(*map(list, zip(*both)))},
           "under_60": {"no_filter": sum(a < 60 for a in acc0), "filter": sum(a < 60 for a in acc1)},
           "no_conv_layer_added": {"no_filter": sum(not conv_added(b) for _, _, b, _ in pairs),
                                   "filter": sum(not conv_added(f) for _, _, _, f in pairs)},
           "blocks": {}}
    for key, label in (("actions_searched", "actions"), ("search_seconds", "search_s"), ("seconds", "run_s"),
                       ("params_after", "params")):
        a, b = [x[key] for _, _, x, _ in pairs], [y[key] for _, _, _, y in pairs]
        out[label] = {"no_filter": st.fmean(a), "filter": st.fmean(b), "difference": paired(a, b)}
    for name in blocks:
        r = [(b["final_test_acc"] * 100, f["final_test_acc"] * 100) for n, _, b, f in pairs if n == name]
        out["blocks"][name] = {"seeds": len(r), "no_filter": st.fmean(x[0] for x in r),
                               "filter": st.fmean(x[1] for x in r), "difference": st.fmean(x[1] - x[0] for x in r)}
    per = {k: [] for k in ("no_filter", "filter", "filter_generated")}
    for i in range(9):
        per["no_filter"].append(st.fmean(b["searches"][i]["actions_searched"] for _, _, b, _ in pairs))
        per["filter"].append(st.fmean(f["searches"][i]["actions_searched"] for _, _, _, f in pairs))
        per["filter_generated"].append(st.fmean(f["searches"][i]["actions_generated"] for _, _, _, f in pairs))
    out["per_search"] = per

    (_, c0, m0, _), (_, c1, m1, _) = ARMS["mc2"], ARMS["mc2_within_type"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 4.8), dpi=150, gridspec_kw={"width_ratios": [1.3, 1]})
    groups = [(f"Seeds {min(s for n, s, *_ in pairs if n == name)}-{max(s for n, s, *_ in pairs if n == name)}"
               f"\n(step {name[4:]})", [(b, f) for n, _, b, f in pairs if n == name]) for name in blocks]
    groups.append((f"All {len(pairs)} seeds", [(b, f) for _, _, b, f in pairs]))
    for g, (label, items) in enumerate(groups):
        for k, (color, marker) in enumerate(((c0, m0), (c1, m1))):
            x0 = g + (k - 0.5) * 0.36
            acc = [it[k]["final_test_acc"] * 100 for it in items]
            xs = [x0 + (j % 5 - 2) * 0.03 for j in range(len(acc))]
            ax.scatter(xs, acc, s=24, color=color, marker=marker, edgecolor="white", linewidth=0.7, zorder=3,
                       label=("No filter" if k == 0 else "Place ban, inside each type") if g == 0 else None)
            mean = st.fmean(acc)
            ax.plot([x0 - 0.14, x0 + 0.14], [mean, mean], color=INK, lw=2, zorder=4)
            ax.annotate(f"{mean:.1f}", (x0, 101), ha="center", fontsize=9, color=INK)
    ax.axhline(60, color=MUTED, lw=1, ls=":")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.5)
    ax.set_ylim(10, 105)
    ax.set_ylabel("Test accuracy after generation 10 (%)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    x = range(1, 10)
    bx.plot(x, per["no_filter"], color=c0, ls="--", lw=2, marker=m0, ms=6, mec="white", label="No filter: searched")
    bx.plot(x, per["filter_generated"], color=c1, ls=":", lw=1.6, marker="s", ms=5, mec="white",
            label="Filter: generated")
    bx.plot(x, per["filter"], color=c1, lw=2.2, marker=m1, ms=6, mec="white", label="Filter: searched")
    bx.set_xticks(list(x))
    bx.set_ylim(0, None)
    bx.set_xlabel("Search number in the run")
    bx.set_ylabel(f"Root actions (mean of {len(pairs)} runs)")
    bx.legend(frameon=False, fontsize=8.5, loc="upper left")
    for a in (ax, bx):
        style(a)
    fig.tight_layout()
    fig.savefig(ASSETS / "021-history-mnist48.png")
    plt.close(fig)
    return out


GPU = {"mc2": "GPU", "mc2_group_ban_50": "GPU", "mc2_place_ban": "GPU", "mc2_within_type": "CPU"}
CHARTS = {
    "step1": lambda: mnist_arms("step1", ["mc2", "mc2_group_ban_50"]),
    "step2": lambda: cifar_runs("step2", ["mc2", "mc2_group_ban_50"], GPU),
    "step3": lambda: cifar_runs("step3", ["mc2", "mc2_group_ban_50", "mc2_place_ban"], GPU),
    "step4": lambda: mnist_arms("step4", ["mc2", "mc2_group_ban_50", "mc2_place_ban"]),
    "step5": lambda: mnist_arms("step5", list(ARMS)),
    "step6": lambda: cifar_runs("step6", ["mc2", "mc2_group_ban_50", "mc2_within_type"], GPU),
    "step7": lambda: mnist_arms("step7", ["mc2", "mc2_within_type"]),
    "step8": lambda: mnist_arms("step8", ["mc2", "mc2_within_type"]),
    "mnist48": mnist48,
}


def main(argv: list[str]) -> None:
    names = argv or list(CHARTS)
    ASSETS.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA.read_text(encoding="utf-8")) if DATA.exists() else {}
    data["sources"] = {k: str(v.relative_to(REPO)).replace("\\", "/") for k, v in FOLDERS.items()}
    for name in names:
        data[name] = CHARTS[name]()
        print(name, json.dumps(data[name], default=lambda v: round(v, 3))[:1500])
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(data, indent=1, default=lambda v: round(v, 4) if isinstance(v, float) else v),
                    encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
