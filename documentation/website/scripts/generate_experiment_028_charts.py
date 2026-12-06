"""Charts and data snapshot for Experiment 028: the root-action filter (GroupBanFilter), paired searches on CIFAR-10.

Reads only the finished unit files of the run (experiments/output/train_cifar10/runs/exp028_filter_paired/v1_cpu):
reference/seed_<s>/result.json, searches/seed_<s>/gen_<g>/<arm>.json and checks/seed_<s>/gen_<g>.json. It does not
import the experiment script. The arm recent_40 ran in v1_cpu but its filter was removed afterwards; it is drawn
as "removed" so the report can show why.

Charts (one argument picks one; no argument draws all):
  search     actions searched, search time and visits per searched action, per arm
  accuracy   accuracy change of each filter's choice against the no-filter repeat's choice, 95% intervals
  states     actions searched and search time at each saved state, mean of the seeds

Run:  python documentation/website/scripts/generate_experiment_028_charts.py [search|accuracy|states ...]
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
RUN = REPO / "experiments/output/train_cifar10/runs/exp028_filter_paired/v1_cpu"
ASSETS = REPO / "documentation/website/app/public/assets/experiments"
DATA = REPO / "documentation/website/data/experiments/experiment-028-action-filter.json"

INK, GRID = "#0b0b0b", "#e4e3df"
SEEDS = (1, 2, 3)
BASELINE = "no_filter_repeat"
# arm -> (label, color, marker)
ARMS = {
    "no_filter_repeat": ("No filter", "#6f6e6a", "o"),
    "within_type": ("Group ban,\nwithin type (default)", "#2a78d6", "D"),
    "place_ban": ("Group ban,\none ranking (0.4)", "#1f9e74", "s"),
    "recent_40": ("Recent score 40%\n(removed)", "#c4432f", "^"),
}
FILTERS = [a for a in ARMS if a != BASELINE]
METRICS = {"train_acc": "Training accuracy", "val_acc_last2": "Validation accuracy\n(mean of last 2 epochs)",
           "test_acc": "Test accuracy"}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def searches() -> list[dict]:
    return [read(p) for s in SEEDS for p in sorted((RUN / "searches" / f"seed_{s}").glob("gen_*/*.json"))]


def checks() -> list[dict]:
    return [read(p) for s in SEEDS for p in sorted((RUN / "checks" / f"seed_{s}").glob("gen_*.json"))]


def interval(values: list[float], reps: int = 20000) -> dict:
    """Mean with a bootstrap 95% interval (fixed seed, the same rule as the experiment's summary)."""
    rng = random.Random(0)
    boot = sorted(st.fmean(rng.choices(values, k=len(values))) for _ in range(reps))
    return {"n": len(values), "mean": st.fmean(values), "low": boot[int(0.025 * reps)],
            "high": boot[int(0.975 * reps) - 1]}


def style(ax) -> None:
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def chart_search() -> dict:
    """Three panels, one bar per arm over all 27 searches: share of generated actions searched, total search
    time, and mean visits per searched action."""
    rows = searches()
    table = {}
    for arm in ARMS:
        mine = [r for r in rows if r["arm"] == arm]
        generated, searched = sum(r["actions_generated"] for r in mine), sum(r["actions_searched"] for r in mine)
        table[arm] = {"searches": len(mine), "actions_generated": generated, "actions_searched": searched,
                      "share_searched": searched / generated,
                      "search_minutes": sum(r["search_seconds"] for r in mine) / 60,
                      "rollouts": sum(r["rollouts"] for r in mine),
                      "mean_visits": st.fmean(r["mean_visits"] for r in mine if r["mean_visits"]),
                      "reference_choice_cut": sum(not r["reference_chosen_kept"] for r in mine),
                      "same_choice_as_reference": sum(r["same_as_reference"] for r in mine)}
    base = table[BASELINE]["search_minutes"]
    for arm in ARMS:
        table[arm]["time_saved"] = 1 - table[arm]["search_minutes"] / base
    panels = [("share_searched", lambda v: v * 100, "Root actions searched\n(% of generated)", "{:.0f}%"),
              ("search_minutes", lambda v: v, "Total search time, 27 searches\n(minutes)", "{:.0f}"),
              ("mean_visits", lambda v: v, "Visits per searched action\n(mean)", "{:.1f}")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=150)
    for ax, (k, f, ylabel, fmt) in zip(axes, panels):
        for i, (arm, (label, color, _)) in enumerate(ARMS.items()):
            v = f(table[arm][k])
            ax.bar(i, v, width=0.62, color=color, alpha=0.85 if arm != "recent_40" else 0.35, edgecolor=color)
            ax.annotate(fmt.format(v), (i, v), xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=8.5, color=INK)
        ax.set_xticks(range(len(ARMS)))
        ax.set_xticklabels([v[0] for v in ARMS.values()], fontsize=7)
        ax.set_ylabel(ylabel)
        style(ax)
    fig.suptitle("Experiment 028: the same 27 searches (3 seeds x 9 saved states) with and without a filter",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(ASSETS / "028-search.png")
    plt.close(fig)
    return table


def chart_accuracy() -> dict:
    """Mean change (points) of each filter's chosen action against the no-filter repeat's, after one generation
    of training from the same saved model with the same seed; whiskers are bootstrap 95% intervals."""
    rows = checks()
    table = {}
    fig, axes = plt.subplots(1, len(METRICS), figsize=(14, 4.2), dpi=150, sharey=True)
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for i, arm in enumerate(FILTERS):
            label, color, marker = ARMS[arm]
            d = [100 * (c["outcomes"][c["chosen_by_arm"][arm]][metric]
                        - c["outcomes"][c["chosen_by_arm"][BASELINE]][metric]) for c in rows]
            iv = interval(d)
            table.setdefault(arm, {})[metric] = iv
            ax.errorbar(i, iv["mean"], yerr=[[iv["mean"] - iv["low"]], [iv["high"] - iv["mean"]]], fmt=marker,
                        color=color, ms=8, capsize=5, lw=1.6, mec="white",
                        alpha=1 if arm != "recent_40" else 0.6)
            ax.annotate(f"{iv['mean']:+.2f}", (i, iv["high"]), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=8.5)
        ax.axhline(0, color=INK, lw=0.9)
        ax.axhline(-0.5, color=INK, lw=0.7, ls=":")
        ax.set_xticks(range(len(FILTERS)))
        ax.set_xticklabels([ARMS[a][0] for a in FILTERS], fontsize=7)
        ax.set_xlim(-0.6, len(FILTERS) - 0.4)
        ax.set_title(title, fontsize=9.5)
        style(ax)
    axes[0].set_ylabel("Change against no filter (percentage points)")
    fig.suptitle("Accuracy after one generation, filter choice minus no-filter choice, 27 paired states "
                 "(dotted line: -0.5 points)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ASSETS / "028-accuracy.png")
    plt.close(fig)
    return table


def chart_states() -> dict:
    """Per saved state (search number in the reference run): actions searched and search time, mean of 3 seeds."""
    rows = searches()
    out = {}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.3), dpi=150)
    states = sorted({r["generation"] for r in rows})
    x = [g + 1 for g in states]
    generated = [st.fmean(r["actions_generated"] for r in rows if r["generation"] == g and r["arm"] == BASELINE)
                 for g in states]  # the same list for every arm, so the no-filter line shows it
    for arm, (label, color, marker) in ARMS.items():
        mine = [[r for r in rows if r["arm"] == arm and r["generation"] == g] for g in states]
        searched = [st.fmean(r["actions_searched"] for r in m) for m in mine]
        minutes = [st.fmean(r["search_seconds"] for r in m) / 60 for m in mine]
        ls = "--" if arm == "recent_40" else "-"
        name = label.replace("\n", " ")
        ax.plot(x, searched, color=color, marker=marker, ms=5, mec="white", lw=1.8, ls=ls, label=name)
        bx.plot(x, minutes, color=color, marker=marker, ms=5, mec="white", lw=1.8, ls=ls, label=name)
        out[arm] = {"actions_searched": searched, "search_minutes": minutes}
    out["generated"] = generated
    ax.set_ylabel("Root actions searched (mean of 3 seeds)")
    bx.set_ylabel("Search time (minutes, mean of 3 seeds)")
    for a in (ax, bx):
        a.set_xlabel("Search number in the run (saved state)")
        style(a)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(ASSETS / "028-states.png")
    plt.close(fig)
    return out


def references() -> dict:
    out = {}
    for s in SEEDS:
        r = read(RUN / "reference" / f"seed_{s}" / "result.json")
        out[str(s)] = {k: r[k] for k in ("final_train_acc", "final_val_acc", "final_test_acc", "params_after",
                                          "search_seconds", "seconds")}
    return out


CHARTS = {"search": chart_search, "accuracy": chart_accuracy, "states": chart_states}


def main(argv: list[str]) -> None:
    names = argv or list(CHARTS)
    ASSETS.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA.read_text(encoding="utf-8")) if DATA.exists() else {}
    data["source"] = str(RUN.relative_to(REPO)).replace("\\", "/")
    data["references"] = references()
    for name in names:
        data[name] = CHARTS[name]()
        print(name, json.dumps(data[name], indent=1, default=lambda v: round(v, 3)))
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
