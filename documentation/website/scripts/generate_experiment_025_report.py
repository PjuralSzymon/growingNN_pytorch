"""Build the Experiment 025 report: what we know about adding neurons, their learning and their forgetting.

Trains nothing. ``--collect`` reads the runs of experiments/exp040_learning_and_forgetting_by_number_of_neurons.py, the
check of the step size that was run on the networks of Experiment 039 (number of neurons), and the layers of report 022 from
its snapshot, and writes the snapshot of this report. Without it the report is built from the snapshot alone. The text is in
experiment_025_report.md, where every [[name]] is filled in from here:

    python documentation/website/scripts/generate_experiment_025_report.py --collect
    python documentation/website/scripts/generate_experiment_025_report.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import generate_experiment_022_report as report_022

ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment-025-adding-neurons-learning-and-forgetting"
REPORT = ROOT / f"documentation/website/content/experiments/{NAME}.md"
SNAPSHOT = ROOT / f"documentation/website/data/experiments/{NAME}.json"
CHART = ROOT / "documentation/website/app/public/assets/experiments/025-learning-and-forgetting-by-number.png"
TEXT = Path(__file__).with_name("experiment_025_report.md")
RUN = ROOT / "experiments/output/exp040_learning_and_forgetting_by_number_of_neurons"

TASKS = report_022.TASKS
SIZES = (4, 8, 16, 32, 64)
LEARNING_COLOR, FORGETTING_COLOR, INK, GRID = report_022.LEARNING_COLOR, report_022.FORGETTING_COLOR, report_022.INK, report_022.GRID
LEARNING_CONSTANT = 150  # of report 022: forgetting at the calculated difference is n loss / (4 x 150 N)
CLOSE = 2  # a formula is close to a case when it is at most this many times too big or too small
CLEAR = 2  # a mean is clearly above or below zero when it is this many standard errors away
STEP_KINDS = ("exact", "exact_corrected", "calculated", "calculated_corrected")


# ---------------------------------------------------------------- reading the runs

def collected_numbers(folder: Path) -> dict[str, dict]:
    """For every task and layer, as means over the networks, for every number n of new neurons: the learning at the end against
    no new neurons and its standard error, the forgetting, both in % of the loss before, and the forgetting divided by
    n loss / (600 N) for every case (one n in one network)."""
    networks = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.json"))]
    layers = {}
    for task in TASKS:
        for neurons in SIZES:
            of_layer = [one for one in networks if (one["task"], one["N"]) == (task, neurons)]
            learning = np.array([[100 * (one["unchanged"][-1] - row["loss"][-1]) / one["loss_before"] for row in one["rows"]] for one in of_layer])
            forgetting = np.array([[100 * row["change"] ** 2 / one["loss_before"] for row in one["rows"]] for one in of_layer])
            against = [row["change"] ** 2 / (row["n"] * one["loss_before"] / (4 * LEARNING_CONSTANT * neurons)) for one in of_layer for row in one["rows"]]
            layers[f"{task}/{neurons}"] = {
                "networks": len(of_layer), "new_neurons": [row["n"] for row in of_layer[0]["rows"]], "learning": learning.mean(0).tolist(),
                "learning_error": (learning.std(0, ddof=1) / math.sqrt(len(of_layer))).tolist(), "forgetting": forgetting.mean(0).tolist(),
                "forgetting_against_the_formula": against, "steps_after": of_layer[0]["steps"][-1]}
    return layers


def collected_step_check(folder: Path) -> list[dict]:
    """The check of the step size, made on networks of Experiment 039: for every task, layer and number of new neurons, the
    validation loss against the network without new neurons in % of the loss before, as the mean over its networks."""
    networks = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("step_*.json"))]
    rows = []
    for task, neurons in dict.fromkeys((one["task"], one["N"]) for one in networks):
        of_layer = [one for one in networks if (one["task"], one["N"]) == (task, neurons)]
        for position, first in enumerate(of_layer[0]["rows"]):
            rows.append({"task": task, "neurons": neurons, "new": first["new"], "networks": len(of_layer), **{
                kind: float(np.mean([100 * (one["unchanged"][0] - one["rows"][position][kind][0]) / one["before"] for one in of_layer])) for kind in STEP_KINDS}})
    return rows


def collected_exact_copies() -> dict[str, float]:
    """From the layers of report 022: how often exact copies end worse than no new neurons, and how often the best measured
    difference still ends better than no new neurons."""
    layers = report_022.read_results().layers
    costs = [report_022.cost_of_exact_copies(layer) for layer in layers]
    gains = [report_022.net_gain_against_no_new_neurons(layer) for layer in layers]
    return {"layers": len(layers), "copies_worse": int(sum(cost > 0 for cost in costs)), "largest_cost": float(max(costs)), "still_gain": int(sum(gain > 0 for gain in gains))}


def collect() -> None:
    snapshot = {"collected_at": datetime.now().isoformat(timespec="seconds"), "numbers": collected_numbers(RUN / "runs"),
                "step_check": collected_step_check(RUN / "step_size_check"), "exact_copies": collected_exact_copies()}
    SNAPSHOT.write_text(json.dumps(report_022.rounded(snapshot)), encoding="utf-8")
    print(f"wrote {SNAPSHOT.relative_to(ROOT)}")


# ---------------------------------------------------------------- what the layers say

def best_number(layer: dict) -> int:
    """The number of new neurons with the highest learning minus forgetting; 0 when adding nothing is the best."""
    net = [0.0] + [learning - forgetting for learning, forgetting in zip(layer["learning"], layer["forgetting"])]
    return ([0] + layer["new_neurons"])[int(np.argmax(net))]


def at(layer: dict, name: str, new: int) -> float:
    return layer[name][layer["new_neurons"].index(new)]


def rises(layer: dict) -> bool:
    """More new neurons are better in the whole measured range: the most of them bring clearly the most."""
    return best_number(layer) == max(layer["new_neurons"]) and layer["learning"][-1] > CLEAR * layer["learning_error"][-1]


def falls(layer: dict) -> bool:
    """The most new neurons end clearly worse than no new neurons."""
    return layer["learning"][-1] < -CLEAR * layer["learning_error"][-1]


def signed(value: float, digits: int = 1) -> str:
    return f"{value:+.{digits}f}".replace("-", "−")


def span(values, form: str = ".1f") -> str:
    values = list(values)
    return " to ".join(dict.fromkeys(format(value, form) for value in (min(values), max(values))))


def table(rows: list[tuple]) -> str:
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


# ---------------------------------------------------------------- figure and tables

def chart(numbers: dict[str, dict]) -> None:
    """Learning and forgetting against the number of new neurons, one picture for every task (row) and layer (column)."""
    figure, axes = plt.subplots(len(TASKS), len(SIZES), figsize=(17, 12))
    for row, (task, title) in enumerate(TASKS.items()):
        for column, neurons in enumerate(SIZES):
            axis, layer = axes[row, column], numbers[f"{task}/{neurons}"]
            axis.axhline(0, color=INK, lw=1.3)
            axis.axvline(neurons, color=GRID, lw=3, zorder=0)
            axis.errorbar(layer["new_neurons"], layer["learning"], layer["learning_error"], fmt="o-", color=LEARNING_COLOR, ms=4.5, lw=1, elinewidth=1,
                          label="learning, against no new neurons")
            axis.plot(layer["new_neurons"], layer["forgetting"], "o-", color=FORGETTING_COLOR, ms=4.5, lw=1, label="forgetting")
            axis.set_title(f"{title}, layer of {neurons}", fontsize=9)
            if row == len(TASKS) - 1:
                axis.set_xlabel("new neurons n")
            if column == 0:
                axis.set_ylabel("% of the loss before")
    figure.tight_layout()
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    figure.savefig(CHART, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def task_rows(numbers: dict[str, dict]) -> str:
    rows = []
    for task, title in TASKS.items():
        does, activation, optimizer, _ = report_022.TASK_DESCRIPTIONS[task]
        rows.append((title, does, activation, optimizer, f"{numbers[f'{task}/4']['steps_after']:,}", numbers[f"{task}/4"]["networks"]))
    return table(rows)


def number_rows(numbers: dict[str, dict]) -> str:
    rows = []
    for task, title in TASKS.items():
        for neurons in SIZES:
            layer = numbers[f"{task}/{neurons}"]
            rows.append((title, neurons, signed(at(layer, "learning", 1)), signed(at(layer, "learning", neurons)), signed(layer["learning"][-1]),
                         f"{layer['forgetting'][-1]:.2f}", best_number(layer)))
    return table(rows)


def forgetting_rows(numbers: dict[str, dict]) -> str:
    rows = []
    for task, title in TASKS.items():
        ratios = np.concatenate([numbers[f"{task}/{neurons}"]["forgetting_against_the_formula"] for neurons in SIZES])
        rows.append((title, len(ratios), f"{np.median(ratios):.2f}", f"{100 * np.mean((ratios > 1 / CLOSE) & (ratios < CLOSE)):.0f}%"))
    return table(rows)


def step_rows(steps: list[dict]) -> str:
    return table([(TASKS[row["task"]], f"{row['neurons']} + {row['new']}", *(signed(row[kind], 2) for kind in STEP_KINDS)) for row in steps])


# ---------------------------------------------------------------- the facts of the text

def facts(saved: dict) -> dict[str, str]:
    numbers, steps, copies = saved["numbers"], saved["step_check"], saved["exact_copies"]
    rising, falling = [key for key, layer in numbers.items() if rises(layer)], [key for key, layer in numbers.items() if falls(layer)]
    falling_losses = [step for step in steps if step["calculated"] < 0]
    return {
        "task_rows": task_rows(numbers), "number_rows": number_rows(numbers), "forgetting_rows": forgetting_rows(numbers), "step_rows": step_rows(steps),
        "networks": str(sum(layer["networks"] for layer in numbers.values())), "layer_count": str(len(numbers)),
        "rising": str(len(rising)), "falling": str(len([key for key in falling if not key.startswith("images_sgd/")])),
        "most_forgetting": f"{max(max(layer['forgetting']) for layer in numbers.values()):.1f}",
        "made_up_one": span((at(numbers[f"synthetic/{neurons}"], "learning", 1) for neurons in SIZES), ".1f"),
        "text_64_most": signed(numbers["language/64"]["learning"][-1]), "images_64_most": signed(numbers["images/64"]["learning"][-1]),
        "images_middle": span(np.percentile(np.concatenate([numbers[f"{task}/{neurons}"]["forgetting_against_the_formula"] for task in ("images", "images_sgd")
                                                              for neurons in SIZES]), [10, 90]), ".1f"),
        **{f"median_{task}": f"{np.median(np.concatenate([numbers[f'{task}/{neurons}']['forgetting_against_the_formula'] for neurons in SIZES])):.2f}" for task in TASKS},
        "step_networks": str(steps[0]["networks"]), 
        "exact_corrected_range": span((step["exact_corrected"] for step in steps), "+.2f").replace("-", "−"),
        "turned": str(sum(step["calculated_corrected"] > 0 for step in falling_losses)), "shrunk": str(sum(step["calculated_corrected"] > step["calculated"] for step in falling_losses)), "of_losses": str(len(falling_losses)),
        "copies_layers": str(copies["layers"]), "copies_worse": str(copies["copies_worse"]), "copies_cost": f"{copies['largest_cost']:.1f}", "copies_gain": str(copies["still_gain"]),
    }


def check_claims(saved: dict) -> None:
    numbers, steps = saved["numbers"], saved["step_check"]
    assert all(rises(numbers[f"synthetic/{neurons}"]) for neurons in SIZES)  # on made-up data more is better in every layer
    assert all(falls(numbers[key]) for key in ("images/64", "language/32", "language/64"))  # the big layers of images and text get worse
    assert not any(falls(numbers[f"{task}/{neurons}"]) for task in TASKS for neurons in (4, 8))  # no small layer gets worse
    for neurons in (16, 32, 64):  # with images and SGD there is a best number around one copy per neuron, and many more neurons end worse
        layer = numbers[f"images_sgd/{neurons}"]
        assert neurons / 2 <= best_number(layer) <= 2 * neurons and layer["learning"][-1] < max(layer["learning"])
    for layer in numbers.values():  # forgetting grows with n and stays small
        assert all(np.diff(layer["forgetting"]) >= -0.01) and max(layer["forgetting"]) < 1
    assert {key for key, layer in numbers.items() if falls(layer) and not key.startswith("images_sgd/")} == {"images/32", "images/64", "language/32", "language/64"}
    images = np.concatenate([numbers[f"{task}/{neurons}"]["forgetting_against_the_formula"] for task in ("images", "images_sgd") for neurons in SIZES])
    assert np.median(images) < 0.5 and images.max() < CLOSE  # with images the networks forget less than the formula, never much more
    text = np.concatenate([numbers[f"language/{neurons}"]["forgetting_against_the_formula"] for neurons in SIZES])
    assert np.mean((text > 1 / CLOSE) & (text < CLOSE)) > 0.95
    synthetic = np.concatenate([numbers[f"synthetic/{neurons}"]["forgetting_against_the_formula"] for neurons in SIZES])
    assert np.mean((synthetic > 1 / CLOSE) & (synthetic < CLOSE)) > 0.95  # the forgetting formula fits made-up data
    assert all(abs(step["exact_corrected"]) < 1 for step in steps)  # exact copies with corrected steps train like no new neurons
    losses = [step for step in steps if step["calculated"] < 0]  # the correction makes all but one loss smaller
    assert sum(step["calculated_corrected"] > step["calculated"] for step in losses) == len(losses) - 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collect", action="store_true", help="read the result files again and rewrite the snapshot")
    if parser.parse_args().collect:
        collect()
    saved = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    check_claims(saved)
    chart(saved["numbers"])
    text = TEXT.read_text(encoding="utf-8")
    REPORT.write_text(report_022.filled(text, facts(saved)), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
