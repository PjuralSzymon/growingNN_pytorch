"""Charts of the score functions that Experiment 038 compares, drawn from the library's own code.

Nothing here is measured: every chart draws a score function of growingnn for a range of inputs, so it shows exactly
what the code computes. The charts are for the discussion of the experiment, not for its report.

    python documentation/website/scripts/generate_experiment_038_analysis_charts.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
# The public API has no score function: these are imported from the library so the chart can never differ from
# the code it shows. score_accuracy_difference_log and score_accuracy_difference turn the change of the accuracy into
# their score with these two.
from growingnn.simulation.score_functions.score_by_learning import (  # noqa: E402
    accuracy_difference_on_a_straight_line,
    accuracy_difference_smoothed_by_logarithm,
)

ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
ACCURACY_DIFFERENCE_CHART = "038-accuracy-difference-score.png"

SCORE_COLOR = "#257de0"  # categorical slot 1
WITHOUT_LOGARITHM_COLOR = "#f47230"  # categorical slot 2
TEXT_COLOR = "#191919"
SECONDARY_TEXT_COLOR = "#666666"
GRID_COLOR = "#e6e6e6"
MARKED_RISES_IN_POINTS = (1, 2, 5, 10)


def score_with_logarithm(differences: np.ndarray) -> np.ndarray:
    return np.array([accuracy_difference_smoothed_by_logarithm(float(difference)) for difference in differences])


def score_on_a_straight_line(differences: np.ndarray) -> np.ndarray:
    return np.array([accuracy_difference_on_a_straight_line(float(difference)) for difference in differences])


def style_axis(axis, title: str) -> None:
    axis.set_title(title, loc="left", fontsize=11, color=TEXT_COLOR)
    axis.set_xlabel("Accuracy after the scoring training minus before it (points)", color=TEXT_COLOR)
    axis.grid(color=GRID_COLOR, linewidth=1)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID_COLOR)
    axis.tick_params(colors=SECONDARY_TEXT_COLOR)


def draw_both_scores(axis, largest_difference_in_points: float) -> None:
    differences = np.linspace(-largest_difference_in_points, largest_difference_in_points, 801) / 100
    axis.plot(differences * 100, score_with_logarithm(differences), color=SCORE_COLOR, linewidth=2,
              solid_capstyle="round", label="score_accuracy_difference_log: smoothed by a logarithm")
    axis.plot(differences * 100, score_on_a_straight_line(differences), color=WITHOUT_LOGARITHM_COLOR, linewidth=2,
              solid_capstyle="round", label="score_accuracy_difference: 0.5 + 0.5 x difference")


def mark_typical_rises(axis) -> None:
    """The score of a rise of 1, 2, 5 and 10 points, with its value."""
    for rise in MARKED_RISES_IN_POINTS:
        score = accuracy_difference_smoothed_by_logarithm(rise / 100)
        axis.plot(rise, score, marker="o", markersize=8, color=SCORE_COLOR, markeredgecolor="white",
                  markeredgewidth=2, zorder=3)
        axis.annotate(f"+{rise}: {score:.3f}", (rise, score), textcoords="offset points", xytext=(-8, 9),
                      ha="right", fontsize=9, color=TEXT_COLOR)


def chart_accuracy_difference_score() -> Path:
    """The score of the accuracy difference over the whole range, and zoomed to the changes most candidates have."""
    figure, (whole_range, typical_range) = plt.subplots(1, 2, figsize=(12, 4.6))
    draw_both_scores(whole_range, 100)
    style_axis(whole_range, "Every possible change of the accuracy")
    whole_range.set_ylabel("Score", color=TEXT_COLOR)
    whole_range.set_xlim(-100, 100)
    whole_range.set_ylim(0, 1)

    draw_both_scores(typical_range, 10)
    mark_typical_rises(typical_range)
    style_axis(typical_range, "Zoomed in: changes of up to 10 points")
    typical_range.set_xlim(-10, 10.8)  # room for the marker at +10
    typical_range.set_xticks(range(-10, 11, 2))
    typical_range.set_ylim(0.2, 0.8)

    handles, labels = whole_range.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = ASSETS / ACCURACY_DIFFERENCE_CHART
    figure.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def main() -> None:
    print(chart_accuracy_difference_score())


if __name__ == "__main__":
    main()
