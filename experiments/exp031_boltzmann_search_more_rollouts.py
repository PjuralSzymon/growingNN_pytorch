"""Experiment 031: does the Boltzmann search grow better CIFAR-10 networks with 4 rollouts per action?

In Experiment 030 a search did one rollout for each possible action. Good actions were measured up to 4 times, so more
than half of the actions were never tried, and seed 1 ended at 72.2%, 9 points below Monte Carlo 2. Here a search does
4 rollouts for each possible action, at most 200. Up to 50 possible actions that is enough to measure every action 4
times. (The search of that time never measured an action more often. Experiment 032 runs without this limit.) Everything else is as in Experiment 030: the same regression, the same seeds 1, 2 and 3, the same results.

Run from the repository root:

    python experiments/exp031_boltzmann_search_more_rollouts.py

``--seeds`` and ``--quick-check`` as in Experiment 030. A rerun skips the finished seeds.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn.core.config as growingnn_config  # noqa: E402
from experiments import exp030_boltzmann_search as exp030  # noqa: E402

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp031_boltzmann_search_more_rollouts"
SEARCH_SETTINGS = {"rollouts_per_action": 4.0, "max_rollouts": 200}


def main() -> None:
    older_results = {**exp030.OLD_RESULTS, "Boltzmann search, 1 rollout per action (Experiment 030)":
                     exp030.accuracy_and_parameters(exp030.OUTPUT)}
    exp030.run_experiment(__doc__.split("\n")[0], "031", OUTPUT, SEARCH_SETTINGS, older_results)


if __name__ == "__main__":
    main()
