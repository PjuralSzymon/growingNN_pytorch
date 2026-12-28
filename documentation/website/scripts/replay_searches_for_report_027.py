"""Report 027, Figure 7: how good are the actions that the four Boltzmann searches choose? Nothing is trained here.

Experiment 028 applied up to 24 possible actions to copies of a network and trained each for a whole generation: the
accuracy after it is the value of the action. Experiments 028 and 032 also gave every action 20 short scores, the kind a
search sees. This script runs the search of the library on these recorded scores and looks up the value of the action
it chooses. A search draws its actions partly at random, so every search is repeated and the mean is kept.

Every score was recorded for 10 epochs, but only 4 per action for more. So the 11 to 20 epochs of Longer and Growing use
these 4 again and again. A replay has no previous search, so the prescore is the same for every action.

It writes the snapshot SNAPSHOT for generate_experiment_027_report.py from the results of Experiments 028, 029 and
032 in experiments/output (not in git). It takes about a minute:

    python documentation/website/scripts/replay_searches_for_report_027.py
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growingnn.core import config  # noqa: E402
from growingnn.simulation.simulation_algorithms.boltzmann_search_alg import (  # noqa: E402
    BoltzmannSearchAlgorithm,
    Candidate,
)

RUNS = ROOT / "experiments/output/train_cifar10/runs"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-027-values-of-actions.json"
SEARCHES = {  # name: scoring epochs. The library has only "growing"; the others were compared with it in the report.
    "default": (10,),
    "maximum": (10,),  # chooses the action with the best single score instead of the best mean
    "longer": (5, 10, 15, 20),
    "growing": tuple(range(3, 18)),
}
REPLAYS = 2_000
SCORED_EPOCHS = 2  # a score is the mean accuracy of the last 2 epochs, as in the runs of the report


class NetworkWithoutLayers:
    """Stands for the network of a replay: the search only asks it for its layers, to remember them."""

    def layers(self) -> dict:
        return {}


class ConfigWithoutBoard:
    experiment_board = None


class ReplayedSearch(BoltzmannSearchAlgorithm):
    """The search of the library, but measuring an action reads one of its recorded scores. An action is its number."""

    def __init__(self, curves: dict[tuple[int, int], list[float]], actions: int, name: str) -> None:
        super().__init__(max_rollouts=config.BS_MAX_ROLLOUTS, rollouts_per_action=config.BS_ROLLOUTS_PER_ACTION,
                         visit_patience=config.BS_VISIT_PATIENCE, visit_decay=config.BS_VISIT_DECAY,
                         temperature=config.BS_TEMPERATURE, explore_weight=config.BS_EXPLORE_WEIGHT,
                         prescore_weight=config.BS_PRESCORE_WEIGHT, scoring_epochs=config.BS_SCORING_EPOCHS)
        self.scoring_epochs = SEARCHES[name]
        self.curves, self.candidates = curves, [Candidate(action, 0.0) for action in range(actions)]
        seeds = sorted({seed for _action, seed in curves})
        self.seeds = random.sample(seeds, len(seeds))  # in a new order for every replay

    def _list_candidates(self, _traced, _running_config) -> list[Candidate]:
        return self.candidates

    def _measure(self, candidate: Candidate, _traced, _running_config, _seed: int, epochs: int) -> None:
        long_enough = [seed for seed in self.seeds if len(self.curves[candidate.action, seed]) >= epochs]
        curve = self.curves[candidate.action, long_enough[len(candidate.scores) % len(long_enough)]]
        candidate.scores.append(statistics.fmean(curve[epochs - SCORED_EPOCHS:epochs]))
        candidate.scoring_epochs.append(epochs)


def chosen_action(search: ReplayedSearch, name: str) -> int:
    chosen = search.get_action(NetworkWithoutLayers(), ConfigWithoutBoard())[0]
    if name != "maximum":
        return chosen
    measured_again = [candidate for candidate in search.candidates if len(candidate.scores) > 1]
    return max(measured_again, key=highest_score).action


def highest_score(candidate: Candidate) -> float:
    return max(candidate.scores)


def recorded_scores(network: str) -> dict[tuple[int, int], list[float]]:
    """(action, seed): the accuracy after every epoch of a short training, on the images a search scores on."""
    folder = network.replace(", ", "/").replace(" ", "_")  # "network 1, generation 4"
    files = (RUNS / "exp028_value_of_every_action" / folder / "measurements.jsonl",
             RUNS / "exp032_rollouts_per_action/choices" / folder / "more_scores.jsonl")
    lines = [json.loads(line) for file in files for line in file.read_text(encoding="utf-8").splitlines()]
    return {(line["action"], line["seed"]): [epoch["accuracy"][0] for epoch in line["curve"]]
            for line in lines if line["kind"] == "score"}


def gain_over_a_random_action(job: tuple[dict, str]) -> float:
    """How much more the actions that a search chooses are worth than the mean of all tested actions."""
    network, name = job
    curves, values = recorded_scores(network["name"]), [action["value"] for action in network["actions"]]
    chosen = []
    for replay in range(REPLAYS):
        random.seed(replay)
        chosen.append(values[chosen_action(ReplayedSearch(curves, len(values), name), name)])
    return statistics.fmean(chosen) - statistics.fmean(values)


def main() -> None:
    results = json.loads((RUNS / "exp029_searches_on_measured_actions/results.json").read_text(encoding="utf-8"))
    networks = results["networks"]
    jobs = [(network, name) for network in networks for name in SEARCHES]
    with ProcessPoolExecutor() as processes:
        gains = dict(zip([(network["name"], name) for network, name in jobs],
                         processes.map(gain_over_a_random_action, jobs)))
    snapshot = [{"network": network["name"], "parameters": network["parameters"],
                 "actions": [{key: action[key] for key in ("action", "parameters", "value")}
                             for action in network["actions"]],
                 "gains": {name: round(gains[network["name"], name], 5) for name in SEARCHES}} for network in networks]
    SNAPSHOT.write_text(json.dumps(snapshot, separators=(",", ":")), encoding="utf-8")
    for name in SEARCHES:
        of_networks = [100 * network["gains"][name] for network in snapshot]
        print(f"{name}: {[round(gain, 2) for gain in of_networks]}, mean {statistics.fmean(of_networks):.2f}")


if __name__ == "__main__":
    main()
