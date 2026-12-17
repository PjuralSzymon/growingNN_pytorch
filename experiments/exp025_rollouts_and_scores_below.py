"""Experiment 025: do more rollouts help the Boltzmann tree search, and what should the scores below an action do?

Experiment 022 found the settings of the search and left two things that look wrong: more rollouts gave
worse runs, and root actions that the search explored most lost their score to the candidates below them.
This experiment starts from the final settings of Experiment 022 and changes only those two things.

Part 1, the main part: full runs of the CIFAR-10 growth regression with six searches (CONFIGURATIONS),
every one on the same seeds, so all runs of a seed start from the same network:

* the rollouts: as in Experiment 022 (1 per root action, at most 30) or twice as many (2, at most 60);
* the scores below an action: mixed in as now ("newest"), only raising it ("best"), or ignored.

Part 2, known answers (experiments/exp025_candidate_score_against_truth.py, one network per seed, the one
after generation 0): the score of every root action with three training seeds and in two variants, and its
truth, a real generation after the action. It says how noisy the score is and whether it ranks the
actions like their real outcome.

Part 3, first searches: every configuration searches that same network a few times, without a run
(``gnn.choose_action``), and the action it picks is looked up in the truth of part 2. Its simulation set
is drawn for the trained network, so it holds other images than the one of a run.

The order is by seed: part 2 and part 1 of the first seed, then of the next one; part 3 comes last, so
a job that is cut loses the least important part. A rerun skips what is finished.

Results, written after every unit: <output>/progress.json and summary.json; a run in
<output>/runs/<configuration>/seed_<n> (run.json, history.pt, board), part 2 in
<output>/known_answers/seed_<n>, part 3 in <output>/first_searches/seed_<n>.

Time on the server of Experiment 022 (46 minutes for a run with at most 30 rollouts): about 55 minutes
for part 2, 6 hours for the six runs and 30 minutes for part 3 of one seed; about 22 hours for three seeds.

Run from the repository root (nothing else on the GPU):

    python experiments/exp025_rollouts_and_scores_below.py

``--probe`` runs every part on one seed with very short training and two configurations, into its own
folder. It shows that everything works; its numbers say nothing.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import shutil
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
import growingnn.core.config as growingnn_config  # noqa: E402

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`


def load_known_answers_script():
    """Part 2 lives in its own script; it is loaded from its file, as experiments/ is no package."""
    path = ROOT / "experiments/exp025_candidate_score_against_truth.py"
    spec = importlib.util.spec_from_file_location("exp025_candidate_score_against_truth", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


known_answers = load_known_answers_script()
regression = known_answers.regression  # one copy of the regression script for all parts

OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp025_rollouts_and_scores_below"
SEEDS = [1, 2, 3]
LAST_EPOCHS = 3  # a run's validation accuracy is the mean of this many last epochs
SEARCH_REPETITIONS = 2  # part 3: searches of one configuration on one network

# The probe: three generations, so a run has two searches and the second one has a memory.
PROBE_TRAINING = {"GENERATIONS": 3, "EPOCHS": 1, "SCHEDULE_EPOCHS": 5, "SCORING_EPOCHS": 1}
PROBE_CONFIGURATIONS = ("final_settings", "more_rollouts_children_best")


@dataclass(frozen=True)
class Configuration:
    """One search: the final settings of Experiment 022 with its rollouts and its rule for the scores below."""

    rollouts_per_action: float
    max_rollouts: int
    child_score_weight: float
    child_score_rule: str

    def search(self) -> gnn.BoltzmannTreeSearch:
        return gnn.BoltzmannTreeSearch(
            max_rollouts=self.max_rollouts,
            rollouts_per_action=self.rollouts_per_action,
            scoring_epochs=regression.SCORING_EPOCHS,
            score=regression.candidate_score(),
            temperature=0.2,
            prescore=gnn.Prescore(action_type=0.1, layer=0.1, random=0.0, parameters=0.0),
            explore_weight=3.0,
            visit_patience=3,
            visit_decay=0.5,
            level_influence=2.0,
            child_score_weight=self.child_score_weight,
            child_score_rule=self.child_score_rule,
        )


CONFIGURATIONS = {
    "final_settings": Configuration(1.0, 30, 0.5, "newest"),
    "children_best": Configuration(1.0, 30, 0.5, "best"),
    "children_ignored": Configuration(1.0, 30, 0.0, "newest"),
    "more_rollouts": Configuration(2.0, 60, 0.5, "newest"),
    "more_rollouts_children_best": Configuration(2.0, 60, 0.5, "best"),
    "more_rollouts_children_ignored": Configuration(2.0, 60, 0.0, "newest"),
}


def training_recipe() -> dict:
    """The training settings a run was made with; runs of different recipes must not be mixed."""
    names = ("GENERATIONS", "EPOCHS", "SCHEDULE_EPOCHS", "SCORING_EPOCHS", "BATCH_SIZE", "SIMULATION_SET_FRACTION")
    return {name.lower(): getattr(regression, name) for name in names}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# What a search did ------------------------------------------------------------------------------

def scored_candidates_below(node: dict) -> list[dict]:
    return [below for child in node["children"] for below in (child, *scored_candidates_below(child))]


def describe_search(simulation: dict) -> dict:
    """What one search did, read from the board: how wide and how deep it looked, and whether the scores
    below the root actions changed which of them was chosen."""
    root_actions = simulation["searchTree"]["children"]
    depths = Counter(candidate["depth"] for candidate in scored_candidates_below(simulation["searchTree"]))
    chosen = next((candidate for candidate in root_actions if candidate["chosen"]), None)
    return {
        "generation": simulation["generation"],
        "seconds": simulation["durationSec"],
        "rollouts": simulation["rollouts"],
        "root_actions_scored": len(root_actions),
        "rollouts_at_depth": {str(depth): depths[depth] for depth in sorted(depths)},
        "most_visits_of_a_root_action": max((candidate["visits"] for candidate in root_actions), default=0),
        "chosen_action": simulation["actionChosen"],
        "chosen_own_score": chosen["ownScore"] if chosen else None,
        "chosen_visits": chosen["visits"] if chosen else None,
        "best_own_score": max((candidate["ownScore"] for candidate in root_actions), default=None),
    }


def generation_of(simulation: dict) -> int:
    return simulation["generation"]


def searches_of_board(board: Path) -> list[dict]:
    simulations = [read_json(path) for path in (board / "simulations").glob("simulation_gen_*.json")]
    return [describe_search(simulation) for simulation in sorted(simulations, key=generation_of)]


# The experiment ---------------------------------------------------------------------------------

class Experiment:
    """Runs the three parts seed by seed, skips what is finished, and publishes after every unit."""

    def __init__(self, output: Path, seeds: list[int], configurations: dict[str, Configuration],
                 known_answers_arguments: dict, search_repetitions: int) -> None:
        self.output = output
        self.seeds = seeds
        self.configurations = configurations
        self.known_answers_arguments = known_answers_arguments
        self.search_repetitions = search_repetitions
        self.started = time.time()

    # ---------------------------------------------------------------- folders and finished units

    def run_folder(self, name: str, seed: int) -> Path:
        return self.output / "runs" / name / f"seed_{seed}"

    def known_answers_folder(self, seed: int) -> Path:
        return self.output / "known_answers" / f"seed_{seed}"

    def first_searches_folder(self, seed: int) -> Path:
        return self.output / "first_searches" / f"seed_{seed}"

    def finished_run(self, name: str, seed: int) -> dict | None:
        path = self.run_folder(name, seed) / "run.json"
        if not path.is_file():
            return None
        run = read_json(path)
        if run["training"] != training_recipe():
            raise ValueError(f"{path} was made with another training recipe ({run['training']}, now "
                             f"{training_recipe()}). Use another --output folder.")
        return run

    def finished_known_answers(self, seed: int) -> dict | None:
        path = self.known_answers_folder(seed) / "summary.json"
        if not path.is_file():
            return None
        summary = read_json(path)
        return summary if summary["status"] == "complete" else None

    def finished_first_searches(self, seed: int) -> list[dict] | None:
        path = self.first_searches_folder(seed) / "searches.json"
        return read_json(path)["searches"] if path.is_file() else None

    # ---------------------------------------------------------------- part 1: a run

    def train_run(self, name: str, seed: int) -> None:
        unit = f"run {name} seed {seed}"
        if self.finished_run(name, seed) is not None:
            regression.log(f"SKIP {unit}: already finished")
            return
        self.publish("running", running=unit)
        regression.log(f"START {unit}")
        folder = self.run_folder(name, seed)
        folder.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(folder / "board", ignore_errors=True)  # what an interrupted run left
        started = time.time()
        result = regression.train_seed(seed, folder, search=self.configurations[name].search(),
                                       name="Experiment 025 rollouts and scores below", experiment_id=f"exp025_{name}")
        history = torch.load(folder / "history.pt")
        regression.write_json(folder / "run.json", {
            **result,
            "configuration": name,
            "settings": asdict(self.configurations[name]),
            "training": training_recipe(),
            "validation_accuracy": statistics.fmean(history["val_acc"][-LAST_EPOCHS:]),
            "seconds": round(time.time() - started),
            "searches": searches_of_board(folder / "board"),
        })
        run = self.finished_run(name, seed)
        regression.log(f"DONE {unit}: validation {run['validation_accuracy']:.4f}, {run['parameters']} parameters, "
                       f"{run['seconds']} s")
        self.publish("running")

    # ---------------------------------------------------------------- part 2: known answers

    def known_answers_probe(self, seed: int, output: Path):
        arguments = argparse.Namespace(
            seed=seed, generation_epochs=regression.EPOCHS, scoring_epochs=regression.SCORING_EPOCHS,
            score_seeds=3, no_variants=False, candidates=None, truth_epochs=regression.EPOCHS, truth_minutes=None,
            check_with_search=False, output=output)
        vars(arguments).update(self.known_answers_arguments)
        return known_answers.Probe(arguments)

    def measure_known_answers(self, seed: int) -> None:
        unit = f"known answers seed {seed}"
        if self.finished_known_answers(seed) is not None:
            regression.log(f"SKIP {unit}: already finished")
            return
        self.publish("running", running=unit)
        regression.log(f"START {unit}")
        self.known_answers_probe(seed, self.known_answers_folder(seed)).run()
        regression.log(f"DONE {unit}")
        self.publish("running")

    # ---------------------------------------------------------------- part 3: first searches

    def truth_of_action(self, seed: int) -> dict[str, float]:
        """The truth of every candidate of part 2 that has one, by the name of its action."""
        summary = self.finished_known_answers(seed)
        return {candidate["name"]: candidate["truth"]["validation_accuracy"]
                for candidate in summary["candidates"] if candidate["truth"] is not None}

    def one_first_search(self, probe, name: str, seed: int, repetition: int, truth: dict[str, float]) -> dict:
        """One search of configuration *name* on the network of *probe*, and the truth of the action it picks."""
        board = self.first_searches_folder(seed) / name / f"search_{repetition}"
        shutil.rmtree(board, ignore_errors=True)
        network = copy.deepcopy(probe.network)
        gnn.seed_all(1000 * seed + repetition)
        action = gnn.choose_action(
            network, probe.train, probe.val,
            criterion=nn.CrossEntropyLoss(label_smoothing=0.1), optimizer=probe.optimizer_for(network),
            max_grad_norm=1.0, learning_rate=probe.regression_schedule(), search=self.configurations[name].search(),
            simulation_set=gnn.SimulationSet("ccs", fraction=regression.SIMULATION_SET_FRACTION,
                                             source=probe.clean_train, seed=seed),
            actions=known_answers.ACTIONS, board=gnn.Board(board, name="exp025 first search", dataset="cifar10"))
        chosen = known_answers.action_name(action)
        truths = sorted(truth.values(), reverse=True)
        return {
            "configuration": name, "seed": seed, "repetition": repetition, "chosen": chosen,
            "truth_of_chosen": truth.get(chosen),
            "rank_of_chosen_by_truth": truths.index(truth[chosen]) + 1 if chosen in truth else None,
            "best_truth": truths[0] if truths else None,
            "mean_truth": statistics.fmean(truths) if truths else None,
            "truth_of_no_action": truth.get(known_answers.NO_ACTION),
            **describe_search(read_json(board / "simulations" / "simulation_gen_0.json")),
        }

    def run_first_searches(self, seed: int) -> None:
        unit = f"first searches seed {seed}"
        if self.finished_first_searches(seed) is not None:
            regression.log(f"SKIP {unit}: already finished")
            return
        if self.finished_known_answers(seed) is None:
            regression.log(f"SKIP {unit}: the known answers of this seed are not finished")
            return
        self.publish("running", running=unit)
        regression.log(f"START {unit}")
        folder = self.first_searches_folder(seed)
        probe = self.known_answers_probe(seed, folder / "network")
        probe.prepare()  # the same network as in part 2: the same seed and the same calls
        truth = self.truth_of_action(seed)
        searches = []
        for name in self.configurations:
            for repetition in range(self.search_repetitions):
                searches.append(self.one_first_search(probe, name, seed, repetition, truth))
                regression.write_json(folder / "searches_so_far.json", {"searches": searches})
                last = searches[-1]
                regression.log(f"SEARCH {name} seed {seed} #{repetition}: {last['rollouts']} rollouts, chose "
                               f"{last['chosen']} (truth {last['truth_of_chosen']}, best {last['best_truth']})")
        same_network = probe.results["starting_network"]["val_acc"] == self.finished_known_answers(seed)["starting_network"]["val_acc"]
        regression.write_json(folder / "searches.json", {"same_network_as_known_answers": same_network, "searches": searches})
        regression.log(f"DONE {unit}: the same network as in the known answers: {same_network}")
        self.publish("running")

    # ---------------------------------------------------------------- all parts

    def run(self) -> None:
        for seed in self.seeds:
            self.measure_known_answers(seed)
            for name in self.configurations:
                self.train_run(name, seed)
        for seed in self.seeds:
            self.run_first_searches(seed)
        self.publish("complete")

    def units(self) -> tuple[int, int]:
        """How many units are finished, and how many there are."""
        finished = sum(self.finished_run(name, seed) is not None for name in self.configurations for seed in self.seeds)
        finished += sum(self.finished_known_answers(seed) is not None for seed in self.seeds)
        finished += sum(self.finished_first_searches(seed) is not None for seed in self.seeds)
        return finished, (len(self.configurations) + 2) * len(self.seeds)

    def rows_of_configurations(self) -> list[dict]:
        """One row per configuration, from the runs finished so far."""
        rows = []
        for name, configuration in self.configurations.items():
            runs = {seed: self.finished_run(name, seed) for seed in self.seeds}
            accuracy_of_seed = {str(seed): run["validation_accuracy"] for seed, run in runs.items() if run}
            rows.append({
                "configuration": name, "settings": asdict(configuration),
                "validation_accuracy_of_seed": accuracy_of_seed,
                "mean_validation_accuracy": statistics.fmean(accuracy_of_seed.values()) if accuracy_of_seed else None,
                "parameters_of_seed": {str(seed): run["parameters"] for seed, run in runs.items() if run},
                "seeds_finished": len(accuracy_of_seed),
            })
        return rows

    def publish(self, status: str, running: str | None = None) -> None:
        """Write progress.json and summary.json from the units finished so far."""
        done, total = self.units()
        progress = {"status": status, "done": done, "total": total, "running": running,
                    "started_at": datetime.fromtimestamp(self.started).isoformat(timespec="seconds"),
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                    "elapsed_seconds": round(time.time() - self.started)}
        regression.write_json(self.output / "progress.json", progress)
        runs = {f"{name} seed {seed}": self.finished_run(name, seed) for name in self.configurations for seed in self.seeds}
        regression.write_json(self.output / "summary.json", {
            **progress,
            "seeds": self.seeds,
            "training": training_recipe(),
            "configurations": self.rows_of_configurations(),
            "runs": {name: run for name, run in runs.items() if run is not None},
            "known_answers": {str(seed): str(self.known_answers_folder(seed).relative_to(self.output) / "summary.json")
                              for seed in self.seeds if self.finished_known_answers(seed) is not None},
            "first_searches": [search for seed in self.seeds for search in (self.finished_first_searches(seed) or [])],
            "reference_validation_accuracy": regression.REFERENCE_VALIDATION_ACCURACY,
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--probe", action="store_true", help="every part on one seed with very short training")
    arguments = parser.parse_args()
    configurations, known_answers_arguments, repetitions = CONFIGURATIONS, {}, SEARCH_REPETITIONS
    if arguments.probe:
        for name, value in PROBE_TRAINING.items():
            setattr(regression, name, value)
        configurations = {name: CONFIGURATIONS[name] for name in PROBE_CONFIGURATIONS}
        known_answers_arguments = {"score_seeds": 1, "candidates": 3}
        repetitions = 1
    seeds = arguments.seeds or ([1] if arguments.probe else SEEDS)
    output = arguments.output or (OUTPUT.with_name(OUTPUT.name + "_probe") if arguments.probe else OUTPUT)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"code_version_{datetime.now():%Y%m%d_%H%M%S}.txt").write_text(
        f"commit {known_answers.git_output('rev-parse', 'HEAD')}\n{known_answers.git_output('status', '--short')}\n"
        f"{known_answers.git_output('diff', 'HEAD')}", encoding="utf-8")
    experiment = Experiment(output, seeds, configurations, known_answers_arguments, repetitions)
    try:
        experiment.run()
    except BaseException:
        experiment.publish("failed")
        raise


if __name__ == "__main__":
    main()
