"""Experiment 025 (probe): does the score a search gives a root action say how good the action really is?

Experiment 022 left this open: the search follows the candidate score, and the score may not rank the
actions like their real outcome. This script takes one network with a known answer and measures both
sides for every root action (every action the network allows) and for "no action":

* The network: the starting network of the CIFAR-10 growth regression after generation 0
  (tests/regression/training/cifar10_growth_regression.py, the same data and training).
* The score, measured as a search measures it: the action is applied to a copy of the network, the copy
  is trained SCORING_EPOCHS epochs on the simulation set with the learning rate of the start of the run,
  and the score is its mean accuracy on the simulation set's validation images over the last 2 epochs.
  It is measured with several training seeds (how much does the same candidate vary?) and in two
  variants: three times the epochs, and three times the images.
* The truth: the action is applied and the network trains one real generation on all training images,
  with the learning rate the run has then. The truth is the mean validation accuracy of its last 3 epochs.
* Optional (``--check-with-search``): a real run of two generations whose search scores every root action
  once, to compare the search's own scores with the ones measured here.

The script uses growingnn through its public API only. Nothing here decides a setting; it shows what a
full experiment on several networks can measure and how long each part takes.

Results, rewritten after every finished unit: <output>/summary.json and progress.json.
code_version.txt holds the commit and the uncommitted changes.

Run from the repository root:

    python experiments/exp025_candidate_score_against_truth.py

A short run that only shows that every part works (its numbers say nothing):

    python experiments/exp025_candidate_score_against_truth.py --generation-epochs 1 --score-seeds 1 --candidates 3 --truth-minutes 1
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
import growingnn.core.config as growingnn_config  # noqa: E402

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp025_candidate_score_against_truth"
INPUT_SHAPE = (1, 3, 32, 32)
ACTIONS = gnn.Actions(shrink=False, dropout=False)  # as the regression
SCORE_LAST_EPOCHS = 2  # the regression's candidate score: the mean of the last 2 scoring epochs
TRUTH_LAST_EPOCHS = 3  # as Experiment 022 reads a run: the mean of the last 3 epochs
LARGER_SET_FACTOR = 3
LONGER_SCORING_FACTOR = 3
STANDARD, LONGER, LARGER = "standard", "three times the epochs", "three times the images"
NO_ACTION = "no action"


def load_regression_script():
    """The regression script loaded from its file: tests/ is no package."""
    path = ROOT / "tests/regression/training/cifar10_growth_regression.py"
    spec = importlib.util.spec_from_file_location("cifar10_growth_regression", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


regression = load_regression_script()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def log(message: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


def git_output(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace").stdout


def main_learning_rate(epoch: float) -> float:
    """The learning rate of the regression's run at *epoch*: its cosine from 0.1 to 0.001 over SCHEDULE_EPOCHS."""
    start, end = 0.1, 0.001
    return end + (start - end) * (1 + math.cos(math.pi * epoch / (regression.SCHEDULE_EPOCHS - 1))) / 2


def parameter_count(network: nn.Module) -> int:
    return sum(parameter.numel() for parameter in network.parameters())


@torch.no_grad()
def accuracy_on(network: nn.Module, loader) -> float:
    network.eval()
    correct, total = 0, 0
    for images, labels in loader:
        correct += (network(images).argmax(dim=1) == labels).sum().item()
        total += labels.numel()
    return correct / total


def action_name(action) -> str:
    """The action in a few words: its kind and its parameters that are names or numbers."""
    words = []
    for position, parameter in enumerate(action.params):
        if isinstance(parameter, nn.Module) or (isinstance(parameter, int) and parameter > 100_000):
            continue  # the new layer itself, and the seed of new weights
        if isinstance(parameter, bool):
            if type(action).__name__ == "AddSeqConvLayer" and position == 5 and parameter:
                words.append("+BatchNorm+ReLU")
            continue
        words.append(str(parameter))
    return f"{type(action).__name__} {' '.join(words)}"


class Probe:
    """One network with a known answer: trains it, then measures the score and the truth of every candidate
    and publishes what it has after every unit."""

    def __init__(self, arguments: argparse.Namespace) -> None:
        self.arguments = arguments
        self.output: Path = arguments.output
        self.started = time.time()
        self.results: dict = {"settings": {key: str(value) for key, value in vars(arguments).items()},
                              "starting_network": None, "candidates": [], "search_check": None}
        self.network: nn.Module | None = None
        self.train = self.val = self.clean_train = self.test = None
        self.simulation_loaders: dict[str, tuple] = {}

    # ---------------------------------------------------------------- publishing

    def publish(self, status: str, running: str | None = None) -> None:
        progress = {"status": status, "running": running,
                    "started_at": datetime.fromtimestamp(self.started).isoformat(timespec="seconds"),
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                    "elapsed_seconds": round(time.time() - self.started)}
        write_json(self.output / "progress.json", progress)
        write_json(self.output / "summary.json", {**progress, **self.results})

    def minutes_used(self) -> float:
        return (time.time() - self.started) / 60

    # ---------------------------------------------------------------- training calls

    def optimizer_for(self, network: nn.Module) -> torch.optim.Optimizer:
        return torch.optim.SGD(network.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0001)

    def train_one_generation(self, network: nn.Module, train_loader, val_loader, epochs: int, learning_rate):
        """One generation without a search, with the regression's training settings."""
        return gnn.train_generations(
            network, train_loader, val_loader,
            generations=1,  # one generation: no search runs
            epochs=epochs,
            criterion=nn.CrossEntropyLoss(label_smoothing=0.1),
            optimizer=self.optimizer_for(network),
            max_grad_norm=1.0,
            learning_rate=learning_rate,
            simulation_set=gnn.SimulationSet("stratified_random", size=regression.BATCH_SIZE, seed=0),  # not used
            actions=ACTIONS,
            quiet=True,
        )

    def regression_schedule(self) -> gnn.Cosine:
        return gnn.Cosine(start=0.1, end=0.001, epochs=regression.SCHEDULE_EPOCHS)

    # ---------------------------------------------------------------- the network

    def prepare(self) -> None:
        """The data, the simulation sets and the network after generation 0."""
        seed, epochs = self.arguments.seed, self.arguments.generation_epochs
        gnn.seed_all(seed)
        network = regression.ResidualStarter()
        self.train, self.val, self.clean_train, self.test = regression.cifar10_loaders()
        task = gnn.ClassificationTask()
        fraction = regression.SIMULATION_SET_FRACTION
        self.simulation_loaders[STANDARD] = gnn.SimulationSet(
            "ccs", fraction=fraction, source=self.clean_train, seed=seed).loaders(self.train, self.val, task, network)
        self.simulation_loaders[LARGER] = gnn.SimulationSet(
            "ccs", fraction=LARGER_SET_FACTOR * fraction, source=self.clean_train, seed=seed).loaders(
                self.train, self.val, task, network)
        log(f"START generation 0, seed {seed}, {epochs} epochs")
        self.publish("running", "generation 0")
        started = time.time()
        self.network, history = self.train_one_generation(network, self.train, self.val, epochs, self.regression_schedule())
        seconds = time.time() - started
        self.results["starting_network"] = {
            "seed": seed, "epochs": epochs, "parameters": parameter_count(self.network),
            "validation_accuracy": statistics.mean(history["val_acc"][-TRUTH_LAST_EPOCHS:]),
            "val_acc": history["val_acc"], "seconds": round(seconds, 1), "seconds_per_epoch": round(seconds / epochs, 2),
            "simulation_set_images": {name: [len(loaders[0].dataset), len(loaders[1].dataset)]
                                      for name, loaders in self.simulation_loaders.items()},
        }
        log(f"DONE generation 0: validation accuracy {self.results['starting_network']['validation_accuracy']:.4f}, "
            f"{seconds / epochs:.1f} s per epoch")
        self.publish("running")

    # ---------------------------------------------------------------- candidates

    def candidate_network(self, index: int | None) -> tuple[nn.Module, str]:
        """A fresh copy of the network with root action *index* applied (None: no action), and the action's name.

        The actions are listed again for every copy, after the same seed, so position *index* is the
        same action with the same new weights every time.
        """
        captured = gnn.capture_model(copy.deepcopy(self.network), INPUT_SHAPE)
        if index is None:
            return captured.gm, NO_ACTION
        gnn.seed_all(self.arguments.seed)
        action = gnn.list_candidate_actions(captured, ACTIONS)[index]
        name = action_name(action)
        action.execute(captured)
        return captured.gm, name

    def list_candidates(self) -> None:
        captured = gnn.capture_model(copy.deepcopy(self.network), INPUT_SHAPE)
        gnn.seed_all(self.arguments.seed)
        count = len(gnn.list_candidate_actions(captured, ACTIONS))
        indexes: list[int | None] = [None] + list(range(count))
        if self.arguments.candidates is not None:
            indexes = indexes[:self.arguments.candidates]
        for index in indexes:
            network, name = self.candidate_network(index)
            self.results["candidates"].append({
                "index": index, "name": name, "parameters": parameter_count(network),
                "accuracy_when_applied": accuracy_on(network, self.val), "scores": {}, "truth": None})
        log(f"{count} root actions; {len(indexes)} candidates are measured")
        self.publish("running")

    def score(self, candidate: dict, variant: str, training_seed: int) -> None:
        """One score of *candidate*, as a search measures it, and how long it took."""
        epochs = self.arguments.scoring_epochs * (LONGER_SCORING_FACTOR if variant == LONGER else 1)
        train_loader, val_loader = self.simulation_loaders[LARGER if variant == LARGER else STANDARD]
        network, _ = self.candidate_network(candidate["index"])
        started = time.time()
        gnn.seed_all(training_seed)
        _, history = self.train_one_generation(network, train_loader, val_loader, epochs, self.regression_schedule())
        candidate["scores"].setdefault(variant, []).append({
            "training_seed": training_seed, "score": statistics.mean(history["val_acc"][-SCORE_LAST_EPOCHS:]),
            "val_acc": history["val_acc"], "seconds": round(time.time() - started, 1)})

    def score_all(self, variant: str, training_seed: int) -> None:
        log(f"START scores, {variant}, training seed {training_seed}")
        for candidate in self.results["candidates"]:
            self.publish("running", f"score ({variant}, seed {training_seed}) of {candidate['name']}")
            self.score(candidate, variant, training_seed)
        measured = [candidate["scores"][variant][-1] for candidate in self.results["candidates"]]
        log(f"DONE scores, {variant}, training seed {training_seed}: {min(one['score'] for one in measured):.4f} to "
            f"{max(one['score'] for one in measured):.4f}, {statistics.mean(one['seconds'] for one in measured):.1f} s each")
        self.publish("running")

    def mean_standard_score(self, candidate: dict) -> float:
        return statistics.mean(one["score"] for one in candidate["scores"][STANDARD])

    def truth_order(self) -> list[dict]:
        """The order in which the truth is measured when there is no time for all: no action first, then by
        turns the best scored, the largest and the worst scored candidate that is still left."""
        candidates = self.results["candidates"]
        left = [candidate for candidate in candidates if candidate["index"] is not None]
        order = [candidate for candidate in candidates if candidate["index"] is None]
        pickers = (max, max, min)
        keys = (self.mean_standard_score, parameters_of, self.mean_standard_score)
        turn = 0
        while left:
            chosen = pickers[turn % 3](left, key=keys[turn % 3])
            left.remove(chosen)
            order.append(chosen)
            turn += 1
        return order

    def measure_truth(self, candidate: dict) -> None:
        """One real generation after the candidate's action, on all training images."""
        epochs, generation_epochs = self.arguments.truth_epochs, self.arguments.generation_epochs
        learning_rate = main_learning_rate(generation_epochs + epochs / 2)  # the middle of the next generation
        network, _ = self.candidate_network(candidate["index"])
        log(f"START truth of {candidate['name']}")
        self.publish("running", f"truth of {candidate['name']}")
        started = time.time()
        gnn.seed_all(self.arguments.seed)
        _, history = self.train_one_generation(network, self.train, self.val, epochs, learning_rate)
        seconds = time.time() - started
        candidate["truth"] = {
            "epochs": epochs, "learning_rate": learning_rate,
            "validation_accuracy": statistics.mean(history["val_acc"][-TRUTH_LAST_EPOCHS:]),
            "val_acc": history["val_acc"], "train_acc": history["train_acc"],
            "seconds": round(seconds, 1), "seconds_per_epoch": round(seconds / epochs, 2)}
        log(f"DONE truth of {candidate['name']}: {candidate['truth']['validation_accuracy']:.4f} "
            f"(score {self.mean_standard_score(candidate):.4f}), {seconds / epochs:.1f} s per epoch")
        self.publish("running")

    # ---------------------------------------------------------------- the check with a real search

    def check_with_search(self) -> None:
        """Two generations with a search that scores every root action once (it only tries new root
        actions and ignores what is below them), to compare its own scores with the ones measured here."""
        seed, epochs = self.arguments.seed, self.arguments.generation_epochs
        folder = self.output / "search_check"
        log("START check with a real search")
        self.publish("running", "check with a real search")
        started = time.time()
        gnn.seed_all(seed)
        network = regression.ResidualStarter()
        search = gnn.BoltzmannTreeSearch(
            max_rollouts=200, rollouts_per_action=1.0, scoring_epochs=self.arguments.scoring_epochs,
            score=regression.candidate_score(), temperature=0.2, explore_weight=1e9, level_influence=0.0,
            child_score_weight=0.0, visit_patience=3, visit_decay=0.5,
            prescore=gnn.Prescore(action_type=0.0, layer=0.0, random=0.0, parameters=0.0))
        _, history = gnn.train_generations(
            network, self.train, self.val, generations=2, epochs=epochs,
            criterion=nn.CrossEntropyLoss(label_smoothing=0.1), optimizer=self.optimizer_for(network),
            max_grad_norm=1.0, learning_rate=self.regression_schedule(), search=search,
            simulation_set=gnn.SimulationSet("ccs", fraction=regression.SIMULATION_SET_FRACTION,
                                             source=self.clean_train, seed=seed),
            actions=ACTIONS, board=gnn.Board(folder / "board", name="exp025 search check", dataset="cifar10"),
            quiet=True)
        record = json.loads((folder / "board" / "simulations" / "simulation_gen_0.json").read_text(encoding="utf-8"))
        self.results["search_check"] = {
            "seconds": round(time.time() - started, 1),
            "same_starting_network": history["val_acc"][:epochs] == self.results["starting_network"]["val_acc"],
            "val_acc": history["val_acc"], "rollouts": record["rollouts"], "search_seconds": record["durationSec"],
            "chosen": record["actionChosen"],
            "own_scores": [{"action": candidate["action"], "own_score": candidate["ownScore"],
                            "parameters": candidate["paramCount"]} for candidate in record["candidates"]],
        }
        log(f"DONE check with a real search: {record['rollouts']} rollouts in {record['durationSec']:.0f} s")
        self.publish("running")

    # ---------------------------------------------------------------- the whole probe

    def run(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "code_version.txt").write_text(
            f"commit {git_output('rev-parse', 'HEAD')}\n{git_output('status', '--short')}\n{git_output('diff', 'HEAD')}",
            encoding="utf-8")
        self.prepare()
        self.list_candidates()
        for training_seed in range(1, self.arguments.score_seeds + 1):
            self.score_all(STANDARD, training_seed)
        if not self.arguments.no_variants:
            self.score_all(LONGER, 1)
            self.score_all(LARGER, 1)
        truth_started = self.minutes_used()
        for candidate in self.truth_order():
            if self.arguments.truth_minutes is not None and self.minutes_used() - truth_started >= self.arguments.truth_minutes:
                log("the time for the truth is used; the other candidates have no truth")
                break
            self.measure_truth(candidate)
        if self.arguments.check_with_search:
            try:
                self.check_with_search()
            except Exception as error:  # the measurements above stay; the summary says the check failed
                self.results["search_check"] = {"error": repr(error)}
                log(f"the check with a real search failed: {error!r}")
        self.publish("complete")
        log(f"DONE in {self.minutes_used():.0f} minutes: {self.output / 'summary.json'}")


def parameters_of(candidate: dict) -> int:
    return candidate["parameters"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--generation-epochs", type=int, default=regression.EPOCHS)
    parser.add_argument("--scoring-epochs", type=int, default=regression.SCORING_EPOCHS)
    parser.add_argument("--score-seeds", type=int, default=3, help="training seeds for the standard score")
    parser.add_argument("--no-variants", action="store_true", help="skip the two variants of the score")
    parser.add_argument("--candidates", type=int, default=None, help="only the first so many candidates (a short run)")
    parser.add_argument("--truth-epochs", type=int, default=None, help="epochs of the truth; a generation when not given")
    parser.add_argument("--truth-minutes", type=float, default=None,
                        help="stop starting new truth trainings after so many minutes; all candidates when not given")
    parser.add_argument("--check-with-search", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    if arguments.truth_epochs is None:
        arguments.truth_epochs = arguments.generation_epochs
    probe = Probe(arguments)
    try:
        probe.run()
    except BaseException:
        probe.publish("failed")
        raise


if __name__ == "__main__":
    main()
