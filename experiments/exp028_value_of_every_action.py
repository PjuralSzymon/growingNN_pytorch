"""Experiment 028: how good is every action of a real network, and which of it can a search see?

Whole trainings (Experiment 027) differ by about 0.07 from seed to seed, so they cannot tell two good searches
apart. This experiment measures the decisions themselves. It takes networks from different moments of their growth
on CIFAR-10. For each one it draws up to 24 of the actions the network allows and measures:

- ``value``: the action is applied and the network trains one full generation, exactly as it would after a search
  chose the action. This is how good the action really is for the next generation;
- ``score``: what a search sees of the action: a short training on the simulation set from the same starting point.
  With 4 training seeds and 30 epochs each, so shorter, longer and repeated scorings can be compared;
- ``child``: the score of 8 random further actions after it, as a tree search measures them.

The learning rate of a scoring is the library's: the main schedule started again, so about 0.1 to the end. With it
the accuracy jumps from epoch to epoch, and with it the score. So a scoring also measures, after some of its epochs
(``EPOCHS_WITH_AVERAGED_WEIGHTS``), the same network with the running average of its weights (``AVERAGE_DECAYS``),
which costs no training.

Afterwards any way of searching can be replayed on these numbers, many times and without a GPU, and be judged by the
value of the action it chooses.

The networks grow by the actions a search chose in earlier whole trainings (``RECORDED_GROWTHS``), so they are the
networks a search really meets. Growing them by random actions was tried in Experiment 027: after three actions such
a network had 600,000 parameters, a run of a search ends with 10,000 to 40,000. Data, starting network, optimizer,
learning rate, simulation set and scoring are those of the CIFAR-10 growth regression
(tests/regression/training/cifar10_growth_regression.py), with the images in memory (cifar10_in_memory_loaders.py).

Every measurement gives a curve: after each epoch the training loss, and accuracy and loss on three parts of the
5,000 validation images (``VALIDATION_PARTS``). The search's own validation images are one part. The other two let a
search with more validation images be tried, and the value still be read on images no score has used.

Results: <output>/network_<n>/generation_<g>/measurements.jsonl, one line per measurement, written as soon as it is
ready; network.json with the actions; weights.pt. network_<n>/progress.json says how far that network is. A rerun
goes on where it stopped.

Run from the repository root:

    python experiments/exp028_value_of_every_action.py --at-the-same-time 3

``--quick-check`` does very little of everything into its own folder, to test the script.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
import growingnn.core.config as growingnn_config  # noqa: E402
from experiments import exp024_boltzmann_tree_search_settings as exp024  # noqa: E402
from experiments.cifar10_in_memory_loaders import cifar10_loaders_in_memory  # noqa: E402

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

regression = exp024.regression

OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp028_value_of_every_action"
RUNS = ROOT / "experiments/output/train_cifar10/runs"
RECORDED_GROWTHS = {  # the number of a network here, and the whole training whose actions it repeats
    1: RUNS / "exp025_best_child_score/seed_10",
    2: RUNS / "exp025_best_child_score/seed_20",
    3: RUNS / "exp027_tree_search_child_rule/children_count/seed_1",
}
VALIDATION_PARTS = ("simulation set", "first half of the others", "second half of the others")
ACTIONS = gnn.Actions(shrink=False, dropout=False)
EPOCHS_WITH_AVERAGED_WEIGHTS = (5, 10, 15, 20, 30)
AVERAGE_DECAYS = (0.97, 0.99)  # the average reaches back about 33 and 100 training steps; an epoch of scoring has 36
NO_ACTION = -1  # the "action" of the measurement that trains the network on as it is


@dataclass(frozen=True)
class Sizes:
    """How much is measured."""

    generations: tuple[int, ...] = (1, 4, 7)  # a network is measured after training these generations
    epochs: int = 30
    actions: int = 24
    values_measured_twice: int = 2  # so many actions get a second value, which shows how exact a value is
    scoring_seeds: int = 4
    scoring_epochs: int = 30
    children: int = 8
    child_scoring_epochs: int = 10


QUICK_CHECK = Sizes(generations=(0, 1), epochs=2, actions=3, values_measured_twice=1, scoring_seeds=2,
                    scoring_epochs=2, children=2, child_scoring_epochs=1)


# --- the images --------------------------------------------------------------------------------------------


class ShuffledBatches:
    """The simulation set: each epoch gives its images in a new order, not augmented."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, batch_size: int) -> None:
        self.images, self.labels, self.batch_size = images, labels, batch_size

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        for chosen in torch.randperm(len(self.labels), device=self.labels.device).split(self.batch_size):
            yield self.images[chosen], self.labels[chosen]


class ValidationImages:
    """The validation images with the part (``VALIDATION_PARTS``) each belongs to."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, part_of_image: torch.Tensor,
                 batch_size: int = 500) -> None:
        self.images, self.labels, self.part_of_image, self.batch_size = images, labels, part_of_image, batch_size
        self.images_of_part = torch.bincount(part_of_image, minlength=len(VALIDATION_PARTS))

    @torch.no_grad()
    def measure(self, model: nn.Module, criterion: nn.CrossEntropyLoss) -> dict[str, list[float]]:
        """Accuracy and loss of *model* on each part."""
        model.eval()
        outputs = torch.cat([model(images) for images in self.images.split(self.batch_size)])
        losses = nn.functional.cross_entropy(outputs, self.labels, reduction="none",
                                             label_smoothing=criterion.label_smoothing)
        correct = (outputs.argmax(dim=1) == self.labels).float()
        return {"accuracy": self._mean_of_each_part(correct), "loss": self._mean_of_each_part(losses)}

    def _mean_of_each_part(self, values: torch.Tensor) -> list[float]:
        sums = torch.bincount(self.part_of_image, weights=values.double(), minlength=len(VALIDATION_PARTS))
        return [round(mean, 5) for mean in (sums / self.images_of_part).tolist()]


@dataclass
class Data:
    """What the measurements train on and are measured on."""

    training: Iterable  # augmented, all training images
    simulation_set: ShuffledBatches
    validation: ValidationImages


def cifar10_data(network: int, device: str) -> Data:
    training, validation, _clean, _test = cifar10_loaders_in_memory(regression, device)
    simulation_set = gnn.SimulationSet("ccs", fraction=regression.SIMULATION_SET_FRACTION, seed=network)
    simulation_training, simulation_validation = simulation_set.loaders(
        training, validation, gnn.ClassificationTask(), regression.ResidualStarter())
    chosen = torch.tensor(simulation_training.dataset.indices)
    part_of_image = parts_of_validation_images(len(validation.dataset), simulation_validation.dataset.indices)
    return Data(
        training=training,
        simulation_set=ShuffledBatches(training.dataset.images[chosen].to(device), training.labels[chosen.to(device)],
                                       regression.BATCH_SIZE),
        validation=ValidationImages(validation.dataset.images.to(device), validation.labels, part_of_image.to(device)))


def parts_of_validation_images(count: int, in_simulation_set: list[int]) -> torch.Tensor:
    """0 for the images of the simulation set; the others are split at random into 1 and 2."""
    part_of_image = torch.zeros(count, dtype=torch.long)
    others = torch.ones(count, dtype=torch.bool)
    others[in_simulation_set] = False
    others = others.nonzero().flatten()
    others = others[torch.randperm(len(others), generator=torch.Generator().manual_seed(28))]
    half = len(others) // 2
    part_of_image[others[:half]] = 1
    part_of_image[others[half:]] = 2
    return part_of_image


# --- training ----------------------------------------------------------------------------------------------


def learning_rate(epoch: int) -> float:
    """The regression's: from 0.1 to 0.001 along a cosine over 450 epochs."""
    last = regression.SCHEDULE_EPOCHS - 1
    return 0.001 + (0.1 - 0.001) * (1 + math.cos(math.pi * min(epoch, last) / last)) / 2


class AveragedWeights:
    """The running average of everything a network learns, its normalization statistics included."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.current = [tensor for tensor in model.state_dict().values() if tensor.is_floating_point()]
        self.average = [tensor.clone() for tensor in self.current]

    @torch.no_grad()
    def add_the_current_weights(self) -> None:
        torch._foreach_lerp_(self.average, self.current, 1 - self.decay)

    @torch.no_grad()
    def exchange_with_the_network(self) -> None:
        """Put the average into the network and keep the network's own weights here; a second call puts them back."""
        own_weights = [tensor.clone() for tensor in self.current]
        torch._foreach_copy_(self.current, self.average)
        self.average = own_weights


def train(model: nn.Module, batches: Iterable, epochs: range, validation: ValidationImages,
          average_weights: bool = False) -> list[dict]:
    """Train *model* as the library does in the regression, with the learning rate of *epochs*; one entry per epoch."""
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0001)
    averages = [AveragedWeights(model, decay) for decay in AVERAGE_DECAYS] if average_weights else []
    curve = []
    for number, epoch in enumerate(epochs, start=1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(epoch)
        model.train()
        summed_loss, count = 0.0, 0
        for images, labels in batches:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for average in averages:
                average.add_the_current_weights()
            summed_loss += loss_value * len(labels)
            count += len(labels)
        entry = {"train_loss": round(summed_loss / max(count, 1), 5), **validation.measure(model, criterion)}
        if number in EPOCHS_WITH_AVERAGED_WEIGHTS:
            for average in averages:
                average.exchange_with_the_network()
                entry[f"averaged_{average.decay}"] = validation.measure(model, criterion)
                average.exchange_with_the_network()
        curve.append(entry)
    return curve


# --- a network and its actions -----------------------------------------------------------------------------


def recorded_actions(run_folder: Path) -> list[str]:
    """The actions a finished whole training chose, one for each generation but the last."""
    run = json.loads((run_folder / "run.json").read_text(encoding="utf-8"))
    return [text_without_spaces_and_seeds(search["chosen_action"]) for search in run["searches"]]


class GrownNetwork:
    """The regression's starting network, grown by recorded actions. It can be rebuilt from its folder."""

    def __init__(self, number: int, growth: list[str], device: str) -> None:
        self.number = number
        self.growth = growth
        self.device = device
        gnn.seed_all(number)
        self.captured = gnn.capture_model(regression.ResidualStarter().to(device), (1, 3, 32, 32))
        self.history: list[dict] = []  # the position and the text of each action so far

    def allowed_actions(self) -> list:
        """The same list, with the same new layers, every time it is asked for in one generation."""
        gnn.seed_all(1000 * self.number + len(self.history))
        return gnn.list_candidate_actions(self.captured, ACTIONS)

    def grow_by_the_next_recorded_action(self) -> None:
        wanted = self.growth[len(self.history)]
        same = [position for position, action in enumerate(self.allowed_actions())
                if text_without_spaces_and_seeds(action) == wanted]
        if not same:
            raise ValueError(f"Network {self.number} does not allow the recorded action {wanted}.")
        self._apply(same[0])

    def _apply(self, position: int) -> None:
        action = self.allowed_actions()[position]
        self.history.append({"position": position, "action": text_of(action)})
        action.execute(self.captured)

    def copy_with(self, actions: list, seed: int):
        """A copy of the captured network with *actions* applied, as the search builds a candidate: the new weights
        depend on *seed* only, and the listed actions stay unused."""
        torch.manual_seed(seed)
        captured = copy.deepcopy(self.captured)
        for action in actions:
            copy.deepcopy(action).execute(captured)
        captured.gm.to(self.device)
        return captured

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({"history": self.history, "weights": self.captured.gm.state_dict()}, folder / "weights.pt")

    def load(self, folder: Path) -> None:
        saved = torch.load(folder / "weights.pt", map_location=self.device)
        for step in saved["history"][len(self.history):]:
            self._apply(step["position"])
            if self.history[-1] != step:
                raise ValueError(f"The network of {folder} cannot be rebuilt: {step} is now {self.history[-1]}")
        self.captured.gm.to(self.device).load_state_dict(saved["weights"])


def text_of(action: object) -> str:
    return " ".join(str(action).split())


def text_without_spaces_and_seeds(action: object) -> str:
    """The same action is listed again with another seed for its new weights, so the seeds are left out."""
    return re.sub(r"\s+", "", re.sub(r", \d{7,}", "", str(action)))


# --- the measurements of one network ----------------------------------------------------------------------


class MeasurementFile:
    """One line per finished measurement. What is in the file is not measured again."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.finished = {measurement_key(line) for line in self.lines()}

    def lines(self) -> list[dict]:
        if not self.path.is_file():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def add(self, measurement: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as file:
            file.write(json.dumps(measurement) + "\n")
        self.finished.add(measurement_key(measurement))


def measurement_key(measurement: dict) -> tuple:
    return tuple(measurement[name] for name in ("kind", "action", "seed", "child"))


class NetworkMeasurements:
    """Grows one network and measures its actions at the wanted generations."""

    def __init__(self, network: GrownNetwork, data: Data, sizes: Sizes, output: Path) -> None:
        self.network, self.data, self.sizes = network, data, sizes
        self.folder = output / f"network_{network.number}"
        self.started = time.time()
        self.done = 0

    def run(self) -> None:
        for generation in range(max(self.sizes.generations) + 1):
            self._reach_the_end_of(generation)
            if generation in self.sizes.generations:
                self._measure(generation)
        self._write_progress("complete", None)

    def _reach_the_end_of(self, generation: int) -> None:
        """The network as it is after training *generation*, from its folder when an earlier start got there."""
        folder = self._folder(generation)
        if (folder / "weights.pt").is_file():
            self.network.load(folder)
            return
        self._write_progress("running", f"generation {generation}: training")
        if generation > 0:
            self.network.grow_by_the_next_recorded_action()
        torch.manual_seed(1000 * self.network.number + generation)
        curve = train(self.network.captured.gm.to(self.network.device), self.data.training,
                      self._epochs_of(generation), self.data.validation)
        regression.write_json(folder / "training.json", {"curve": curve, "history": self.network.history,
                                                         "parameters": self.network.captured.param_count()})
        self.network.save(folder)

    def _folder(self, generation: int) -> Path:
        return self.folder / f"generation_{generation}"

    def _epochs_of(self, generation: int) -> range:
        return range(generation * self.sizes.epochs, (generation + 1) * self.sizes.epochs)

    def _measure(self, generation: int) -> None:
        folder = self._folder(generation)
        allowed = self.network.allowed_actions()
        drawn = random.Random(f"actions/{self.network.number}/{generation}").sample(
            range(len(allowed)), min(self.sizes.actions, len(allowed)))
        actions = [allowed[position] for position in drawn]
        regression.write_json(folder / "network.json", {
            "network": self.network.number, "generation": generation, "history": self.network.history,
            "parameters": self.network.captured.param_count(), "allowed_actions": len(allowed),
            "actions": [{"type": type(action).__name__, "action": text_of(action),
                         "parameters": self.network.copy_with([action], seed=0).param_count()} for action in actions]})
        file = MeasurementFile(folder / "measurements.jsonl")
        for seed in range(self.sizes.scoring_seeds):
            for number, action in enumerate(actions):
                self._measure_score(file, number, action, seed)
        for repeat, repeated in enumerate((actions, actions[:self.sizes.values_measured_twice])):
            self._measure_value(file, generation, NO_ACTION, [], repeat)
            for number, action in enumerate(repeated):
                self._measure_value(file, generation, number, [action], repeat)
        for number, action in enumerate(actions):
            self._measure_children(file, generation, number, action)

    def _measure_score(self, file: MeasurementFile, number: int, action: object, seed: int) -> None:
        key = {"kind": "score", "action": number, "seed": seed, "child": None}
        if measurement_key(key) in file.finished:
            return
        self._write_progress("running", f"{file.path.parent.name}: score of action {number}, seed {seed}")
        file.add({**key, "curve": self._score_curve([action], seed, self.sizes.scoring_epochs)})

    def _score_curve(self, actions: list, seed: int, epochs: int) -> list[dict]:
        """As the search scores a candidate: the same seed for the new weights and for the training, and the learning
        rate of the first epochs of a run."""
        captured = self.network.copy_with(actions, seed)
        torch.manual_seed(seed)
        return train(captured.gm, self.data.simulation_set, range(epochs), self.data.validation, average_weights=True)

    def _measure_value(self, file: MeasurementFile, generation: int, number: int, actions: list, repeat: int) -> None:
        key = {"kind": "value", "action": number, "seed": repeat, "child": None}
        if measurement_key(key) in file.finished:
            return
        self._write_progress("running", f"{file.path.parent.name}: value of action {number}, repeat {repeat}")
        seed = 100 + repeat  # not a seed of the scores
        captured = self.network.copy_with(actions, seed)
        torch.manual_seed(seed)
        file.add({**key, "curve": train(captured.gm, self.data.training, self._epochs_of(generation + 1),
                                        self.data.validation)})

    def _measure_children(self, file: MeasurementFile, generation: int, number: int, action: object) -> None:
        parent = self.network.copy_with([action], seed=0)
        gnn.seed_all(1000 * self.network.number + len(self.network.history))
        allowed = gnn.list_candidate_actions(parent, ACTIONS)
        drawn = random.Random(f"children/{self.network.number}/{generation}/{number}").sample(
            range(len(allowed)), min(self.sizes.children, len(allowed)))
        for position in drawn:
            key = {"kind": "child", "action": number, "seed": 0, "child": position}
            if measurement_key(key) in file.finished:
                continue
            self._write_progress("running", f"{file.path.parent.name}: children of action {number}")
            curve = self._score_curve([action, allowed[position]], 0, self.sizes.child_scoring_epochs)
            file.add({**key, "child_type": type(allowed[position]).__name__, "curve": curve})

    def _write_progress(self, status: str, running: str | None) -> None:
        regression.write_json(self.folder / "progress.json", {
            "status": status, "running": running, "measurements_in_this_start": self.done,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "elapsed_seconds": round(time.time() - self.started)})
        self.done += status == "running"


# --- running it --------------------------------------------------------------------------------------------


def measure_one_network(number: int, output: Path, sizes: Sizes) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True  # faster convolutions, the same calculation
    network = GrownNetwork(number, recorded_actions(RECORDED_GROWTHS[number]), device)
    NetworkMeasurements(network, cifar10_data(number, device), sizes, output).run()


def measure_in_its_own_process(number: int, output: Path, quick_check: bool) -> None:
    folder = output / f"network_{number}"
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(Path(__file__).resolve()), "--one-network", str(number), "--output", str(output)]
    if quick_check:
        command.append("--quick-check")
    regression.log(f"START network {number}")
    with open(folder / "output.log", "a", encoding="utf-8") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    regression.log(f"DONE network {number}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--networks", nargs="+", type=int, choices=list(RECORDED_GROWTHS))
    parser.add_argument("--at-the-same-time", type=int, default=1, help="how many networks share the GPU")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quick-check", action="store_true", help="very little of everything, to test the script")
    parser.add_argument("--one-network", type=int, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    usual_output = OUTPUT.with_name(OUTPUT.name + "_quick_check") if arguments.quick_check else OUTPUT
    output = (arguments.output or usual_output).resolve()
    if arguments.one_network is not None:
        measure_one_network(arguments.one_network, output, QUICK_CHECK if arguments.quick_check else Sizes())
        return
    exp024.write_code_version(output)
    networks = arguments.networks or ([1] if arguments.quick_check else list(RECORDED_GROWTHS))
    with ThreadPoolExecutor(arguments.at_the_same_time) as threads:
        measured = [threads.submit(measure_in_its_own_process, number, output, arguments.quick_check)
                    for number in networks]
    for network in measured:
        network.result()  # a network that failed raises its error here, after the others have finished


if __name__ == "__main__":
    main()
