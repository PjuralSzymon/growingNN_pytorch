"""Experiment 036: does growingnn still grow CIFAR-10 networks as well, now that AddNeurons copies neurons?

AddNeurons makes copies of neurons and calculates how different they should be (report 021). The CIFAR-10 regression alone
cannot check this: its network has no hidden dense layer, so the search is never offered AddNeurons there. So there are two
parts:

    add_neurons   A small network with two dense layers of 8 neurons, which are soon too narrow. The search chooses all actions
                  by itself, and here it can choose AddNeurons (in the runs of 20 December it did in 36 of 45 cases, and
                  otherwise took a normalization or a wider convolution). 5 seeds, about 18 minutes each.
    regression    The usual CIFAR-10 regression (tests/regression/training/cifar10_growth_regression.py), unchanged. It shows
                  whether the other actions still work. 1 seed, about 5 hours.

Nothing forces AddNeurons. A run in which the search never chooses it counts like every other one.

Both parts are compared with saved runs of the same recipe and the same seeds, made on this computer in December 2026
(EARLIER_ADD_NEURONS_RUNS, EARLIER_REGRESSIONS). Since then neither the search nor the training changed in growingnn/, only
AddNeurons:

    before AddNeurons made copies   the library at commit 1a045d4 (for the regression: at f461fd4, a week older)
    20 December                     copies with the same formula as now. The loss and the Change in it were measured on 2,000
                                    validation examples. Now the loss comes from the training, and the Change from 100 examples.

Rules, fixed before the first run:

- add_neurons: the test accuracy after the last generation counts. The library now is better (worse) than an earlier one when
  the mean of the differences with the same seed is above (below) zero by more than twice its standard error. Good is: better
  than before AddNeurons made copies, and not worse than on 20 December.
- regression: the mean validation accuracy of the last 10 epochs counts, because single epochs jump by several points. Good is:
  at most 2 points below the lowest earlier run (the three earlier runs are within 1 point). One seed can only show a big loss.

The search of the regression has 25 minutes, so on a slower or busy GPU it measures less and the networks stay smaller. So its
number of measurements is saved too: with clearly fewer than in the earlier runs, the accuracies cannot be compared. The search
of the part add_neurons has no time limit.

Every finished run is ``<part>/seed_<n>/run.json``, and the experiment board in ``seed_<n>/board`` shows a running one.
``progress.json`` and ``summary.json`` are rewritten after every run, and finished runs are not trained again. Run from the
repository root, with nothing else on the GPU:

    python experiments/train_cifar10_exp036_add_neurons_regression.py
    python experiments/train_cifar10_exp036_add_neurons_regression.py --part add_neurons --seeds 1 2
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import growingnn as gnn  # noqa: E402
import growingnn.core.config as growingnn_config  # noqa: E402
from experiments.train_cifar10_exp014_1_regression_check_for_finalists import regression, write_code_version  # noqa: E402

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp036_add_neurons_regression"
SEEDS = {"add_neurons": [1, 2, 3, 4, 5], "regression": [1]}  # the short part first

GENERATIONS = 10
EPOCHS = 30
SCORING_EPOCHS = 10
BATCH_SIZE = 128
SIMULATION_SET_FRACTION = 0.10
DENSE_NEURONS = 8
TRAINING_IMAGES = 45_000
CROP_PADDING = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Test accuracy after the last generation, by seed (Experiment 028, 18 and 20 December 2026).
EARLIER_ADD_NEURONS_RUNS = {
    "before AddNeurons made copies": {1: 0.7153, 2: 0.7357, 3: 0.7202, 4: 0.6961, 5: 0.7028},
    "20 December": {1: 0.7392, 2: 0.7633, 3: 0.7629, 4: 0.7780, 5: 0.7891},
}
# Runs of the regression since wider convolutions keep the output of the network (10 December 2026).
EARLIER_REGRESSIONS = {
    "before AddNeurons made copies, seed 1": {"mean_validation_accuracy_of_last_epochs": 0.8052, "final_test_accuracy": 0.8194, "parameters": 307_928, "measurements": 1147},
    "before AddNeurons made copies, seed 2": {"mean_validation_accuracy_of_last_epochs": 0.8021, "final_test_accuracy": 0.8214, "parameters": 271_792, "measurements": 1311},
    "20 December, seed 1": {"mean_validation_accuracy_of_last_epochs": 0.7966, "final_test_accuracy": 0.8067, "parameters": 277_888, "measurements": 729},
}
LAST_EPOCHS = 10
ALLOWED_LOSS = 0.02
STANDARD_ERRORS = 2


# ---------------------------------------------------------------- data of the part add_neurons

class ImagesOnTheDevice(Dataset):
    """CIFAR-10 images that stay on the GPU. A DataLoader reads (and augments) a whole batch at once, which is much faster
    than one image at a time."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, augment: bool = False) -> None:
        self.images, self.labels, self.augment = images, labels, augment
        self.targets = labels.cpu()  # growingnn balances the classes of its simulation set with them

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        chosen = torch.as_tensor(indices, device=self.images.device)
        images = self.images[chosen]
        return list(zip(random_crop_and_flip(images) if self.augment else images, self.labels[chosen]))


def random_crop_and_flip(images: torch.Tensor) -> torch.Tensor:
    count, _, height, width = images.shape
    padded = F.pad(images, (CROP_PADDING,) * 4)
    top, left = torch.randint(0, 2 * CROP_PADDING + 1, (2, count, 1), device=images.device)
    rows, columns = top + torch.arange(height, device=images.device), left + torch.arange(width, device=images.device)
    flipped = torch.rand(count, 1, device=images.device) < 0.5
    columns = torch.where(flipped, columns.flip(1), columns)
    examples = torch.arange(count, device=images.device)[:, None, None]
    return padded[examples, :, rows[:, :, None], columns[:, None, :]].permute(0, 3, 1, 2)


def images_and_labels(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    folder = regression.DATA_DIR
    data = datasets.CIFAR10(folder, train=train, download=not (folder / "cifar-10-batches-py").is_dir())
    pixels = torch.as_tensor(data.data, device=DEVICE).permute(0, 3, 1, 2).float() / 255
    mean, std = (torch.tensor(values, device=DEVICE).view(3, 1, 1) for values in (regression.CIFAR10_MEAN, regression.CIFAR10_STD))
    return (pixels - mean) / std, torch.as_tensor(data.targets, device=DEVICE)


def cifar10_loaders() -> tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    """Augmented training images, validation, the training images without augmentation (for the simulation set), and test."""
    images, labels = images_and_labels(train=True)
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(0)).to(DEVICE)
    training, validation = order[:TRAINING_IMAGES], order[TRAINING_IMAGES:]
    return (DataLoader(ImagesOnTheDevice(images[training], labels[training], augment=True), batch_size=BATCH_SIZE, shuffle=True),
            DataLoader(ImagesOnTheDevice(images[validation], labels[validation]), batch_size=BATCH_SIZE),
            DataLoader(ImagesOnTheDevice(images[training], labels[training]), batch_size=BATCH_SIZE),
            DataLoader(ImagesOnTheDevice(*images_and_labels(train=False)), batch_size=BATCH_SIZE))


# ---------------------------------------------------------------- the two parts

class NetworkWithDenseLayers(nn.Module):
    """Two convolutions that halve the picture, then two dense layers of DENSE_NEURONS neurons."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1, self.norm1 = nn.Conv2d(3, 8, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(8)
        self.conv2, self.norm2 = nn.Conv2d(8, 16, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(16)
        self.dense1 = nn.Linear(16 * 8 * 8, DENSE_NEURONS)
        self.dense2 = nn.Linear(DENSE_NEURONS, DENSE_NEURONS)
        self.output = nn.Linear(DENSE_NEURONS, 10)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = torch.relu(self.norm1(self.conv1(images)))
        features = torch.relu(self.norm2(self.conv2(features)))
        features = torch.relu(self.dense1(features.flatten(1)))
        return self.output(torch.relu(self.dense2(features)))


def train_add_neurons(seed: int, folder: Path) -> dict:
    gnn.seed_all(seed)
    model = NetworkWithDenseLayers()
    train, val, clean_train, test = cifar10_loaders()
    _, history = gnn.train_generations(
        model, train, val, test=test,
        generations=GENERATIONS,
        epochs=EPOCHS,
        criterion=nn.CrossEntropyLoss(label_smoothing=0.1),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0001),
        max_grad_norm=1.0,
        learning_rate=gnn.Cosine(start=0.1, end=0.001),
        # No time limit: every candidate is measured once, and the best four twice more on all validation images.
        search=gnn.MonteCarlo(seconds=0, scoring_epochs=SCORING_EPOCHS, ucb_c=1.0, rollout_depth=0,
                              score=gnn.Score(accuracy=1.0, parameters=0.0, average_last_epochs=2)),
        simulation_set=gnn.SimulationSet("ccs", fraction=SIMULATION_SET_FRACTION, source=clean_train, seed=seed),
        actions=gnn.Actions(shrink=False, dropout=False),
        board=gnn.Board(folder / "board", name="AddNeurons on CIFAR-10", dataset="cifar10", experiment_id=f"exp036_add_neurons_seed{seed}"),
        quiet=True,
    )
    return {"seed": seed, "final_test_accuracy": history["test_acc"][-1], "final_validation_accuracy": history["val_acc"][-1],
            "parameters": history["param_count"][-1], "actions": actions_and_what_followed(history, EPOCHS),
            "history": {name: history[name] for name in ("train_loss", "val_loss", "train_acc", "val_acc", "test_acc", "param_count", "lr")}}


def actions_and_what_followed(history: dict[str, list], epochs: int) -> list[dict]:
    """Every action with the validation accuracy before it, right after it, and after the generation that trained the grown
    network, and the parameters it left."""
    names = ("generation", "name", "from", "to", "val_acc_before", "val_acc_after")
    found = []
    for generation, name, source, target, before, right_after in zip(*(history[f"action_{key}"] for key in names)):
        end_of_the_next_generation = (generation + 2) * epochs - 1
        found.append({"generation": generation, "name": name, "from": source, "to": target, "validation_accuracy_before": before,
                      "validation_accuracy_right_after": right_after, "validation_accuracy_after_training": history["val_acc"][end_of_the_next_generation],
                      "parameters_after": history["param_count"][end_of_the_next_generation]})
    return found


def train_regression(seed: int, folder: Path) -> dict:
    result = regression.train_seed(seed, folder)
    accuracy = torch.load(folder / "history.pt", weights_only=False)["val_acc"]
    return result | {"mean_validation_accuracy_of_last_epochs": statistics.mean(accuracy[-LAST_EPOCHS:]), "measurements": measurements_of_the_searches(folder / "board")}


def measurements_of_the_searches(board: Path) -> int:
    """How many candidate trainings all searches of a run made within their time."""
    searches = [json.loads(path.read_text(encoding="utf-8")) for path in board.glob("simulations/simulation_gen_*.json")]
    return sum(candidate["visits"] for search in searches for candidate in search["candidates"])


# ---------------------------------------------------------------- results

def compared(now: dict[int, float], earlier: dict[int, float]) -> dict:
    """The differences of the accuracy for every seed that both have, and what they say about the library now."""
    differences = [now[seed] - earlier[seed] for seed in sorted(now) if seed in earlier]
    if len(differences) < 2:
        return {"differences": differences, "mean": None, "standard_error": None, "verdict": None}
    mean, standard_error = statistics.mean(differences), statistics.stdev(differences) / math.sqrt(len(differences))
    verdict = "better" if mean > STANDARD_ERRORS * standard_error else "worse" if mean < -STANDARD_ERRORS * standard_error else "no clear difference"
    return {"differences": differences, "mean": mean, "standard_error": standard_error, "verdict": verdict}


def lowest_good_accuracy() -> float:
    return min(run["mean_validation_accuracy_of_last_epochs"] for run in EARLIER_REGRESSIONS.values()) - ALLOWED_LOSS


def results_so_far(output: Path) -> dict:
    """Both parts, from the runs that are finished."""
    runs = {part: regression.finished_runs(output / part) for part in SEEDS}
    accuracy = {run["seed"]: run["final_test_accuracy"] for run in runs["add_neurons"]}
    regressions = [run | {"good": run["mean_validation_accuracy_of_last_epochs"] >= lowest_good_accuracy()} for run in runs["regression"]]
    return {"add_neurons": {"runs": runs["add_neurons"], "test_accuracy": accuracy, "earlier_runs": EARLIER_ADD_NEURONS_RUNS,
                            "compared_with": {name: compared(accuracy, earlier) for name, earlier in EARLIER_ADD_NEURONS_RUNS.items()}},
            "regression": {"runs": regressions, "earlier_runs": EARLIER_REGRESSIONS, "lowest_good_accuracy": lowest_good_accuracy()}}


def write_summary(output: Path, status: str, units: list[tuple[str, int]], running: str | None, started: float) -> None:
    progress = {"status": status, "done": sum((output / part / f"seed_{seed}/run.json").is_file() for part, seed in units), "total": len(units),
                "running": running, "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
                "updated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_seconds": round(time.time() - started)}
    regression.write_json(output / "progress.json", progress)
    regression.write_json(output / "summary.json", progress | results_so_far(output))


def log_results(results: dict) -> None:
    for name, found in results["add_neurons"]["compared_with"].items():
        if found["verdict"]:
            regression.log(f"RESULT add_neurons, now against {name}: {100 * found['mean']:+.1f} +- {100 * found['standard_error']:.1f} points of test accuracy, "
                           f"{len(found['differences'])} seeds: {found['verdict']}")
    for run in results["regression"]["runs"]:
        regression.log(f"RESULT regression, seed {run['seed']}: {in_words(run)}: {'good' if run['good'] else 'NOT GOOD'} (good from {100 * lowest_good_accuracy():.1f}%)")
    if results["regression"]["runs"]:
        for name, run in EARLIER_REGRESSIONS.items():
            regression.log(f"earlier regression, {name}: {in_words(run)}")


def in_words(run: dict) -> str:
    return (f"validation {100 * run['mean_validation_accuracy_of_last_epochs']:.1f}% (mean of the last {LAST_EPOCHS} epochs), test {100 * run['final_test_accuracy']:.1f}%, "
            f"{run['parameters']:,} parameters, {run['measurements']:,} measurements in the searches")


def log_run(part: str, result: dict) -> None:
    regression.log(f"DONE {part}, seed {result['seed']}: test {result['final_test_accuracy']:.4f}, {result['parameters']:,} parameters, {result['seconds'] / 60:.0f} minutes")
    if part == "add_neurons":
        for action in result["actions"]:
            before, right_after, after_training = (100 * action[f"validation_accuracy_{when}"] for when in ("before", "right_after", "after_training"))
            regression.log(f"  after generation {action['generation']}: {action['name']} {action['from']} {action['to']}: validation {before:.1f}% -> {right_after:.1f}% right after "
                           f"-> {after_training:.1f}% after the next generation, {action['parameters_after']:,} parameters")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=SEEDS, help="only this part; both when not given")
    parser.add_argument("--seeds", nargs="+", type=int, help="other seeds than those of the part")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    parts = [arguments.part] if arguments.part else list(SEEDS)
    units = [(part, seed) for part in parts for seed in arguments.seeds or SEEDS[part]]
    started, status = time.time(), "failed"
    write_code_version(arguments.output)
    try:
        for part, seed in units:
            folder = arguments.output / part / f"seed_{seed}"
            if (folder / "run.json").is_file():
                regression.log(f"SKIP {part}, seed {seed}: already finished")
                continue
            write_summary(arguments.output, "running", units, f"{part}, seed {seed}", started)
            regression.log(f"START {part}, seed {seed}")
            run_started = time.time()
            result = train_add_neurons(seed, folder) if part == "add_neurons" else train_regression(seed, folder)
            result["seconds"] = round(time.time() - run_started)
            regression.write_json(folder / "run.json", result)
            log_run(part, result)
        status = "complete"
    finally:
        write_summary(arguments.output, status, units, None, started)
    log_results(results_so_far(arguments.output))


if __name__ == "__main__":
    main()
