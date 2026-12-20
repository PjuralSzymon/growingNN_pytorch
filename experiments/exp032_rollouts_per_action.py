"""Experiment 032: how many rollouts does the Boltzmann search need, and how low should its temperature be?

A rollout measures one action once. A search does ``rollouts_per_action`` rollouts for each possible action. Good
actions are measured more often, and there is no limit for one action: after 3 measurements every further one halves its
chance, so at some point the search prefers to try the others. Two settings are tested:

- **rollouts per action**: 4, 5, 6 and 7, without a maximum for the whole search;
- **temperature**: 0.005 is the library's. With a lower one the search stays longer with the best actions (exploitation),
  with a higher one it turns to the others earlier (exploration). Half of it and twice as much are trained, with 4
  rollouts per action.

Experiment 031 also did 4 rollouts per action, but there no action was measured more than 4 times. So every action was
measured exactly 4 times, and neither the temperature nor the scores had any influence on it. Its results stand next to
the ones here: they show what the limit did.

The experiment has two parts, because whole trainings differ by several points from seed to seed and cannot show small
differences.

1. ``choices``: how good are the actions that a search chooses? Experiment 028 measured the real value of the actions of
   6 networks, and 4 scores of each. Here every action gets 16 more scores. Then searches with 1 to 7 rollouts per
   action and 4 temperatures are replayed many times on these numbers, as in Experiment 029. The gain is the value of
   the chosen action minus the mean value of all actions of the network. Settings are compared network by network, and
   the interval in the results is over the networks.
2. ``trainings``: the CIFAR-10 growth regression as in Experiments 030 and 031, with ``SETTINGS_TO_TRAIN`` on seeds 1, 2
   and 3. All settings are trained with seed 1 first, then with seed 2, and so on.

Rules for the trainings, fixed before the first one: the compared value is the mean validation accuracy of the last 10
epochs, because a single epoch jumps by several points. A setting is better (worse) than ``USUAL``, 4 rollouts with the
library's temperature, when the mean of its differences with the same seeds is above (below) zero by more than their
standard error.

Results: <output>/choices/results.json and <output>/trainings/summary.json, written again after every finished step. A
rerun goes on where it stopped. Run from the repository root, with nothing else on the GPU:

    python experiments/exp032_rollouts_per_action.py choices
    python experiments/exp032_rollouts_per_action.py trainings

``--seeds`` and ``--settings`` train only a part of the second one. ``--quick-check`` does very little of everything
into its own folder, to test the script.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn.core.config as growingnn_config  # noqa: E402
from experiments import exp028_value_of_every_action as exp028  # noqa: E402
from experiments import exp029_searches_on_measured_actions as exp029  # noqa: E402
from experiments import exp030_boltzmann_search as exp030  # noqa: E402
from experiments import exp031_boltzmann_search_more_rollouts as exp031  # noqa: E402

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

regression = exp030.regression

OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp032_rollouts_per_action"
NO_MAXIMUM = 1_000_000  # rollouts of one search; more than any search can do
LAST_EPOCHS = 10


@dataclass(frozen=True)
class Setting:
    """The settings of one search. Those that are not named are the library's."""

    rollouts_per_action: int
    temperature: float = growingnn_config.BS_TEMPERATURE
    visit_patience: int = growingnn_config.BS_VISIT_PATIENCE
    visit_decay: float = growingnn_config.BS_VISIT_DECAY

    @property
    def name(self) -> str:
        if self == AS_IN_031:
            return "4 rollouts per action, at most 4 for one (031)"
        return f"{self.rollouts_per_action} rollouts per action, temperature {self.temperature:g}"

    @property
    def folder(self) -> str:
        return f"rollouts_{self.rollouts_per_action}_temperature_{self.temperature:g}"

    @property
    def search_settings(self) -> dict:
        return {"rollouts_per_action": float(self.rollouts_per_action), "max_rollouts": NO_MAXIMUM, **self.how_it_chooses}

    @property
    def how_it_chooses(self) -> dict:
        return {"temperature": self.temperature, "visit_patience": self.visit_patience, "visit_decay": self.visit_decay}


USUAL = Setting(4)
AS_IN_031 = Setting(4, visit_patience=3, visit_decay=1e-300)  # a fifth measurement has practically no chance
SETTINGS_TO_TRAIN = (USUAL, Setting(5), Setting(6), Setting(7), Setting(4, temperature=0.0025), Setting(4, temperature=0.01))
SETTINGS_TO_REPLAY = (AS_IN_031, *(Setting(rollouts, temperature) for temperature in (0.0025, 0.005, 0.01, 0.02)
                                   for rollouts in range(1, 8)))


# --- part 1: the choices of replayed searches ------------------------------------------------------------------


@dataclass(frozen=True)
class SizesOfTheChoices:
    networks: int | None = None  # None: all that Experiment 028 measured completely
    scores: int = 20  # of each action, the 4 of Experiment 028 included
    replays: int = 2_000


def completely_measured_folders(measurements: Path) -> list[Path]:
    folders = [path.parent for path in sorted(measurements.glob("network_*/generation_*/measurements.jsonl"))]
    return [folder for folder in folders if exp029.MeasuredNetwork(folder).is_complete()]


def file_of_more_scores(folder: Path, output: Path) -> Path:
    return output / folder.parent.name / folder.name / "more_scores.jsonl"


def actions_of(network: exp028.GrownNetwork, folder: Path) -> list:
    """The actions that Experiment 028 measured in *folder*, in its order."""
    measured = json.loads((folder / "network.json").read_text(encoding="utf-8"))["actions"]
    allowed = {exp028.text_of(action): action for action in network.allowed_actions()}
    return [allowed[action["action"]] for action in measured]


def measure_more_scores(folder: Path, output: Path, scores: int) -> None:
    """Score every action of *folder* with more training seeds, as Experiment 028 and the search do it."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    number = int(folder.parent.name.removeprefix("network_"))
    network = exp028.GrownNetwork(number, [], device)
    network.load(folder)
    actions, data = actions_of(network, folder), exp028.cifar10_data(number, device)
    path = file_of_more_scores(folder, output)
    path.parent.mkdir(parents=True, exist_ok=True)
    file = exp028.MeasurementFile(path)
    for seed in range(exp028.Sizes().scoring_seeds, scores):
        for position, action in enumerate(actions):
            key = {"kind": "score", "action": position, "seed": seed, "child": None}
            if exp028.measurement_key(key) in file.finished:
                continue
            captured = network.copy_with([action], seed)
            torch.manual_seed(seed)
            curve = exp028.train(captured.gm, data.simulation_set, range(regression.SCORING_EPOCHS), data.validation)
            file.add({**key, "curve": curve})
        regression.log(f"{folder.parent.name}, {folder.name}: seed {seed} of {scores - 1}")


class NetworkWithMoreScores(exp029.MeasuredNetwork):
    """A network of Experiment 028 with the scores of this experiment. A seed that not every action has yet is left
    out."""

    def __init__(self, folder: Path, output: Path) -> None:
        super().__init__(folder)
        lines = exp028.MeasurementFile(file_of_more_scores(folder, output)).lines()
        seeds = [line["seed"] for line in lines]
        self.measurements += [line for line in lines if seeds.count(line["seed"]) == self.number_of_actions]

    @property
    def scores_of_each_action(self) -> int:
        return self.scores(exp029.AS_IN_THE_LIBRARY).shape[1]


def mean_gain(job: tuple[NetworkWithMoreScores, Setting, int]) -> float:
    """What a search with *setting* wins over a random action on one network: the mean of many replays."""
    network, setting, replays = job
    search = exp029.LibrarySearch(setting.name, {**exp029.DEFAULTS, **setting.how_it_chooses})
    trainings = (setting.rollouts_per_action * network.number_of_actions,)
    chosen = [search.choices(exp029.MeasuredTree(network, exp029.AS_IN_THE_LIBRARY, seed), trainings, seed)[0]
              for seed in range(replays)]
    return float(network.values[chosen].mean() - network.values.mean())


def replayed_searches(networks: list[NetworkWithMoreScores], replays: int, processes: int) -> list[dict]:
    """The gain of every setting, and its difference to the usual one."""
    jobs = [(network, setting, replays) for setting in SETTINGS_TO_REPLAY for network in networks]
    with ProcessPoolExecutor(processes) as pool:
        gains = np.array(list(pool.map(mean_gain, jobs))).reshape(len(SETTINGS_TO_REPLAY), len(networks))
    usual = gains[SETTINGS_TO_REPLAY.index(USUAL)]
    return [{"setting": setting.name, "rollouts_per_action": setting.rollouts_per_action, "temperature": setting.temperature,
             "gain": exp029.mean_and_interval_over_networks(of_setting.tolist()),
             "more_than_usual": exp029.mean_and_interval_over_networks((of_setting - usual).tolist())}
            for setting, of_setting in zip(SETTINGS_TO_REPLAY, gains)]


def run_choices(output: Path, sizes: SizesOfTheChoices, processes: int) -> None:
    folders = completely_measured_folders(exp029.MEASUREMENTS)[:sizes.networks]
    results = {"status": "running", "done": 0, "total": len(folders), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for done, folder in enumerate(folders, start=1):
        regression.write_json(output / "progress.json", results)
        measure_more_scores(folder, output, sizes.scores)
        networks = [NetworkWithMoreScores(finished, output) for finished in folders[:done]]
        results |= {"status": "complete" if done == len(folders) else "running", "done": done,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        searches = replayed_searches(networks, sizes.replays, processes)
        regression.write_json(output / "results.json", {
            **results, "networks": [network.name for network in networks],
            "scores_of_each_action": min(network.scores_of_each_action for network in networks), "searches": searches})
    regression.write_json(output / "progress.json", results)
    print_choices(searches)


def print_choices(searches: list[dict]) -> None:
    print(f"\n{'In points of accuracy of the next generation':<48}{'gain':>8}{'more than usual':>18}{'95% interval':>18}")
    for row in searches:
        low, high = (100 * end for end in row["more_than_usual"]["interval_95"])
        print(f"{row['setting']:<48}{100 * row['gain']['mean']:>8.2f}{100 * row['more_than_usual']['mean']:>+18.2f}"
              f"{f'{low:+.2f} to {high:+.2f}':>18}")


# --- part 2: whole trainings -----------------------------------------------------------------------------------


def searches_of(folder: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((folder / "board/simulations").glob("simulation_gen_*.json"))]


def last_epochs_accuracy(folder: Path) -> float:
    epochs = json.loads((folder / "board/metrics/training.json").read_text(encoding="utf-8"))["epochs"]
    return statistics.fmean(epoch["valAcc"] for epoch in epochs[-LAST_EPOCHS:])


def with_facts_of_the_board(run: dict, folder: Path) -> dict:
    searches = searches_of(folder)
    return {**run, "accuracy_of_the_last_epochs": last_epochs_accuracy(folder),
            "rollouts": [search["rollouts"] for search in searches],
            "seconds_of_the_searches": round(sum(search["durationSec"] for search in searches))}


def runs_of_experiment_031() -> dict[int, dict]:
    """Its finished seeds. They had the same rollouts, but at most 4 measurements of one action."""
    return {seed: with_facts_of_the_board(run, exp031.OUTPUT / f"seed_{seed}")
            for seed, run in exp030.finished_runs(exp031.OUTPUT).items()}


def train(setting: Setting, seed: int, folder: Path) -> dict:
    run = exp030.train(seed, folder, setting.search_settings, f"032_{setting.folder}")
    return with_facts_of_the_board(run, folder)


def compared(runs: dict[int, dict], usual: dict[int, dict]) -> dict:
    """The differences of the accuracy for every seed that both have, and what they say."""
    differences = [runs[seed]["accuracy_of_the_last_epochs"] - usual[seed]["accuracy_of_the_last_epochs"]
                   for seed in sorted(runs) if seed in usual]
    if len(differences) < 2:
        return {"differences": differences, "mean": None, "standard_error": None, "verdict": None}
    mean, standard_error = statistics.fmean(differences), statistics.stdev(differences) / math.sqrt(len(differences))
    verdict = "better" if mean > standard_error else "worse" if mean < -standard_error else "no difference"
    return {"differences": differences, "mean": mean, "standard_error": standard_error, "verdict": verdict}


def write_summary(output: Path, status: str, total: int, running: str | None = None) -> dict:
    runs = {setting.folder: exp030.finished_runs(output / setting.folder) for setting in SETTINGS_TO_TRAIN}
    done, names = sum(map(len, runs.values())), {setting.folder: setting.name for setting in SETTINGS_TO_TRAIN}
    runs["experiment_031"], names["experiment_031"] = runs_of_experiment_031(), AS_IN_031.name
    summary = {"status": status, "done": done, "total": total, "running": running,
               "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "settings": [{"setting": names[folder], "folder": folder, "runs": of_setting,
                             "compared_with_usual": compared(of_setting, runs[USUAL.folder])}
                            for folder, of_setting in runs.items()]}
    regression.write_json(output / "summary.json", summary)
    return summary


def run_trainings(output: Path, settings: list[Setting], seeds: list[int]) -> None:
    status, total = "failed", len(settings) * len(seeds)
    try:
        for seed in seeds:
            for setting in settings:
                folder, title = output / setting.folder / f"seed_{seed}", f"{setting.name}, seed {seed}"
                if (folder / "run.json").is_file():
                    regression.log(f"SKIP {title}: already finished")
                    continue
                write_summary(output, "running", total, running=title)
                regression.log(f"START {title}")
                run = train(setting, seed, folder)
                regression.write_json(folder / "run.json", run)
                regression.log(f"DONE {title}: validation {run['accuracy_of_the_last_epochs']:.4f} (last {LAST_EPOCHS} "
                               f"epochs), test {run['final_test_accuracy']:.4f}, {run['parameters']} parameters, "
                               f"{sum(run['rollouts'])} rollouts, {run['seconds']} s")
        status = "complete"
    finally:
        summary = write_summary(output, status, total)
    print_trainings(summary)


def print_trainings(summary: dict) -> None:
    print(f"\n{'Validation accuracy, mean of the last epochs':<48}{'of each seed':>26}{'hours':>7}{'against the usual':>28}")
    for row in summary["settings"]:
        runs, compared = [row["runs"][seed] for seed in sorted(row["runs"])], row["compared_with_usual"]
        if not runs:
            continue
        accuracies = ", ".join(f"{run['accuracy_of_the_last_epochs']:.1%}" for run in runs)
        hours = statistics.fmean(run["seconds"] for run in runs) / 3600
        verdict = "" if compared["verdict"] is None else (
            f"{100 * compared['mean']:+.1f} +- {100 * compared['standard_error']:.1f}: {compared['verdict']}")
        print(f"{row['setting']:<48}{accuracies:>26}{hours:>7.1f}{verdict:>28}")


# --- running it ------------------------------------------------------------------------------------------------


def main() -> None:
    by_folder = {setting.folder: setting for setting in SETTINGS_TO_TRAIN}
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("part", choices=("choices", "trainings"))
    parser.add_argument("--seeds", nargs="+", type=int, default=exp030.SEEDS, help="of the trainings")
    parser.add_argument("--settings", nargs="+", choices=list(by_folder), default=list(by_folder), help="of the trainings")
    parser.add_argument("--processes", type=int, default=4, help="for the replayed searches")
    parser.add_argument("--quick-check", action="store_true", help="very little of everything, to test the script")
    arguments = parser.parse_args()
    output = OUTPUT.with_name(OUTPUT.name + "_quick_check") if arguments.quick_check else OUTPUT
    exp030.exp024.write_code_version(output)
    if arguments.part == "choices":
        sizes = SizesOfTheChoices(networks=1, scores=5, replays=20) if arguments.quick_check else SizesOfTheChoices()
        run_choices(output / "choices", sizes, arguments.processes)
        return
    seeds, settings = arguments.seeds, [by_folder[folder] for folder in arguments.settings]
    if arguments.quick_check:
        seeds = seeds[:1]
        regression.GENERATIONS, regression.EPOCHS, regression.SCORING_EPOCHS = 2, 1, 1
    run_trainings(output / "trainings", settings, seeds)


if __name__ == "__main__":
    main()
