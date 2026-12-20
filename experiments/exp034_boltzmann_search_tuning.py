"""Experiment 034: tune the Boltzmann search on CIFAR-10, one setting after another, in two passes.

Each run is the CIFAR-10 growth regression (tests/regression/training/cifar10_growth_regression.py) with the Boltzmann
search, as in Experiments 030 and 031: 10 generations of 30 epochs from a network with 904 parameters. Three settings
of the search are checked one after another (``CHECKED_VALUES``, in this order), starting from ``START``:

1. temperature: 0.00125, 0.0025 or 0.005;
2. rollouts per action: 4, 7 or 10;
3. scoring epochs: 5, 10 or 20.

Every value of a setting is trained on seeds 1 and 2, the other settings keep their current values. The value with
the highest mean is kept, and the next setting is checked with it. After the third setting a second pass checks all
three again with the values kept so far. A combination that was already trained is not trained again, so a second
pass in which nothing changes costs nothing.

``START`` is the best setting of the replays of Experiment 032: temperature 0.0025, 7 rollouts of 10 epochs per action.

Rules, fixed before the first run: a run's result is the mean validation accuracy of its last 10 epochs, because a single
epoch jumps by several points. A value's result is the mean over the two seeds. On a tie the current value stays. The
summary says for every choice whether the kept value was the best on both seeds; that changes no decision, but a
choice without it is weak evidence. At the end the final settings are printed next to Monte Carlo 2 and Experiment
031 on the same seeds.

The two seeds of a combination are trained at the same time on the GPU (``--at-the-same-time``). One run takes about
4 to 8 hours on an RTX 5050, the first pass has 7 combinations.

Results: <output>/<combination>/seed_<n>/run.json, history.pt, board and training.log, written as each run ends, and
progress.json and summary.json for the whole experiment. A rerun skips the finished runs. Run from the repository root:

    python experiments/exp034_boltzmann_search_tuning.py

``--quick-check`` runs the whole procedure with tiny values and very short trainings into its own folder.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn.core.config as growingnn_config  # noqa: E402
from experiments import exp030_boltzmann_search as exp030  # noqa: E402

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

regression = exp030.regression

OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp034_boltzmann_search_tuning"
SEEDS = [1, 2]
PASSES = 2
NO_MAXIMUM = 1_000_000  # rollouts of one search: they follow from its number of actions
LAST_EPOCHS = 10
EPOCHS_OF_A_WHOLE_RUN = 300  # 10 generations of 30 epochs
# The older runs, with the curves of every epoch (written by generate_boltzmann_search_charts.py).
OLDER_RUNS = ROOT / "documentation/website/data/experiments/boltzmann-search-training.json"


@dataclass(frozen=True)
class Settings:
    """One combination of the checked settings; all other settings of the search are the library's."""

    temperature: float
    rollouts_per_action: float
    scoring_epochs: int

    @property
    def folder(self) -> str:
        return f"t{self.temperature:g}_r{self.rollouts_per_action:g}_e{self.scoring_epochs}"

    @classmethod
    def from_folder(cls, folder: str) -> Settings:
        temperature, rollouts, epochs = (part[1:] for part in folder.split("_"))
        return cls(float(temperature), float(rollouts), int(epochs))

    @property
    def search_settings(self) -> dict:
        """For ``gnn.BoltzmannSearch``."""
        return {**asdict(self), "max_rollouts": NO_MAXIMUM}


START = Settings(temperature=0.0025, rollouts_per_action=7.0, scoring_epochs=10)
CHECKED_VALUES: dict[str, tuple] = {
    "temperature": (0.00125, 0.0025, 0.005),
    "rollouts_per_action": (4.0, 7.0, 10.0),
    "scoring_epochs": (5, 10, 20),
}
QUICK_CHECK_START = Settings(temperature=0.0025, rollouts_per_action=1.0, scoring_epochs=1)
QUICK_CHECK_VALUES = {"temperature": (0.0025, 0.005), "rollouts_per_action": (1.0, 2.0), "scoring_epochs": (1, 2)}


def with_retries(work, *arguments):
    """Windows refuses a file for a moment while another process replaces or reads it; then try again shortly after."""
    for attempt in range(20):
        try:
            return work(*arguments)
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.25)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def last_epochs_accuracy(validation_accuracy: list[float]) -> float:
    return statistics.fmean(validation_accuracy[-LAST_EPOCHS:])


def older_results() -> dict[str, dict[int, float]]:
    """Monte Carlo 2 and Experiment 031: the accuracy of the last epochs of each seed that ran to the end."""
    runs = read_json(OLDER_RUNS)
    return {search: {int(seed): last_epochs_accuracy(run["val_acc"]) for seed, run in seeds.items()
                     if len(run["val_acc"]) == EPOCHS_OF_A_WHOLE_RUN}
            for search, seeds in runs.items()}


def use_the_short_training_of_the_quick_check() -> None:
    regression.GENERATIONS, regression.EPOCHS = 2, 1


def train_one_run(folder: str, seed: int, output: Path) -> None:
    """One run of the regression with the combination of *folder*; called in a process of its own."""
    settings = Settings.from_folder(folder)
    path = output / folder / f"seed_{seed}"
    run = exp030.train(seed, path, settings.search_settings, f"034_{folder}")
    epochs = with_retries(read_json, path / "board/metrics/training.json")["epochs"]
    accuracy = last_epochs_accuracy([epoch["valAcc"] for epoch in epochs])
    with_retries(regression.write_json, path / "run.json",
                 {**run, "settings": asdict(settings), "accuracy_of_the_last_epochs": accuracy})


def train_in_its_own_process(folder: str, seed: int, output: Path, quick_check: bool) -> None:
    """Call this script for one run and wait until it ends; what it prints goes to training.log next to the run."""
    path = output / folder / f"seed_{seed}"
    path.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(Path(__file__).resolve()), "--one-run", folder, str(seed), "--output", str(output)]
    if quick_check:
        command.append("--quick-check")
    with open(path / "training.log", "w", encoding="utf-8") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


class Experiment:
    """Checks the settings one after another, trains what is missing, and publishes the results after every run."""

    def __init__(self, output: Path, start: Settings, checked_values: dict[str, tuple], seeds: list[int],
                 passes: int, runs_at_the_same_time: int, quick_check: bool = False) -> None:
        self.output, self.start, self.checked_values = output, start, checked_values
        self.seeds, self.passes, self.quick_check = seeds, passes, quick_check
        self.runs_at_the_same_time = runs_at_the_same_time
        self.checks: list[dict] = []
        self.running: list[str] = []
        self.final: Settings | None = None
        self.started = time.time()
        self.publishing = threading.Lock()

    def check_all_settings(self) -> Settings:
        status = "failed"
        try:
            current = self.start
            for number in range(1, self.passes + 1):
                for name in self.checked_values:
                    current = self.check_setting(number, name, current)
            self.final, status = current, "complete"
            return current
        finally:
            self.publish(status)

    def check_setting(self, number: int, name: str, current: Settings) -> Settings:
        """Train every value of *name* on every seed, and return *current* with the best value."""
        combinations = [replace(current, **{name: value}) for value in self.checked_values[name]]
        check = {"pass": number, "setting": name, "value_before": getattr(current, name),
                 "combinations": [settings.folder for settings in combinations], "kept_value": None,
                 "best_on_every_seed": None}
        self.checks.append(check)
        self.train_missing_runs(combinations)
        rows = self.rows_of_check(check)
        best = max(rows, key=lambda row: (row["mean"], row["value"] == check["value_before"]))
        check["kept_value"] = best["value"]
        check["best_on_every_seed"] = all(best["of_seed"][str(seed)] > row["of_seed"][str(seed)]
                                          for row in rows if row is not best for seed in self.seeds)
        self.publish("running")
        regression.log(f"KEEP {name} = {best['value']:g} in pass {number}: mean {best['mean']:.4f}, best on every seed: "
                       f"{check['best_on_every_seed']}")
        return replace(current, **{name: best["value"]})

    def train_missing_runs(self, combinations: list[Settings]) -> None:
        missing = [(settings.folder, seed) for settings in combinations for seed in self.seeds
                   if self.finished_run(settings.folder, seed) is None]
        with ThreadPoolExecutor(self.runs_at_the_same_time) as threads:
            runs = [threads.submit(self.train, folder, seed) for folder, seed in missing]
        for run in runs:
            run.result()  # a run that failed raises its error here, after the others have finished

    def train(self, folder: str, seed: int) -> None:
        title = f"{folder}, seed {seed}"
        self.running.append(title)
        self.publish("running")
        regression.log(f"START {title}")
        try:
            train_in_its_own_process(folder, seed, self.output, self.quick_check)
        except subprocess.CalledProcessError:
            regression.log(f"FAILED {title}: see {self.output / folder / f'seed_{seed}' / 'training.log'}")
            raise
        finally:
            self.running.remove(title)
        run = self.finished_run(folder, seed)
        self.publish("running")
        regression.log(f"DONE {title}: validation {run['accuracy_of_the_last_epochs']:.4f} (last 10 epochs), "
                       f"{run['parameters']} parameters, {run['seconds']} s")

    def finished_run(self, folder: str, seed: int) -> dict | None:
        path = self.output / folder / f"seed_{seed}" / "run.json"
        return with_retries(read_json, path) if path.is_file() else None

    def rows_of_check(self, check: dict) -> list[dict]:
        """One row per value: its accuracy on every finished seed, and their mean."""
        rows = []
        for folder in check["combinations"]:
            of_seed = {str(seed): run["accuracy_of_the_last_epochs"] for seed in self.seeds
                       if (run := self.finished_run(folder, seed)) is not None}
            rows.append({"value": getattr(Settings.from_folder(folder), check["setting"]), "folder": folder,
                         "of_seed": of_seed, "mean": statistics.fmean(of_seed.values()) if of_seed else None})
        return rows

    def publish(self, status: str) -> None:
        with self.publishing:
            folders = [path.name for path in self.output.iterdir() if path.is_dir()] if self.output.is_dir() else []
            runs = {f"{folder} seed {seed}": run for folder in sorted(folders) for seed in self.seeds
                    if (run := self.finished_run(folder, seed)) is not None}
            progress = {"status": status, "runs_finished": len(runs), "running": list(self.running),
                        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "elapsed_seconds": round(time.time() - self.started)}
            with_retries(regression.write_json, self.output / "progress.json", progress)
            with_retries(regression.write_json, self.output / "summary.json", {
                **progress, "seeds": self.seeds, "start": asdict(self.start), "checked_values": self.checked_values,
                "checks": [{**check, "values": self.rows_of_check(check)} for check in self.checks],
                "final_settings": asdict(self.final) if self.final else None, "runs": runs})


def print_results(experiment: Experiment) -> None:
    for check in experiment.checks:
        print(f"\npass {check['pass']}, {check['setting']}:")
        for row in experiment.rows_of_check(check):
            seeds = ", ".join(f"{accuracy:.1%}" for accuracy in row["of_seed"].values())
            kept = "  <- kept" if row["value"] == check["kept_value"] else ""
            print(f"  {row['value']:>8g}: mean {row['mean']:.1%} ({seeds}){kept}")
    final = experiment.final
    if final is None:
        return
    print(f"\nFinal settings: temperature {final.temperature:g}, {final.rollouts_per_action:g} rollouts per action, "
          f"{final.scoring_epochs} scoring epochs")
    rows = {**older_results(), "Boltzmann search, final settings (this experiment)": {
        seed: run["accuracy_of_the_last_epochs"] for seed in experiment.seeds
        if (run := experiment.finished_run(final.folder, seed)) is not None}}
    print(f"{'Validation accuracy, mean of the last 10 epochs':<62}" + "".join(f"{f'seed {seed}':>10}" for seed in SEEDS))
    for name, accuracy_of_seed in rows.items():
        print(f"{name:<62}" + "".join(f"{accuracy_of_seed[seed]:>10.1%}" if seed in accuracy_of_seed else f"{'-':>10}"
                                      for seed in SEEDS))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--at-the-same-time", type=int, default=2, help="how many runs share the GPU")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quick-check", action="store_true", help="tiny values and very short trainings")
    parser.add_argument("--one-run", nargs=2, metavar=("COMBINATION", "SEED"), help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.quick_check:
        use_the_short_training_of_the_quick_check()
    usual_output = OUTPUT.with_name(OUTPUT.name + "_quick_check") if arguments.quick_check else OUTPUT
    output = (arguments.output or usual_output).resolve()
    if arguments.one_run:
        train_one_run(arguments.one_run[0], int(arguments.one_run[1]), output)
        return
    exp030.exp024.write_code_version(output)
    if arguments.quick_check:
        experiment = Experiment(output, QUICK_CHECK_START, QUICK_CHECK_VALUES, SEEDS[:1], 1, 1, quick_check=True)
    else:
        experiment = Experiment(output, START, CHECKED_VALUES, SEEDS, PASSES, arguments.at_the_same_time)
    experiment.check_all_settings()
    print_results(experiment)


if __name__ == "__main__":
    main()
