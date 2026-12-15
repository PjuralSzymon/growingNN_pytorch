"""Experiment 024: which settings should the Boltzmann tree search (BTS) use on CIFAR-10?

The plan is in documentation/notes/Designs/BTS/BTS_Analysis.md, "The First exp run should be". The settings
are checked one after another (``CHECKED_VALUES``, in this order), starting from ``START_SETTINGS``:

1. Every value of the setting is run on seeds 1 and 2; the other settings keep their current values.
2. A value's result is the mean over the seeds of the run's validation accuracy, and that is the mean of
   the last 3 epochs of the run.
3. The value with the highest mean is kept, and the next setting is checked with it. On a tie the current
   value stays.

The current value was already run for the setting before, so it is not run again: 17 combinations on 2
seeds, 34 runs. These rules were fixed before any run. Test accuracy is written down and decides nothing.

Every run is the CIFAR-10 growth regression (tests/regression/training/cifar10_growth_regression.py) with
another search, through the regression's own ``train_seed``. So the data, the starting network, the
training, the simulation set and the scoring of a candidate are the same, and the results can be put next
to the regression's older ones (``reference_validation_accuracy`` in summary.json, compared with
``final_validation_accuracy``, the last epoch, as there). Those were measured with older code.

Not checked: ``visit_patience`` and ``visit_decay`` (library defaults 3 and 0.5), and the prescore's
parameter weight, which does nothing here because the score has no parameter weight.

Two seeds are few: the regression's three reference seeds end between 0.62 and 0.82 with the same settings.
So the summary says for every choice whether the kept value was the best one on each seed
(``best_on_every_seed``). The flag changes no decision; a choice without it is weak evidence.

Results, written as each run ends: <output>/<combination>/seed_<n>/run.json and history.pt, the board in
seed_<n>/board, and progress.json and summary.json for the whole experiment. code_version_<time>.txt holds
the commit and the uncommitted changes of each start. A rerun skips the finished runs.

Run from the repository root (nothing else on the GPU):

    python experiments/exp024_boltzmann_tree_search_settings.py

``--probe`` runs the whole procedure on one seed with very short training, into its own folder. It shows
that everything works; its accuracies say nothing about the settings.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
import growingnn.core.config as growingnn_config  # noqa: E402

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`


def load_regression_script():
    """The regression script loaded from its file: tests/ is no package, and an installed package named
    ``tests`` (as on Kaggle) would win over it in a plain import."""
    path = ROOT / "tests/regression/training/cifar10_growth_regression.py"
    spec = importlib.util.spec_from_file_location("cifar10_growth_regression", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


regression = load_regression_script()

OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp024_boltzmann_tree_search_settings"
SEEDS = [1, 2]
MAX_ROLLOUTS = 30
LAST_EPOCHS = 3  # a run's validation accuracy is the mean of this many last epochs

# The probe: three generations, so there are two searches and the second one has a memory.
PROBE_SEEDS = [1]
PROBE_TRAINING = {"GENERATIONS": 3, "EPOCHS": 1, "SCHEDULE_EPOCHS": 5, "SCORING_EPOCHS": 1}


# Settings ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SearchSettings:
    """One combination of the checked settings."""

    temperature: float
    child_score_weight: float
    explore_weight: float
    level_influence: float
    rollouts_per_action: float
    prescore_action_type: float
    prescore_layer: float
    prescore_random: float

    @property
    def folder_name(self) -> str:
        """Short, because the board writes deep folders and Windows limits the length of a path."""
        return (f"t{self.temperature:g}_c{self.child_score_weight:g}_e{self.explore_weight:g}"
                f"_l{self.level_influence:g}_r{self.rollouts_per_action:g}_pt{self.prescore_action_type:g}"
                f"_pl{self.prescore_layer:g}_pr{self.prescore_random:g}")

    def search(self) -> gnn.BoltzmannTreeSearch:
        return gnn.BoltzmannTreeSearch(
            max_rollouts=MAX_ROLLOUTS,
            rollouts_per_action=self.rollouts_per_action,
            scoring_epochs=regression.SCORING_EPOCHS,
            score=regression.candidate_score(),
            temperature=self.temperature,
            prescore=gnn.Prescore(action_type=self.prescore_action_type, layer=self.prescore_layer,
                                  random=self.prescore_random, parameters=0.0),
            explore_weight=self.explore_weight,
            visit_patience=3,
            visit_decay=0.5,
            level_influence=self.level_influence,
            child_score_weight=self.child_score_weight,
        )


START_SETTINGS = SearchSettings(temperature=0.035, child_score_weight=0.5, explore_weight=3.0, level_influence=2.0,
                                rollouts_per_action=1.0, prescore_action_type=0.1, prescore_layer=0.1,
                                prescore_random=0.0)

CHECKED_VALUES: dict[str, tuple[float, ...]] = {
    "temperature": (0.015, 0.035, 0.08, 0.2),
    "child_score_weight": (0.0, 0.25, 0.5),
    "explore_weight": (1.0, 3.0, 10.0),
    "level_influence": (0.0, 2.0),
    "rollouts_per_action": (1.0, 1.5, 2.0),
    "prescore_action_type": (0.0, 0.1, 0.2),
    "prescore_layer": (0.0, 0.1, 0.2),
    "prescore_random": (0.0, 0.1, 0.2),
}


def number_of_runs(seeds: list[int]) -> int:
    """The start settings, and for every setting its values other than the current one, on each seed."""
    return (1 + sum(len(values) - 1 for values in CHECKED_VALUES.values())) * len(seeds)


# One run ----------------------------------------------------------------------------------------

def training_recipe() -> dict:
    """The training settings a run was made with; runs of different recipes must not be mixed."""
    names = ("GENERATIONS", "EPOCHS", "SCHEDULE_EPOCHS", "SCORING_EPOCHS", "BATCH_SIZE", "SIMULATION_SET_FRACTION")
    return {**{name.lower(): getattr(regression, name) for name in names}, "max_rollouts": MAX_ROLLOUTS}


def _scored_candidates_below(node: dict) -> list[dict]:
    return [below for child in node["children"] for below in (child, *_scored_candidates_below(child))]


def describe_search(simulation: dict) -> dict:
    """What one search did, read from the board: how wide and how deep it looked, and whether the scores
    below the root actions changed which of them was chosen."""
    root_actions = simulation["searchTree"]["children"]
    depths = Counter(candidate["depth"] for candidate in _scored_candidates_below(simulation["searchTree"]))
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
        "best_own_score": max((candidate["ownScore"] for candidate in root_actions), default=None),
    }


def searches_of_run(folder: Path) -> list[dict]:
    simulations = [json.loads(path.read_text(encoding="utf-8"))
                   for path in (folder / "board/simulations").glob("simulation_gen_*.json")]
    return [describe_search(simulation) for simulation in sorted(simulations, key=lambda s: s["generation"])]


def train_run(settings: SearchSettings, seed: int, folder: Path) -> dict:
    """The regression's training of *seed* with the Boltzmann tree search of *settings*."""
    started = time.time()
    shutil.rmtree(folder / "board", ignore_errors=True)  # what an interrupted run left
    result = regression.train_seed(seed, folder, search=settings.search(), name="Experiment 024 BTS settings",
                                   experiment_id=f"exp024_{settings.folder_name}")
    history = torch.load(folder / "history.pt")
    return {
        **result,
        "settings": asdict(settings),
        "training": training_recipe(),
        "validation_accuracy": statistics.fmean(history["val_acc"][-LAST_EPOCHS:]),
        "seconds": round(time.time() - started),
        "searches": searches_of_run(folder),
    }


# The experiment ---------------------------------------------------------------------------------

class Experiment:
    """Runs the combinations, skips the finished ones, and publishes the results after every run."""

    def __init__(self, output: Path, seeds: list[int]) -> None:
        self.output = output
        self.seeds = seeds
        self.started = time.time()
        self.checks: list[dict] = []  # one per setting reached so far
        self.final_settings: SearchSettings | None = None

    def folder(self, settings: SearchSettings, seed: int) -> Path:
        return self.output / settings.folder_name / f"seed_{seed}"

    def finished_run(self, settings: SearchSettings, seed: int) -> dict | None:
        path = self.folder(settings, seed) / "run.json"
        if not path.is_file():
            return None
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["training"] != training_recipe():
            raise ValueError(f"{path} was made with another training recipe ({run['training']}, now "
                             f"{training_recipe()}). Use another --output folder.")
        return run

    def run(self, settings: SearchSettings, seed: int) -> None:
        name = f"{settings.folder_name} seed {seed}"
        if self.finished_run(settings, seed) is not None:
            regression.log(f"SKIP {name}: already finished")
            return
        self.publish("running", running=name)
        regression.log(f"START {name}")
        folder = self.folder(settings, seed)
        folder.mkdir(parents=True, exist_ok=True)
        result = train_run(settings, seed, folder)
        regression.write_json(folder / "run.json", result)
        self.publish("running")
        regression.log(f"DONE {name}: validation {result['validation_accuracy']:.4f}, "
                       f"test {result['final_test_accuracy']:.4f}, {result['parameters']} parameters, "
                       f"{result['seconds']} s")

    def rows_of_check(self, check: dict) -> list[dict]:
        """One row per value of a setting, from the runs finished so far."""
        rows = []
        for value in CHECKED_VALUES[check["setting"]]:
            settings = replace(SearchSettings(**check["other_settings"]), **{check["setting"]: value})
            runs = {seed: self.finished_run(settings, seed) for seed in self.seeds}
            accuracy_of_seed = {str(seed): run["validation_accuracy"] for seed, run in runs.items() if run}
            rows.append({
                "value": value,
                "folder": settings.folder_name,
                "validation_accuracy_of_seed": accuracy_of_seed,
                "mean_validation_accuracy": (statistics.fmean(accuracy_of_seed.values())
                                             if accuracy_of_seed else None),
                "seeds_finished": len(accuracy_of_seed),
            })
        return rows

    def check_setting(self, name: str, current: SearchSettings) -> SearchSettings:
        """Run every value of one setting on every seed and return the settings with the best value."""
        check = {"setting": name, "other_settings": asdict(current), "value_before": getattr(current, name),
                 "kept_value": None, "best_on_every_seed": None}
        self.checks.append(check)
        for value in CHECKED_VALUES[name]:
            for seed in self.seeds:
                self.run(replace(current, **{name: value}), seed)
        rows = self.rows_of_check(check)
        best = max(rows, key=lambda row: (row["mean_validation_accuracy"], row["value"] == check["value_before"]))
        check["kept_value"] = best["value"]
        check["best_on_every_seed"] = all(
            best["validation_accuracy_of_seed"][str(seed)] > row["validation_accuracy_of_seed"][str(seed)]
            for seed in self.seeds for row in rows if row is not best)
        self.publish("running")
        regression.log(f"KEEP {name} = {best['value']:g} (mean validation {best['mean_validation_accuracy']:.4f}, "
                       f"best on every seed: {check['best_on_every_seed']})")
        return replace(current, **{name: best["value"]})

    def check_all_settings(self) -> SearchSettings:
        current = START_SETTINGS
        for name in CHECKED_VALUES:
            current = self.check_setting(name, current)
        self.final_settings = current
        return current

    def publish(self, status: str, running: str | None = None) -> None:
        """Write progress.json and summary.json from the runs finished so far."""
        checks = [{**check, "values": self.rows_of_check(check)} for check in self.checks]
        folders = {row["folder"] for check in checks for row in check["values"]}
        finished = {(folder, seed) for folder in folders for seed in self.seeds
                    if (self.output / folder / f"seed_{seed}" / "run.json").is_file()}
        progress = {"status": status, "done": len(finished), "total": number_of_runs(self.seeds), "running": running,
                    "started_at": datetime.fromtimestamp(self.started).isoformat(timespec="seconds"),
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                    "elapsed_seconds": round(time.time() - self.started)}
        regression.write_json(self.output / "progress.json", progress)
        regression.write_json(self.output / "summary.json", {
            **progress,
            "seeds": self.seeds,
            "training": training_recipe(),
            "start_settings": asdict(START_SETTINGS),
            "checks": checks,
            "final_settings": asdict(self.final_settings) if self.final_settings else None,
            "runs": {f"{folder} seed {seed}": json.loads(
                (self.output / folder / f"seed_{seed}" / "run.json").read_text(encoding="utf-8"))
                for folder, seed in sorted(finished)},
            "reference_validation_accuracy": regression.REFERENCE_VALIDATION_ACCURACY,
        })


def write_code_version(output: Path) -> None:
    """The commit and the uncommitted changes of this start; one file per start, as a rerun may have other code."""
    def git(*arguments: str) -> str:
        return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                              errors="replace").stdout

    output.mkdir(parents=True, exist_ok=True)
    (output / f"code_version_{datetime.now():%Y%m%d_%H%M%S}.txt").write_text(
        f"commit {git('rev-parse', 'HEAD')}\n{git('status', '--short')}\n{git('diff', 'HEAD')}", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--probe", action="store_true", help="one seed and very short training, to test the script")
    args = parser.parse_args()
    if args.probe:
        for name, value in PROBE_TRAINING.items():
            setattr(regression, name, value)
    output = args.output or (OUTPUT.with_name(OUTPUT.name + "_probe") if args.probe else OUTPUT)
    experiment = Experiment(output, args.seeds or (PROBE_SEEDS if args.probe else SEEDS))
    write_code_version(output)
    status = "failed"
    try:
        final = experiment.check_all_settings()
        status = "complete"
        regression.log(f"FINAL {final}")
    finally:
        experiment.publish(status)


if __name__ == "__main__":
    main()
