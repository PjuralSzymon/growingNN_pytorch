"""Experiment 019 (rerun of Experiment 013 Phase 18): Monte Carlo 2 growth on CIFAR-10 with the current code.

Question: does the current code (``torch.export`` capture, width groups, ``main``'s resize rules) grow CIFAR-10
networks as well as the code that produced Experiment 013 Phase 18?

Reference: Phase 18, Monte Carlo 2, seed 1 (the orange line of the Phase 18 chart): 80.0% test accuracy after
300 epochs. Its run files are in ``growingNN_pytorch-2/experiments/output/train_cifar10/runs/exp013_action_replay/
v1/mc_comparison_mc2``. The old code is not run again.

Settings, exactly Phase 18's (``exp013.comparison_spec(montecarlo_alg_2)``):

* CIFAR-10, the residual-block starter (904 parameters), seeds 1, 2, 3 and 4.
* Generations of 30 epochs, a Monte Carlo 2 search after each, growth actions only (no dropout, deleting or
  shrinking).
* 10 scoring epochs on the CCS 10% simulation set; 60 s of search per candidate, 5-25 minutes per search.
* The learning rate follows Phase 18's cosine decay over 15 generations (450 epochs).
* Training stops after 10 generations (300 epochs), where the Phase 18 chart ends.
* The four seeds run at the same time on the GPU, as Phase 18's seeds did, so the wall-clock search budget sees a
  similar load.

Run: ``python experiments/train_cifar10_exp019_phase18_rerun.py``. Finished seeds are skipped on a rerun.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import train_cifar10_exp010_mcts_meta as exp010  # noqa: E402
from experiments import train_cifar10_exp013_action_replay as exp013  # noqa: E402
from experiments.train_cifar10_exp008_generation_only import CosineDecayScheduler  # noqa: E402
from growingnn.simulation.simulation_algorithms import montecarlo_alg_2  # noqa: E402

OUTPUT = ROOT / 'experiments/output/train_cifar10/runs/exp019_export_regression/phase18_rerun'
SEEDS = (1, 2, 3, 4)
GENERATIONS = 10  # 300 epochs, the length of the Phase 18 chart
SCHEDULE_GENERATIONS = 15  # Phase 18's learning-rate schedule spans 450 epochs


def spec() -> dict:
    """Phase 18's Monte Carlo 2 spec, trained for the first 10 of its 15 generations."""
    base = exp013.comparison_spec(montecarlo_alg_2)
    note = ('Experiment 019: Experiment 013 Phase 18 (Monte Carlo 2) rerun with the current code, seeds 1-4 in '
            'parallel; the first 10 of its 15 generations (300 epochs), learning rate on the 450-epoch schedule.')
    return {**base, 'folder': 'mc2', 'phase_name': 'exp019_phase18_rerun', 'label': '019_phase18_rerun',
            'name': 'Experiment 019 (Phase 18 rerun, current code)', 'id_prefix': 'exp019_phase18',
            'note': note, 'generations': GENERATIONS}


def run_seed(seed: int) -> None:
    """Train one seed; the learning rate decays over Phase 18's 450 epochs although training stops at 300."""
    total = SCHEDULE_GENERATIONS * exp013.COMPARISON_EPOCHS
    exp010.CosineDecayScheduler = lambda total_epochs: CosineDecayScheduler(total_epochs=total)
    exp013.run_full_growth(OUTPUT, [seed], spec=spec())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int, help='train only this seed (used for the parallel workers)')
    args = parser.parse_args()
    if args.seed is not None:
        run_seed(args.seed)
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    workers = []
    for seed in SEEDS:
        log = open(OUTPUT / f'seed_{seed}.log', 'a', encoding='utf-8')
        workers.append(subprocess.Popen([sys.executable, '-u', __file__, '--seed', str(seed)], cwd=ROOT,
                                        stdout=log, stderr=subprocess.STDOUT))
        time.sleep(20)  # the first worker writes the shared manifest and source snapshot
    failed = [seed for seed, worker in zip(SEEDS, workers) if worker.wait() != 0]
    print(f'finished; failed seeds: {failed or "none"}', flush=True)


if __name__ == '__main__':
    main()
