# Core changes without an experiment that shows they are better

Changes to what the growing algorithm does by default, whose evidence is still too weak. An entry is closed only with a link to the report of the experiment that settles it.

## 1. The Boltzmann search is the default search of `gnn.train_generations` (open)

- **What changed:** `gnn.train_generations` used Monte Carlo 2 unless the user chose another search. Now it uses `gnn.BoltzmannSearch` (`growingnn/simulation/simulation_algorithms/boltzmann_search_alg.py`): it measures every possible action, measures the good ones again with new training seeds, and chooses by the mean score, without a time budget. Its defaults (`BS_*` in `growingnn/core/config.py`): 7 rollouts per action, temperature 0.0025, 10 scoring epochs. Every user who does not name a search gets it, on every task.
- **Brought by:** report 025 (Boltzmann search), from Experiments 029 to 033 on the branch `work/filtering-prescore`.
- **Evidence so far:** replayed searches on six real CIFAR-10 networks: 1.75 points over a random action against 0.58 to 0.90 for the tree search at one training per action, 1.86 at 7 rollouts per action and temperature 0.0025. Whole trainings of the CIFAR-10 regression (validation accuracy as the mean of the last 10 epochs): with the default settings seed 1 ended at 85.2%, Monte Carlo 2 at 80.5%; the other settings ended between 69.5% and 82.3%, on one to three seeds each. Those runs had the other changes of `work/filtering-prescore` too; this branch has none of them.
- **Missing:** Experiment 035 (`experiments/exp035_boltzmann_search_regression.py`): the defaults on seeds 1, 2 and 3 of the regression, next to Monte Carlo 2 on seeds 1 and 2. Also a second task: the default temperature fits accuracies; on TinyStories the scores of candidates differ by about 0.0004, and there it is far too high.
