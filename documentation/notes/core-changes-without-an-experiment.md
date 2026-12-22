# Core changes without an experiment that shows they are better

Changes to what the growing algorithm does by default, whose evidence is still too weak. An entry is closed only with a link to the report of the experiment that settles it.

## 1. `AddNeurons` ratio 2.0 makes the two copies of a neuron differ (risk accepted)

- **What changed:** doubling a layer made two equal copies of every neuron, which stayed equal in training. `tell_copies_apart` (`growingnn/actions/utils/layer_output_resize.py`) now adds a small part of the next neuron to one copy and takes it from the other. Ratios 1.1 and 1.5 and all shrinking are unchanged.
- **Commit:** `4fec4f4` (16 December 2026).
- **Brought by:** Experiment 024 (report 021), whose doubling lists did not learn.
- **Evidence so far:** all seven lists of Experiment 024 at full length (10 generations of 10 epochs, TinyStories, no search), with and without the change, seeds 1 and 2 (report 021, Table 2). The six lists that double ended 0.97 to 1.50 lower in validation loss with it (Doubling: 2.771 against 4.184); the list that never doubles did not move (2.959 against 2.962). The actions were written by hand and there is only one task.
- **Missing:** runs where the search chooses the actions, with and without the change, on several seeds, and a second task. The CIFAR-10 regression cannot show it, because it offers no `AddNeurons` candidate.
- **Decision:** on 16 December 2026 the user accepted the risk of keeping the change without the missing runs, so the warning is no longer repeated. Name the change once in the commit message and in the pull request.

## 2. The Boltzmann search is the default search of `gnn.train_generations` (open)

- **What changed:** `gnn.train_generations` used Monte Carlo 2 unless the user chose another search. Now it uses `gnn.BoltzmannSearch` (`growingnn/simulation/simulation_algorithms/boltzmann_search_alg.py`): it measures every possible action, measures the good ones again with new training seeds, and chooses by the mean score, without a time budget. Its defaults (`BS_*` in `growingnn/core/config.py`): 7 rollouts per action, temperature 0.0025, 10 scoring epochs. Every user who does not name a search gets it, on every task.
- **Brought by:** report 022 (Boltzmann search), from Experiments 029 to 033 on the branch `work/filtering-prescore`.
- **Evidence so far:** replayed searches on six real CIFAR-10 networks: 1.75 points over a random action against 0.58 to 0.90 for the tree search at one training per action, 1.86 at 7 rollouts per action and temperature 0.0025. Whole trainings of the CIFAR-10 regression (validation accuracy as the mean of the last 10 epochs): with the default settings seed 1 ended at 85.2%, Monte Carlo 2 at 80.5%; the other settings ended between 69.5% and 82.3%, on one to three seeds each. Those runs were on the branch `work/filtering-prescore`; since main was merged into `work/boltzmann-search` on 22 December 2026, it has the same growth actions, and the runs did not use what it leaves out (the tree search and the action filters).
- **Missing:** Experiment 035 (`experiments/exp035_boltzmann_search_regression.py`): the defaults on seeds 1, 2 and 3 of the regression, next to Monte Carlo 2 on seeds 1 and 2. Also a second task: the default temperature fits accuracies; on TinyStories the scores of candidates differ by about 0.0004, and there it is far too high.
