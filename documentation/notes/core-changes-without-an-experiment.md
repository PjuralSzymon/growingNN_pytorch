# Core changes without an experiment that shows they are better

Changes to what the growing algorithm does by default, whose evidence is still too weak. An entry is closed only with a link to the report of the experiment that settles it.

## 1. `AddNeurons` ratio 2.0 makes the two copies of a neuron differ (risk accepted)

- **What changed:** doubling a layer made two equal copies of every neuron, which stayed equal in training. `tell_copies_apart` (`growingnn/actions/utils/layer_output_resize.py`) now adds a small part of the next neuron to one copy and takes it from the other. Ratios 1.1 and 1.5 and all shrinking are unchanged.
- **Commit:** `4fec4f4` (16 December 2026).
- **Brought by:** Experiment 024 (report 020), whose doubling lists did not learn.
- **Evidence so far:** all seven lists of Experiment 024 at full length (10 generations of 10 epochs, TinyStories, no search), with and without the change, seeds 1 and 2 (report 020, Table 2). The six lists that double ended 0.97 to 1.50 lower in validation loss with it (Doubling: 2.771 against 4.184); the list that never doubles did not move (2.959 against 2.962). The actions were written by hand and there is only one task.
- **Missing:** runs where the search chooses the actions, with and without the change, on several seeds, and a second task. The CIFAR-10 regression hardly shows it: it offers `AddNeurons` only after a linear layer was added, and in the two runs of report 023 only 1 of 503 scored candidates doubled a layer.
- **Decision:** on 16 December 2026 the user accepted the risk of keeping the change without the missing runs, so the warning is no longer repeated. Name the change once in the commit message and in the pull request.

## 2. Boltzmann tree search: children are compared with a normal child, and one bad child is limited (open)

- **What changed:** every new child used to pull the score of its action towards its own score. Now the action keeps its own score, and a child changes it by how much better or worse than a normal child it is. A good child counts fully, one bad child only up to `bad_child_limit` (new setting, 3). `child_score_weight` now says how much one child counts next to the own score, and its default went from 0.5 to 0.25 (`growingnn/simulation/simulation_algorithms/boltzmann_tree_search_alg.py`, `growingnn/core/config.py`). The old rule is gone. Only runs that use `gnn.BoltzmannTreeSearch` are affected.
- **Commit:** not committed yet (18 December 2026).
- **Brought by:** report 024 (script `exp026_tree_search_on_generated_trees`), after report 022 showed that the actions explored most lost the most score.
- **Evidence so far:** only generated trees, where the search finds the best action more often. No network was trained with it.
- **State on 19 December 2026:** on six real networks the children said nothing about an action that its own score did not, with this rule or the old one (Experiment 029). Seed 1 of Experiment 027 ended at 0.686 with children counted and at 0.812 with children ignored; one seed proves nothing. The default search is now the Boltzmann search, which has no children (entry 3), so this rule works only for users who choose `gnn.BoltzmannTreeSearch`.
- **Missing:** whole trainings of the tree search with and without children on several seeds (Experiment 027 stopped after seed 1 and was removed), or a decision to remove the tree search.

## 3. The Boltzmann search is the default search of `gnn.train_generations` (open)

- **What changed:** `gnn.train_generations` used Monte Carlo 2 unless the user chose another search. Now it uses the new `gnn.BoltzmannSearch` (`growingnn/simulation/simulation_algorithms/boltzmann_search_alg.py`): a fixed number of measurements, good actions measured again with new training seeds, the mean counts (until 19 December 2026 at most 4 times, since then without a limit: every measurement after the third halves the chance of an action, as in the tree search), no further actions after an action. Every user who does not name a search gets it, on every task.
- **Commit:** not committed yet (19 December 2026). The user asked for it to be the default.
- **Brought by:** Experiments 028 and 029 (no report yet).
- **Evidence so far:** single growth steps on six real CIFAR-10 networks whose actions were all trained for a full generation. With one measurement per action it wins 1.8 points over a random action, the tree search with the settings of report 024 0.9 and with those of report 022 0.6. The settings were chosen on four of the six networks. On one network no search chose well. It was not compared with Monte Carlo 2 there.
- **Whole trainings (CIFAR-10 regression, validation accuracy as the mean of the last 10 epochs):** with 1 rollout per action, the default, seed 1 ended at 70.7% (Experiment 030), Monte Carlo 2 at 80.5%. With 4 rollouts per action (Experiment 031) seeds 1, 2 and 3 ended at 82.1%, 71.1% and 82.3%; Monte Carlo 2 at 80.5% and 80.2% on seeds 1 and 2. Seed 2 stayed small because the search chose small layers in its first searches.
- **Missing:** `experiments/exp034_boltzmann_search_tuning.py`: temperature, rollouts per action and scoring epochs tuned one after another on seeds 1 and 2, then a choice of the default settings, and runs on more seeds. The default of 1 rollout per action did worse than 4 and should not stay. Also missing: a second task. The default temperature fits accuracies; on TinyStories the scores of candidates differ by about 0.0004, and there it is far too high.
