# Core changes without an experiment that shows they are better

Changes to what the growing algorithm does by default, whose evidence is still too weak. An entry is closed only with a link to the report of the experiment that settles it.

## 1. `AddNeurons` ratio 2.0 makes the two copies of a neuron differ (open)

- **What changed:** doubling a layer made two equal copies of every neuron, which stayed equal in training. `tell_copies_apart` (`growingnn/actions/utils/layer_output_resize.py`) now adds a small part of the next neuron to one copy and takes it from the other. Ratios 1.1 and 1.5 and all shrinking are unchanged.
- **Commit:** not committed yet (16 December 2026).
- **Brought by:** Experiment 024 (report 020), whose doubling lists did not learn.
- **Evidence so far:** a short version of Experiment 024's Doubling list (10 generations of 1 epoch instead of 10, TinyStories, no search), the same runs with and without the change. Validation loss at the end, seeds 1 / 2: 2.837 / 2.838 with it, 4.192 / 4.208 without it.
- **Missing:** runs where the search chooses the actions, with and without the change, on several seeds, and a second task. The CIFAR-10 regression cannot show it, because it offers no `AddNeurons` candidate.

## 2. Three new actions: activation, average over positions, attention weights (open)

- **What changed:** the search is offered three more kinds of actions, all on by default. `AddSeqActivationLayer` puts an activation (PReLU that starts as the identity) between two layers. `AddResPositionAverageLayer` adds a residual layer that reads the average over the positions. `AddAttentionWeights` turns that average into attention with one head. They change the pool of candidates of every run that can use them: text, images and, for the activation, vectors too.
- **Commit:** not committed yet (16 December 2026).
- **Brought by:** the [detailed design](../Designs/AttentionActions/detailed-design.md), not an experiment.
- **Evidence so far:** none about quality. Unit tests and random growth without training show that the actions keep the output, run with every other action and never let a language model read a later token. Experiment 018 (one seed, fixed networks, no growth) had a lower validation loss with attention blocks than with convolutions at about 380,000 parameters: 1.998 against 2.048.
- **Missing:** the same runs with and without each of the three actions, one at a time, on several seeds: first with fixed action lists as in Experiment 024, then with the search choosing, and on a second task (CIFAR-10). The comparison with the search needs a way to switch off a single action, which `gnn.Actions` does not have.
