# Core changes without an experiment that shows they are better

Changes to what the growing algorithm does by default, whose evidence is still too weak. An entry is closed only with a link to the report of the experiment that settles it.

## 1. `AddNeurons` ratio 2.0 makes the two copies of a neuron differ (open)

- **What changed:** doubling a layer made two equal copies of every neuron, which stayed equal in training. `tell_copies_apart` (`growingnn/actions/utils/layer_output_resize.py`) now adds a small part of the next neuron to one copy and takes it from the other. Ratios 1.1 and 1.5 and all shrinking are unchanged.
- **Commit:** `4fec4f4` (16 December 2026).
- **Brought by:** Experiment 024 (report 020), whose doubling lists did not learn.
- **Evidence so far:** a short version of Experiment 024's Doubling list (10 generations of 1 epoch instead of 10, TinyStories, no search), the same runs with and without the change. Validation loss at the end, seeds 1 / 2: 2.837 / 2.838 with it, 4.192 / 4.208 without it.
- **Report 022 (small networks, not growingnn itself):** one fixed size of this difference does not suit every layer. A copy gap of 0.1 gave a layer of 4 neurons 78 to 91% of its best learning on images and text, but a layer of 64 neurons only 20 to 28%.
- **Missing:** runs where the search chooses the actions, with and without the change, on several seeds, and a second task. The CIFAR-10 regression cannot show it, because it offers no `AddNeurons` candidate.
