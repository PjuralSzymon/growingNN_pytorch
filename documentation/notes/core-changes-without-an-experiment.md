# Core changes without an experiment that shows they are better

Changes to what the growing algorithm does by default, whose evidence is still too weak. An entry is closed only with a link to the report of the experiment that settles it.

## 1. `AddNeurons` ratio 2.0 makes the two copies of a neuron differ (replaced by 2)

- **What changed:** doubling a layer made two equal copies of every neuron, which stayed equal in training. `tell_copies_apart` (`growingnn/actions/utils/layer_output_resize.py`) now adds a small part of the next neuron to one copy and takes it from the other. Ratios 1.1 and 1.5 and all shrinking are unchanged.
- **Commit:** `4fec4f4` (16 December 2026).
- **Brought by:** Experiment 024 (report 020), whose doubling lists did not learn.
- **Evidence so far:** a short version of Experiment 024's Doubling list (10 generations of 1 epoch instead of 10, TinyStories, no search), the same runs with and without the change. Validation loss at the end, seeds 1 / 2: 2.837 / 2.838 with it, 4.192 / 4.208 without it.
- **Report 022 (small networks, not growingnn itself):** one fixed size of this difference does not suit every layer. A copy gap of 0.1 gave a layer of 4 neurons 78 to 91% of its best learning on images and text, but a layer of 64 neurons only 20 to 28%.
- **Missing:** runs where the search chooses the actions, with and without the change, on several seeds, and a second task. The CIFAR-10 regression cannot show it, because it offers no `AddNeurons` candidate.

## 2. `AddNeurons` makes exact copies and calculates how different they should be (open)

- **What changed:** adding neurons (ratios 1.1, 1.5 and 2.0) rescaled the layer with the quasi-identity, which changed the answers of a network by 8 to 49% even without any difference between the copies (measured on small networks, 18 December 2026). Now the new neurons are exact copies, read with an equal part of the old weight, so the answers stay the same. Then every copy gets a random change, as long as the formula of report 021 says for this layer (`growingnn/actions/utils/best_difference.py`). Since 19 December 2026 this is the short formula, `d = (n loss / (600 N Change^2))^(1/4)`. Before, ratio 2.0 took a fixed 0.1 of the next neuron, and the other ratios had no such change.
- **Since 21 December 2026 the loss comes from the training:** the formula takes the validation loss after the last epoch of the generation, measured with the user's loss function (on CIFAR-10 with label smoothing, which makes it higher), the same for every candidate of a search. Before, the loss was measured again on about 2,000 validation examples. The Change is measured as before. The CIFAR-10 results below were made before this; it has not been tested in a training yet.
- **Commit:** not committed yet.
- **Brought by:** report 021 (`experiment-021-learn-more-and-forget-less`; it was report 027 until 21 December 2026).
- **Evidence so far:** report 021 (small and deeper networks written for it, not growingnn itself). The library gives the same differences as the code of the report (0.97 to 1.02 times on average).
- **Quick check on text** (18 December 2026, scratch script, CPU, 3 seeds, with the longer formula that came before the short one): the small attention network of Experiment 024, width 8, trained for 1,200 steps, grown once and trained for 600 more. Validation loss at the end, old way / new way: token vector x1.5 3.582 / 3.588, token vector x2 3.479 / 3.472, feed-forward layer x1.5 3.765 / 3.766, x2 3.765 / 3.762 (without growing 3.769). Right after growing the loss jumps by +0.056 / +0.025, 0.000 / +0.003, +0.186 / +0.001 and +0.366 / +0.003.
- **Experiment 028** (CIFAR-10, the library at `1a045d4` against the change, runs of 18 and 20 December 2026). Its script, test and report were taken off the branch on 21 December 2026 (user: outdated); they and all results are in `experiments/output/exp028_calculated_difference_cifar10/` (not in git).
  - **With the search**, test accuracy, 5 seeds: 71.4% before, 74.7% with the longer formula, **76.7% with the short formula** (+5.2 +- 1.3 points against before, better with every seed). The networks are several times bigger, because the search chooses `AddNeurons` much more often.
  - **With the same list of actions, so at the same size, the new way is worse:** 74.5% before (5 seeds), 73.2% with the longer formula (3 seeds), **73.1% with the short formula (5 seeds, -1.4 +- 0.4 points)**, 73.1% with twice the calculated difference (5 seeds). So a bigger difference does not repair it.
  - **CIFAR-10 regression, seed 1, with the short formula:** 81.2% validation, 80.7% test, 277,888 parameters, 9 actions. The same as before the change (81.2%). It cannot show this change directly: its starting network has no hidden dense layer, so no `AddNeurons` was chosen.
- **Missing:** (1) why the new way is 1.4 points worse at the same size; (2) the same comparison on text, where the search chooses the actions; (3) a regression run on the code as it is merged.
