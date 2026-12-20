# Core changes without an experiment that shows they are better

Changes to what the growing algorithm does by default, whose evidence is still too weak. An entry is closed only with a link to the report of the experiment that settles it.

## 1. `AddNeurons` ratio 2.0 makes the two copies of a neuron differ (risk accepted)

- **What changed:** doubling a layer made two equal copies of every neuron, which stayed equal in training. `tell_copies_apart` (`growingnn/actions/utils/layer_output_resize.py`) now adds a small part of the next neuron to one copy and takes it from the other. Ratios 1.1 and 1.5 and all shrinking are unchanged.
- **Commit:** `4fec4f4` (16 December 2026).
- **Brought by:** Experiment 024 (report 020), whose doubling lists did not learn.
- **Evidence so far:** all seven lists of Experiment 024 at full length (10 generations of 10 epochs, TinyStories, no search), with and without the change, seeds 1 and 2 (report 020, Table 2). The six lists that double ended 0.97 to 1.50 lower in validation loss with it (Doubling: 2.771 against 4.184); the list that never doubles did not move (2.959 against 2.962). The actions were written by hand and there is only one task.
- **Missing:** runs where the search chooses the actions, with and without the change, on several seeds, and a second task. The CIFAR-10 regression hardly shows it: it offers `AddNeurons` only after a linear layer was added, and in the two runs of report 023 only 1 of 503 scored candidates doubled a layer.
- **Decision:** on 16 December 2026 the user accepted the risk of keeping the change without the missing runs, so the warning is no longer repeated. Name the change once in the commit message and in the pull request.
