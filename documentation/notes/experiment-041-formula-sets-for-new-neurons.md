# Experiment 041: which formula set finds the best difference for new neurons

Started on 23 December 2026, branch `work/action-analysis`. It is report 045: planned as 027, but main got another report 027 on 28 December 2026, so it took the number after the last report. This note says what is built, how to run it and what is still open.

## What it tests

The file `experiments/neuron_learning_forgetting_100_formula_sets_exp026.csv` has 100 formula sets: 10 formulas for the strength of learning L times 10 for the strength of forgetting F. Every set gives two curves and a best difference, calculated only from the weights and the last recorded loss:

- learning(d) = L · ln(d / d0)
- forgetting(d) = F · d⁴
- d_best = (L / (4 · F))^(1/4)

Neurons are always added. The experiment measures, for every set, how good its learning curve, its forgetting curve and its best difference are. The first set (C001) is the formula of report 026 (forgetting from the weights).

## Files

| File | What it does |
| --- | --- |
| `experiments/exp041_formula_sets_for_new_neurons.py` | The experiment: trains, grows, measures and saves |
| `experiments/exp041_formulas_from_the_weights.py` | Reads the formulas of the file and calculates their letters from the weights |
| `experiments/exp041_grades_of_the_formula_sets.py` | The grades of every set, from the saved cases |
| `tests/unit/experiments/test_exp041_formula_sets_for_new_neurons.py` | Tests of the three files |

The definitions of the letters that the file leaves open (r_in, r_out, v_row, a_f, D_corr, D_spec) are at the top of `exp041_formulas_from_the_weights.py`. The D of the first set gives the same numbers as report 026 for its saved networks (checked on 16 of them, to six digits).

## What is measured

| What | How many | Which |
| --- | --- | --- |
| Datasets | 5 | made-up numbers, MNIST, Fashion-MNIST, CIFAR-10, TinyStories text |
| Structures | 3 for each dataset | dense networks with 1, 2 and 4 hidden layers |
| Widths | 2 for each structure | 8 and 32 neurons in every hidden layer |
| Seeds | 5 | |
| Layer that grows | every hidden layer, one at a time | |
| New neurons n | 3 | N/2, N and 2N |
| Moment of adding | 2 | after 30% of the training and at its end |

This gives 150 networks and 2,100 cases. In every case the layer grows in separate copies of the network: exact copies, 20 fixed differences from 0.001 to 2, and the best difference of every set (at most 1, as in growingnn). All copies and the network without new neurons train on with the same batches.

Two things make a case about 4 times cheaper than in the first trial (23 December 2026):

- **Sets with close differences share one training.** The difference of a set is moved to the nearest step of 3% before the training (`d_trained` next to `d_raw` and `d_used`). About 35 trainings are left for the 100 sets of a case, and no set is trained with a difference that is more than 1.5% away from its own.
- **The training is in 32 bits.** What a network forgets right after adding is still measured in 64 bits.

Time of one case on this PC (i7-14700K, 6 workers of 2 threads, seed 0 of the run of 23 December 2026): 7 s for pictures at width 8, 22 s at width 32, and 105 to 135 s for text at width 8. Text is about 85% of the whole run, because every copy of the network has 1,024 outputs.

On pictures the loss after the training is noisy against the difference: two differences a few percent apart end 0.0005 to 0.0008 apart in loss, while all the sets of a case lie within about 0.003. This was the same in 64 bits with every difference trained. So in a single picture case the order of the sets is mostly chance, and only the means over many cases and seeds can tell them apart.

Saved for every copy: the Change of the answers right after adding, and the validation loss and accuracy before adding, right after it and at 5 moments of the training after it.

## Results

All in `experiments/output/exp041_formula_sets_for_new_neurons/`:

- `runs/<dataset>/<depth>x<width>/seed<seed>/moment<30|100>_layer<l>_n<n>.json`: one case.
- `summary.json`: the grades of every set, rewritten while the experiment runs.
- `rows_in_every_case.csv`: one line for every set in every case, with loss and accuracy before and after, next to the network without new neurons, exact copies and the best fixed difference.
- `progress.json`, `code_version.txt`.

## How to run it

From the repository root. A finished case is not trained again, so a stopped run can be started again with the same command.

```powershell
$env:PYTHONPATH = "."; python experiments\exp041_formula_sets_for_new_neurons.py --datasets made_up mnist fashion_mnist text
```

CIFAR-10 runs on Eden (user, 23 December 2026), from the repository root there:

```bash
PYTHONPATH=. python experiments/exp041_formula_sets_for_new_neurons.py --datasets cifar10
```

It trains 30 networks with 6 at a time; `--workers` sets another number. Its cases land in `experiments/output/exp041_formula_sets_for_new_neurons/runs/cifar10`. Copy that folder into the same place here, then rewrite the summary:

```powershell
$env:PYTHONPATH = "."; python experiments\exp041_formula_sets_for_new_neurons.py --only-summary
```

## Decided with the user (23 December 2026)

- The sets are close relatives of each other. This is fine.
- Neurons are always added. No set has to say "do not add neurons".
- d0 is fitted from the measurements after the run. No formula gets it.
- Every grade is given as written in the file, and with one fitted factor for each set. The factor for a dataset is the best one for the other datasets.
- A difference above 1 is cut to 1. Both values are saved.
- No series data: the user decided against the download of the UCR dataset Crop. So no dataset has one output, and nothing tests the sets there. (The code keeps the rule for one output: nothing is taken away from the change of the outputs, and the sets with F01 divide by ln 1 = 0 and have no value.)
- The run must be fast. It stays on the CPU while another training holds the graphics card.

## Open

- **229 cases are missing** (state of 28 December 2026: 1,871 of 2,100). CIFAR-10 ran on Eden on 28 December and is complete, and so are made-up numbers. The run on this PC stopped unfinished on 23 December: MNIST has 396 of 420 cases, Fashion-MNIST 336 and text 299 (the last seeds). The command of "How to run it" trains only what is missing.
- **Report 045 (best formula that needs no data) is partial.** It is written (`documentation/website/scripts/generate_experiment_045_report.py` with the text in `experiment_045_report.md`) and says how many cases it uses. It counts learning minus forgetting, as the skill `formulas-for-learning-and-forgetting-need-no-data` says. Its formula is L02 with F10 and a D that is followed through all layers (`experiments/exp041_change_through_all_layers.py`): d = (n loss |W_last|^2/K / (150 (N + n) D r_out))^(1/4). L02 with F10 was chosen by the user on 28 December 2026 because it has the highest net gain in Figure 3 (old D, 0.80%). With the new D, L01 with F08 gains more (0.86% against 0.79%, not chance), and the report says so. After the missing cases: rewrite the summary with `--only-summary`, then run the generator with `--collect`. It also reads the part of Experiment 042 in `experiments/output/exp041_exp042_1228` and the older networks in the worktree of `work/forgetting-at-the-layer`, checks every claim of the text, and stops when one no longer holds.
- **Cases from Eden and from this PC have different `formula_file` hashes** in their settings. The formulas are the same: the file has LF line endings there and CRLF here. It matters only when cases of Eden are continued on Windows, where the run would take them as made with other formulas.
- **Second round.** The formula of report 045 was never trained: its learning and forgetting are read between the fixed differences. It needs a run on fresh networks (new seeds) next to L01 with F08, C001 and the fixed difference 0.2. This part is not written.
