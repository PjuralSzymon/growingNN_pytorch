# Experiment 048: which layer gets new neurons, and how many, inside growingnn

Written on 29 December 2026 between 16:10 and 17:30, to be started on the cluster by the user. Not published.

## Goal

Two questions, with formulas where possible:

1. Which layer should get the new neurons?
2. How many neurons should it get?

Experiment 047 (where and how much to grow) answered them on small fully connected networks that are not growingnn models.
There the simple rules were already at the limit of what the data could show. This experiment asks the same with growingnn
itself, on networks with convolutions, normalization and dense layers, on four image datasets, against scores in the style of
well-known published methods.

## What is used of growingnn

Only the public API (`import growingnn as gnn`):

- `gnn.train_generations(..., generations=1)` trains every generation. A run of one generation ends without an action, so the
  script chooses what happens next.
- `gnn.capture_model` reads the network as growingnn does, `gnn.list_candidate_actions` gives growingnn's own width actions
  (`AddNeurons` for dense layers, `WidenConv` for convolutions), and `action.execute` applies one.
- A short trial of a candidate trains it with `gnn.train_generations` on a tenth of the training images, as the simulation does.
- The approach `library_search` is `gnn.train_generations` as it is, with its Monte Carlo search and all its growth actions.

One thing the API does not offer: a width action of a chosen size. The script makes one from the class of an action that
`list_candidate_actions` returned. A possible API change for later: `gnn.list_candidate_actions(captured, sizes=...)`.

## Parts

| Part | Question | What happens |
| --- | --- | --- |
| `gains` | Which candidate is best, and by how much? | A network with layers of mixed sizes trains a generation. Every hidden layer is tried with 1.25, 1.5 and 2 times its neurons, each in its own copy that trains one more generation, twice with other batches. Everything a formula may use is saved. Then the network grows by a random candidate, four times in all. |
| `layers` | Which layer? | Networks grow seven times. Every growth widens one layer by 1.5, and the approach names the layer. |
| `budget` | Which layer and how many? | Every growth may add 30% of the parameters. It is spent in small steps (one layer by 1.25), and before every step the approach names the layer with the highest score for every added parameter. All approaches end with the same number of parameters. |

The part `gains` is also the data for a search through formulas on real growingnn networks
(`experiments/exp048_search_of_formulas.py`), as round 7 of Experiment 047 did on the small networks.

## Approaches

| Approach | Kind | Source |
| --- | --- | --- |
| `size_and_place`, `size_and_inputs` | our formula, structure only | Experiment 047, rounds 1 to 6 |
| `found_from_the_weights`, `found_from_the_history`, `found_for_the_size_of_the_gain` | our found formulas | Experiment 047, round 7 |
| `weights_and_inputs`, `history_and_inputs`, `our_formulas_together` | the found formulas with the inputs for every neuron in place of the place of the layer | quick rounds of this experiment |
| `inputs_then_trial`, `history_then_trial` | a formula with growingnn's simulation: the formula names two candidates, a short trial chooses | this experiment |
| `narrowest`, `by_chance` | simple rules | |
| `round_robin` | one layer after the other; with a budget, the same factor for every layer | the schedule of GradMax (ICLR 2022); EfficientNet (ICML 2019), MorphNet (CVPR 2018) |
| `style_of_gradmax` | how much the squared gradient grows with the new neurons | Evci et al., GradMax, ICLR 2022 |
| `style_of_firefly` | how much lower the loss is after 20 steps with the new neurons | Wu et al., Firefly, NeurIPS 2020 |
| `style_of_rigl` | the mean gradient of the weights of the layer | Evci et al., Rigging the Lottery, ICML 2020 |
| `style_of_snip` | the mean of weight times gradient | Lee et al., SNIP, ICLR 2019 |
| `style_of_north` | how many directions the outputs of the layer use | Maile et al., NORTH, AutoML-Conf 2022 |
| `short_trial` | a short training of every candidate | what growingnn's search does |
| `library_search` | growingnn's own search with all growth actions (part `layers` only) | reference |
| `no_growth` | the same network, never grown | the zero of the comparison |

The styles are our short versions of the ideas as a score for a candidate, not the code of their authors. Not included, because
they have no paper at a well-known conference: Self-Expanding Neural Networks (arXiv only) and TINY (a journal, TMLR). NORTH is
from the AutoML conference, which is younger and smaller than the others: drop `style_of_north` with `--approaches` if that is
not good enough. RigL and SNIP are criteria for single connections; here they score a layer.

## Rules fixed before the run

- The validation loss of the last generation counts, as the mean of its last three epochs (single epochs jump by several
  percent): the mean of the seeds for every dataset, then the mean of the datasets in % of the loss of the network that never
  grows.
- The validation error (1 - accuracy) is compared the same way next to it. growingnn's own search scores accuracy, and in the
  check of the settings a grown network gained accuracy (90.3% against 88.1%) while its loss rose again in the last
  generations.
- No approach is tuned on the runs of the cluster. The formula variants with the inputs for every neuron were added after the
  quick rounds on this computer, before any run of the cluster.
- In the search of formulas, the networks of the seeds 1, 3, 5, 7 choose and those of the seeds 2, 4, 6, 8 check.

## Settings of the cluster

Four datasets (MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100), 8 seeds, 15 epochs for a generation, SGD with momentum 0.9 and a
weight decay of 0.0005, batches of 128, 5,000 training images held out for validation. Every generation trains in three equal
parts with a learning rate of 0.05, 0.015 and 0.005, so that the loss at its end is settled; each part is its own call of
`gnn.train_generations`. growingnn raises every learning rate below 0.001 to 0.001 without a word (`MIN_LEARNING_RATE`), which
is why a first try with AdamW at 0.001 could not lower its rate; the script now stops if a rate would be raised.
`library_search` is one call, with one cosine from 0.05 to 0.005 over its whole run. Start network: three convolutions of 8 channels with
normalization and pooling, two dense layers of 16 neurons (in the part `gains`: 4, 8 or 16 channels and 8, 16 or 32 neurons,
drawn by the seed).

| Part | Units | Trainings of a unit |
| --- | ---: | --- |
| `gains` | 32 | 4 moments x (2 + 15 candidates x 2) generations, 140 in all |
| `layers` | 672 | 8 generations; with trials a few short ones more; `library_search` 7 searches of 5 minutes |
| `budget` | 544 | 8 generations |

Time, from the quick rounds on the GPU of this computer (an RTX 5050, so only a rough guide): a growing unit of the full size
took about 10 minutes on Fashion-MNIST, and one job used about 14% of the GPU: the processor is the limit. With that, `layers` is about 110 GPU-hours and
`library_search` about 60 more, `budget` about 110, `gains` about 90. The networks are tiny, so a job uses little of a GPU:
four to eight jobs can share one. To spend less: `--seeds 1 2 3 4 5`, or leave `library_search` out with `--approaches`.

## How to start

From the repository root, every job on its own GPU:

```
python experiments/exp048_which_layer_and_how_many.py --download-only
python experiments/exp048_which_layer_and_how_many.py --part layers --tiny
python experiments/exp048_which_layer_and_how_many.py --part layers --approaches no_growth --seeds 1
python experiments/exp048_which_layer_and_how_many.py --part gains  --shard 0/8      # ... to 7/8
python experiments/exp048_which_layer_and_how_many.py --part layers --shard 0/16     # ... to 15/16
python experiments/exp048_which_layer_and_how_many.py --part budget --shard 0/16     # ... to 15/16
python experiments/exp048_which_layer_and_how_many.py --part layers --only-summary
python experiments/exp048_search_of_formulas.py
```

- Line 1 fetches the datasets once. Jobs that start together must not download the same files at once.
- Line 2 tries everything in a few minutes, in its own folder.
- Line 3 is the check before the long run (skill "start small and let generations level off"): look at the validation loss of
  every epoch in `layers/runs/<dataset>/seed1/no_growth.json`. The loss should be almost flat at the end of the first 15 epochs,
  and the accuracy still far from what the dataset allows. If not, change `epochs` or the start widths in `Settings` first.
- Finished units are skipped, so a stopped job can be started again with the same line.

Results: `experiments/output/exp048_which_layer_and_how_many/<part>/summary.json`, rewritten after every unit.

## The quick rounds before the cluster (this computer, 29 December, 16:17 to 17:05)

They ran on this computer's GPU (the script takes it when there is one), with up to 16 small jobs at once. No other training
was running.

| Round | What | Result |
| --- | --- | --- |
| 1 | Can the public API do it? | Yes: one generation without an action, a width candidate for every layer, an action of any size, the output of the network kept. |
| 2 | The gain of every candidate: 2 datasets, 3 seeds, 3 moments, 270 candidates | The formulas with "the first layer gains 2.7 times more" name the first convolution, which gains least. `size_and_inputs` is the best of our formulas. A search through 18,000 formulas found nothing that held on the third seed: 18 moments are too few. |
| 3 | Networks that grow four times, one layer at a time: 2 datasets, 2 seeds, 21 approaches | All approaches run. The new variants with the inputs for every neuron end lower than the formulas with the place. |
| 4 | Growing with a budget: 2 datasets, 2 seeds, 17 approaches | All approaches end with the same number of parameters, within 2%. |
| 5 | The cluster settings on Fashion-MNIST, the network that never grows and one that grows by `size_and_inputs` | A generation levels off in 15 epochs, at 84% accuracy with 1,882 parameters. With a constant learning rate the validation loss of single epochs jumped by up to 8%, so a generation now trains in three parts with a falling rate, and the last three epochs count. The grown network ended at 90.3% accuracy against 88.1%, but its loss fell to 0.29 and rose again to 0.34: that is why the error is compared too. |

Round 2, the order of the candidates of a moment (rank correlation with the measured gains, 6 moments of seed 3):
`style_of_firefly` 0.49, `size_and_inputs` 0.39, `style_of_north` 0.25, `found_from_the_history` 0.20, `size_and_place` 0.14,
`narrowest` 0.08, `found_from_the_weights` 0.05, `style_of_gradmax` -0.10, `style_of_rigl` -0.15, `style_of_snip` -0.37.

Round 3, the loss at the end in % of the loss of the network that never grows (4 runs each):
`library_search` 80.5, `weights_and_inputs` 85.5, `style_of_north` 86.0, `narrowest` 87.4, `history_then_trial` 88.5,
`our_formulas_together` 88.5, `history_and_inputs` 92.1, `inputs_then_trial` 92.3, `size_and_inputs` 93.8, `short_trial` 94.7,
`found_for_the_size_of_the_gain` 94.7, `round_robin` 95.7, `found_from_the_history` 97.3, `size_and_place` 98.0,
`style_of_rigl` 98.5, `style_of_firefly` 98.9, `by_chance` 101.3, `found_from_the_weights` 103.5, `style_of_gradmax` 106.0,
`style_of_snip` 107.4.

Round 4, the same with a budget (4 runs each, 5,100 to 5,330 parameters at the end):
`our_formulas_together` 86.1, `style_of_north` 87.6, `size_and_inputs` 88.6, `style_of_firefly` 88.7, `weights_and_inputs` 88.8,
`narrowest` 89.2, `round_robin` 90.7, `style_of_rigl` 91.7, `style_of_snip` 92.0, `by_chance` 93.9, `size_and_place` 93.9,
`found_from_the_history` 93.9, `history_and_inputs` 95.3, `found_from_the_weights` 98.2, `found_for_the_size_of_the_gain` 99.8,
`style_of_gradmax` 101.4.

The rounds 2 to 4 train far too little (5 epochs on 12,000 images for a generation, a constant learning rate, the loss of the
last epoch), so a generation does not level off and the differences are small next to the chance of a training. They show
that the script works and which formulas fail at once on convolutions. They do not show which approach is best.

## After the run

- `python experiments/exp048_search_of_formulas.py` searches formulas on the measured gains (seeds 1, 3, 5, 7 choose, the
  others check) and grades the scores of all approaches on the same candidates. The summary of the part `gains` also has
  `another_training`: what a second training of the same candidates knows, the limit for every score.
- A report (048) with its generator is not written yet: it follows the results.
