# Experiment 046: other ways to add neurons, next to our copies

Started on 28 December 2026, branch `work/action-analysis`. The first test has run, and its results are in report 045 (best formula that needs no data). The full experiment is only a design and waits for the user's yes.

> **WARNING.** In the first test, random new neurons with outgoing weights 0 learned about three times as much as our copies with the calculated difference, forgot nothing, and needed no calculation. They were also better than copies with the best of 20 differences. `AddNeurons` in growingnn makes copies with a calculated difference by default. If the full experiment confirms the first test, this default is the wrong one.

## The question

A layer gets n new neurons, and n is given. How should they start, so that the network learns the most and forgets the least? And what does the calculation cost?

## The first test (done)

`experiments/exp046_ways_to_add_neurons.py` doubles every layer of the networks that Experiment 041 saved, in seven ways, and trains all of them on with the same batches: our copies (with the formula of report 045, L02 with F10 and the D through all layers; the first run of 28 December used L02 with F08 by mistake and is kept in `experiments/output/exp046_ways_to_add_neurons_ours_was_L02F08`), Net2Net exact and with a little noise, random neurons with output 0, opposite pairs (the idea of Variance Transfer), GradMax, and random neurons. The versions are our own short ones, not the authors' code. The exact copies end with the same loss as those that Experiment 041 saved (checked on 12 networks).

```powershell
$env:PYTHONPATH = "."; python experiments\exp046_ways_to_add_neurons.py --datasets made_up mnist fashion_mnist text
```

CIFAR-10 is for Eden, from the repository root there. It needs the networks of Experiment 041 in `experiments/output/exp041_formula_sets_for_new_neurons/runs/cifar10`:

```bash
PYTHONPATH=. python experiments/exp046_ways_to_add_neurons.py --datasets cifar10
```

Copy `experiments/output/exp046_ways_to_add_neurons/runs/cifar10` back, then rewrite the summary with `--only-summary`.

## The full experiment (design, not built)

| | Value |
| --- | --- |
| Networks | new ones, seeds 5 to 9, so that nothing was chosen on them |
| Datasets | made-up numbers, MNIST, Fashion-MNIST, CIFAR-10 (Eden), TinyStories text |
| Structures | 1, 2 and 4 hidden layers of 8, 32 and 128 neurons, every hidden layer grows |
| New neurons | N/2, N and 2N |
| Moment of adding | after 30% of the training and at its end |
| Training after it | the short one of Experiment 041, and one as long as the training before |
| Ways without data | our copies, Net2Net, random neurons with output 0, NORTH-Weight (orthogonal to the old weights, where the layer has free directions), opposite pairs |
| Ways with data | Experiment 022 (100 examples), GradMax, TINY, Firefly |
| Zero | the same network without new neurons, trained just as long |
| Learning rate | the best of three for every way, chosen on seeds that are not used later |

Measured for every way: forgetting (squared Change of the answers) and the rise of the loss right after the growth, learning at the end, the number of steps until the network is better than without new neurons, the seconds of the calculation, and the examples it needs.

**Rule, fixed before the run:** a way is better than our copies when its net gain is higher on at least four of the five datasets and the range of 95% of the lead does not hold 0.

**After it:** growing runs with growingnn, the way of today against the winner, CIFAR-10 and text, several seeds.

## Open questions for the user

- TINY and Firefly need more code (a line search, a short training of candidates). Are they needed in the first full run, or only when GradMax comes close to the best way?
- With output 0 there is nothing to forget. A small output above 0 may learn faster and forget a little. This would be a new "difference", with a learning and a forgetting function of its own.

## Forgetting during the training, and the learning rate (scratch check, 28 December 2026)

The first test counts forgetting only at the moment of adding. Ways whose new neurons start with outgoing weights 0 (or in pairs that cancel out) leave the answers unchanged, so their forgetting is 0 **by construction**. This says nothing about what they lose while the network trains on. A scratch check measured the loss at 17 moments of the training after the growth (72 networks of Experiment 041, 3 seeds, four datasets, n = N, end of the training; not in the repository). Everything is in % of the loss before, against the same network without new neurons at the same step:

| Way | Loss at adding | Worst extra loss during the training (middle layer; Fashion-MNIST / MNIST / text) | Steps until it stays better than no new neurons (of 550 to 750) | Learning at the end |
| --- | --- | --- | --- | --- |
| Our copies (L02 with F10) | +1.6 | 1.5 / 2.3 / 1.7 | 381 | 0.80 |
| Net2Net, exact copies | 0 | 1.3 / 2.0 / 1.1 | 488 | -0.71 |
| Random neurons, output 0 | 0 | 0.6 / 1.1 / 0.9 | 247 | 2.52 |
| Opposite pairs | 0 | 4.1 / 7.1 / 2.5 | 427 | 0.38 |
| GradMax | 0 | 1.3 / 2.3 / 1.2 | 342 | 0.68 |

- **Every way gets worse than no new neurons for a while**, also the ones with "forgetting 0". The dip is about as deep as with our copies; opposite pairs dip 2 to 4 times deeper.
- **GradMax cannot give every new neuron a direction.** It has at most as many as the smaller side of the gradient matrix. In layers of 32 neurons before 10 outputs, 22 of the 32 new neurons got none; they start with 0 on both sides and never learn.
- **The learning rate decides more than the way.** With a 10 times lower rate after the growth (24 networks, seed 0), the dips shrink to 0.2 to 0.3%, all sensible ways end within 1 point of each other (opposite pairs 0.64, random with output 0 0.39, GradMax 0.34, Net2Net -0.10, our copies -0.36), and the lower rate alone makes the network **without** new neurons 4.4% better. So the first test is not yet a fair ranking.

**What a fair comparison needs, in addition to the design above:** (1) forgetting as two numbers, the Change at adding and the worst extra loss during the training; (2) the learning rate after the growth chosen for every way on separate seeds, with "no new neurons" getting the same choice; (3) GradMax with standard ReLU as well, and its neurons without a direction counted; (4) the deciding test inside growingnn: `AddNeurons` variants (copies with calculated d, random neurons with output 0, GradMax) in the same growing runs.
