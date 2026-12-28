---
name: formulas-for-learning-and-forgetting-need-no-data
description: The goal of the research on adding neurons is two functions, learning and forgetting, calculated only from the state of the network before and after a change - nothing from the dataset, no forward and no backward propagation. Use whenever you design, change, grade or review a formula for learning, forgetting, the best difference d of new neurons or the best number of new neurons n; when you write or change an experiment, a report or a note about them (reports 022, 025, 026, Experiments 040, 041, 042 and what follows); when you choose which quantity such a formula may use; when you bring such a formula into growingnn; and when a method that uses data looks better than one that does not.
---

# Formulas for learning and forgetting need no data

## The goal

When growingnn changes a network, for example when it adds neurons to a layer, two things happen:

- **Learning**: the progress. How much new the network can learn after the change.
- **Forgetting**: how much of what the network knew before the change is gone after it.

We want **two functions** that say both *before* the change is made: one for learning and one for
forgetting. Then growingnn can choose the change where learning minus forgetting is largest, without
trying it.

This is a rule of the user (28 December 2026). There are two tasks, and both are important:

1. **The difference d**: how different a new neuron is from the neuron it copies. Learning and
   forgetting both rise with d, so there is one best value. It is *derived* from the two functions,
   as the place where learning minus forgetting is largest. It is not fitted to results. So far:
   learning(d) = L · ln(d / d0), forgetting(d) = F · d⁴, d_best = (L / (4 · F))^(1/4)
   (reports 022 and 026, Experiment 041).
2. **The number of new neurons n**: how learning and forgetting change with how many neurons a
   layer of N neurons gets, and from that the best n (report 025, Experiments 040 and 042).

The shape of the functions may change when measurements say so. The rule below does not.

## The rule: only the state of the network

A formula for learning or forgetting may use **only what the network itself is, before the change
and after it**. Nothing that comes from the dataset, and no forward or backward propagation.

| May be used | May not be used |
| --- | --- |
| The weights and biases of the network before the change, and anything calculated from them: their size, variance and spread, rank, singular values, how similar two neurons are | Examples of the dataset, in any number |
| The weights and biases after the change: the new neurons as they would be added | Numbers taken from the dataset: means and spreads of its inputs, how often a class appears |
| The loss that the training has already recorded | Any forward propagation: a run of the network, or of a part of it, on data, on random inputs or on made-up inputs |
| How many neurons are added (n) and how many the layer has (N) | Any backward propagation: gradients of any kind |
| The type of every layer and its activation function | Any training, trial or measurement after the change |
| The structure: which layer reads which, and the number of outputs K | A new measurement of the loss or the accuracy, made only for the formula |

Ask of every letter in a formula: **could I calculate it for a network whose dataset I have never
seen, without running the network once?** If not, the letter is out.

What stands in for the data are assumptions that are the same for every dataset and are written
down, such as "the inputs have mean 0 and spread 1" or "the sum of a neuron is a bell curve whose
middle and spread come from the weights" (the D of report 026). These are calculations, not
measurements.

When a quantity is not clearly on one side, ask the user before using it. An example: the means
and spreads that a batch normalization layer keeps from its training. They are part of the network,
but they were measured on data.

## Why

- **A user brings a network we do not know.** growingnn should look at it and say at once how to
  grow it. A method that needs the data has to run examples through the network for every layer
  that could grow, which is slow in big networks.
- **A function of the weights holds for every dataset.** A function that was tuned with the help of
  one dataset may describe only that dataset.
- **It is a real explanation.** When learning and forgetting can be calculated from the weights, we
  know what in the network causes them.

## Data is for checking, never for the formula

Experiments still train networks and run them on data. That is how we *measure* the real learning
and forgetting, to grade a formula. Keep the two sides apart:

- **The code of a formula gets no data.** It takes the weights, the recorded loss, n, N, K and the
  kinds of layers and activations, and it has no way to reach the dataset or to run the network.
  `experiments/exp041_formulas_from_the_weights.py` is the example to follow: nothing is trained
  and no network runs there.
- **Measurements stay in the experiment and in its grades**, next to the formula and never inside it.
- **A method that needs data may be shown as a comparison**, marked "needs examples", as the whole
  network on 100 examples in report 026. It is never the proposal.
- **A fixed number in a formula** (like the 150 in L) is fine when it is one number for every
  network and every dataset. Show that it works on datasets that were not used to find it. A number
  that has to be found again for each dataset breaks the rule.
- **A report says what every formula uses**, in a small table as Table 3 of report 026, so that a
  reader can check the rule.

## When the formula without data is worse

Say so with the numbers: how far it is behind the method with data, and where. That gap is a result
(`do-not-force-experiment-results`). Do not close it by letting a little data in: "only 100
examples", "only one run on random inputs", "only the gradient of one batch". Look for a better
calculation from the weights, or report that none was found.

## Before saying it is done

1. List every input of every formula. Is each one in the left column of the table?
2. Does the code of the formula run with only the saved weights and the recorded loss?
3. Does the report or note say which methods need data and which do not?
4. Is the best d or n derived from the two functions, and are both functions shown, not only the
   result?
