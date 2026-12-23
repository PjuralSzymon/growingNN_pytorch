---
name: start-small-and-let-generations-level-off
description: The idea of growingnn is to grow a small network into a big one, so every growing run starts from a network that is clearly too small for its task, and every generation is long enough for training to level off before the next action. Use before writing or changing any growing run (an experiment in experiments/, a probe, a regression, an example), when choosing the start network, its widths, the epochs or number of generations, when copying the settings of an older experiment, when a training history shows no jumps after actions, and when reviewing a report on how well growing works.
---

# Start small, and let every generation level off

## The rule

growingnn grows a **small network into a big one**. A run can only show that when both are true:

1. **The start network is small.** Clearly too small for the task, so there is room to grow.
   Never start from a network that is already big, or that already solves most of the task.
2. **Generations are long enough.** Training slows down and the curve becomes almost flat before the
   next action. Only then can we see what the action brought.

This is a rule of the user (22 December 2026). Do not break it to reach a better final accuracy or to
save time. If an experiment seems to need a big start network or short generations, ask the user first.

## The picture to aim for

The Summary figure of report 013 (Phase 18, Monte Carlo 2): after every gray line, which is the end of a
generation, the training accuracy steps up, and the parameter count rises with it. A reader sees in one
look that every action brought something. A growing run should give this picture. When you design a
run, ask whether its training history will look like that one (the user, 23 December 2026).

Start networks whose saved runs show these jumps (training gain in the last epochs before an action →
in the first epochs after it, median over the runs):

| Task | Start network | Epochs per generation | Before → after an action |
| --- | ---: | ---: | --- |
| CIFAR-10 | 904 parameters | 30 | +0.4 → +1.1 to +1.5 points (5 epochs) |
| CIFAR-100 | 1,624 | 30 | +0.7 → +1.2 to +1.5 points (5 epochs) |
| Tiny ImageNet | 2,424 | 15 | +0.5 → +1.0 points (3 epochs) |
| TinyStories | 8,328 | 10 | loss 0.00 → 0.06 lower (3 epochs) |

On TinyStories the curve is flat before the action, but a typical action makes the network only 1%
larger, so the step is small. A small start network is not enough when the actions are tiny.

## Why: the mistake of Experiment 025 (report 020)

Experiment 025 started with networks that were already big and trained only 10 epochs per generation.
The jumps after actions, which we knew from Experiment 013, were gone. It looked like a bug in
growingnn. It was the setup: two runs of the older setup (the CIFAR-10 growth regression) with the same
growing code still jumped.

| CIFAR-10 | Older setup | Experiment 025 |
| --- | --- | --- |
| Parameters at the start | 904 | 288,746 (about as many as ResNet-20) |
| Epochs per generation | 30 | 10 |
| Training accuracy before the first action | 42 and 46% | 77% |
| Size of a typical action (median) | network × 1.7 | network × 1.2 |
| Training accuracy, 5 epochs before → 5 epochs after an action | +0.4 → +1.6 points | +1.2 → +0.7 points |

- A network that has learned most of the task has little left to gain, so no action can show much. In
  the older setup, too, the jumps shrank as the accuracy rose.
- One new layer is a small change for a big network and a big change for a small one.
- With short generations the network is still improving by itself when the action comes. Its effect
  is then lost in the improvement that would have come anyway.
- 55 of the 178 time series runs never grew at all: the start network (0.22M parameters) reached the
  target alone.

The start size and the generation length changed together, so we do not know how much each one did.

## How to choose the start network

- **Make it narrow.** A few channels per layer. The 904-parameter network has two convolutions with 8
  channels. In the three-stage network of Experiment 025, widths of (4, 8, 16) instead of
  (32, 64, 128) give about 5,000 parameters on CIFAR-10 instead of 289,000. We have not tried this one yet.
- **Keep what no action can add,** such as a stride that halves the image, normalization and a
  residual block to copy. Small means few channels, not a missing structure.
- **Compare it with known networks.** When a known small network for the task (ResNet-20 has 0.27M
  parameters) is about as large as the start network, the start network is too big.
- **An easier task needs a smaller start.** What is small for CIFAR-100 is big for MNIST or a time
  series.

## How to choose the generation length

- Train the start network alone and look at its curve. A generation ends where the curve is almost
  flat, not where it is still climbing.
- As a guide, the last 5 epochs of a generation should add no more than about half a point of training
  accuracy (the older setup: +0.4, with 30 epochs). An action should add clearly more than that.
- Scale the learning rate schedule with the generations and epochs, so late actions still get a useful rate.
- **When time is short, use fewer generations, datasets or seeds, not shorter generations.**

## Check before a long run

Train only the first generation (minutes on a GPU) and answer:

1. Is the accuracy still far below what the task allows? If not, the start network is too big.
2. Would growing end before the first action, because the target is already reached? Then it is much too big.
3. Is the curve almost flat at the end? If not, the generation is too short.
4. Then try a few actions from the list, each on a copy of the trained network, and train every copy
   for a few epochs. Does at least one gain clearly more than the last epochs of the generation did?
   If none does, the long run will show no jumps.

This check is short (one generation and a few actions), so it may run on the user's PC before a long run
goes to the server. Say the answers to the user with the numbers, before the long run starts.

## Check after the run

- Draw the training history with the end of every generation (`generation-aligned-charts`). Compare the
  5 epochs before and after every action.
- No jumps? Look at the start size, the size of the actions and the generation length first, and
  only then for a bug.
- When a run broke this rule, its report says so in a box near the top: its final accuracy holds, but
  it says little about growing.

## What this rule is not

- **Not a way to make growing look good.** The start network and the generation length are chosen
  before the run and stay the same for everything that is compared (`do-not-force-experiment-results`).
- **Not a promise of better accuracy.** The two runs of the older setup ended growing at 77 and 82%
  validation accuracy on CIFAR-10, Experiment 025 at 92 to 93%. A small start may need more generations to get there. How far
  it gets is exactly what we want to measure.
