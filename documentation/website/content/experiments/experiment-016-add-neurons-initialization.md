# Experiment 016: AddNeurons initialization — weight rescaling or function-preserving

## Purpose

AddNeurons widens a dense layer by blending the old weights into the wider matrix (quasi-identity **rescaling**, `resize_layer_output`). The alternative keeps every old weight in place, gives the new neurons random incoming weights and zero weights where they are read (**preserve**, `grow_layer_output` in the experiment script), so the network's output does not change at the growth step. Commit `1cb211c` switched AddNeurons to preserve; after this experiment the switch was undone and AddNeurons kept the rescaling.

Questions:

1. How much accuracy does each version lose at the growth step itself?
2. After training continues, which version reaches higher test accuracy: one epoch later (what a short simulation sees) and at the end of the run?
3. Does growing help at all compared with not growing?

## Setup

Script: `experiments/train_cifar10_exp016_add_neurons_init.py`. Run data: `experiments/output/train_cifar10/runs/exp016_add_neurons_init/` (`units/`, `summary.json`). Snapshot: `documentation/website/data/experiments/experiment-016-add-neurons-initialization.json`.

| | |
| --- | --- |
| Dataset | CIFAR-10, 50,000 training images, horizontal flips; accuracy on the 10,000 test images (never used for training or for choosing anything) |
| Network | `Conv 3→16` + BN + ReLU + pool, `Conv 16→32` + ReLU + pool, `Linear 2048→32` + ReLU, `Linear 32→32` + ReLU, `Linear 32→10` |
| Schedule | 10 base epochs, then 3 growth steps, each followed by 5 epochs (25 epochs) |
| Growth step | both dense hidden layers grow by the same ratio |
| Tested | method (`rescale`, `preserve`) × ratio (×1.1, ×1.5, ×2.0), and `none` (no growth) |
| Fixed | SGD, learning rate 0.02, momentum 0.9, weight decay 5e-4, batch 128; a new optimizer at every growth point in every arm, as in `train_generations` |
| Seeds | 10 (1, 2, 3, 4, 5, 6, 7, 8, 9, 10) |

The comparison is paired. Each seed trains one base network; every arm of that seed starts from that checkpoint and sees the same batches in the same order. Arms differ only in the growth step, so differences are reported per seed as `preserve − rescale`.

## Results

![Mean test accuracy by epoch for each growth ratio](/assets/experiments/016-test-accuracy-by-epoch.png)

> [!CAPTION] Figure 1. Mean test accuracy over seeds after each epoch, one panel per growth ratio. Dotted lines mark the growth steps. The gray line (no growth) is the same in all panels.

| Arm | Seeds | Final parameters | Output change at growth (relative) | Test acc. change at growth (pp) | Test acc. one epoch after vs before growth (pp) | Final test acc. (%) | Best test acc. (%) | Final training loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `none` | 10 | 72,058 | — | — | — | 72.18 ± 0.65 | 73.23 ± 0.49 | 0.568 ± 0.010 |
| `rescale_x1.1` | 10 | 91,255 | 0.500 ± 0.016 | -4.42 ± 1.17 | -0.04 ± 0.54 | 73.06 ± 0.63 | 73.54 ± 0.36 | 0.564 ± 0.009 |
| `preserve_x1.1` | 10 | 91,255 | 0.000 ± 0.000 | +0.00 ± 0.00 | +0.19 ± 0.52 | 72.38 ± 0.93 | 73.40 ± 0.32 | 0.562 ± 0.010 |
| `rescale_x1.5` | 10 | 239,258 | 0.577 ± 0.004 | -1.83 ± 0.67 | +0.11 ± 0.50 | 74.06 ± 0.44 | 74.50 ± 0.35 | 0.492 ± 0.010 |
| `preserve_x1.5` | 10 | 239,258 | 0.000 ± 0.000 | +0.00 ± 0.00 | +0.42 ± 0.53 | 72.73 ± 0.72 | 73.52 ± 0.51 | 0.544 ± 0.011 |
| `rescale_x2.0` | 10 | 598,010 | 0.731 ± 0.003 | -6.65 ± 1.76 | -0.17 ± 0.54 | 72.84 ± 0.89 | 73.42 ± 0.41 | 0.592 ± 0.009 |
| `preserve_x2.0` | 10 | 598,010 | 0.000 ± 0.000 | +0.00 ± 0.00 | +0.16 ± 0.67 | 73.28 ± 0.93 | 73.71 ± 0.51 | 0.521 ± 0.012 |

> [!CAPTION] Table 1. Mean ± standard deviation over seeds. "Output change" is the mean absolute change of the logits on 5,000 training images divided by their mean absolute value, averaged over the growth steps. Changes at growth are averaged over the growth steps of a run. Training loss is the running mean of the last epoch.

![Paired difference preserve minus rescale](/assets/experiments/016-preserve-minus-rescale.png)

> [!CAPTION] Figure 2. Test accuracy of `preserve` minus `rescale` on the same seed, in percentage points. Gray dots are seeds, the diamond is the mean, bars are the 95% confidence interval of the mean (paired, Student t). Above zero means `preserve` is better.

| Ratio | Seeds | At growth (pp) | One epoch after (pp) | Mean over all epochs after base (pp) | Final test acc. (pp) | Seeds where preserve is higher at the end |
| --- | --- | --- | --- | --- | --- | --- |
| ×1.1 | 10 | +4.42 [+3.59, +5.25] | +0.23 [-0.21, +0.67] | -0.19 [-0.35, -0.03] | -0.67 [-1.28, -0.07] | 2 of 10 |
| ×1.5 | 10 | +1.83 [+1.36, +2.31] | +0.31 [-0.04, +0.66] | -0.64 [-0.76, -0.52] | -1.33 [-1.95, -0.72] | 0 of 10 |
| ×2.0 | 10 | +6.65 [+5.39, +7.91] | +0.33 [-0.12, +0.79] | +0.18 [+0.06, +0.30] | +0.44 [+0.06, +0.82] | 8 of 10 |

> [!CAPTION] Table 2. `preserve − rescale`, mean over seeds with the 95% confidence interval in brackets. An interval that contains zero means the experiment does not separate the two versions on that measure.

## Limitations

- One dataset, one small network, dense layers only, a fixed learning rate and a fixed growth schedule. The growth steps are scripted; no search chooses them.
- Both dense layers grow together, so the two versions are compared on a larger change than a single AddNeurons action.
- Each growth step is followed by only 5 epochs, and the run ends 5 epochs after the last growth.
- Test accuracy is used only for reporting; there is no separate validation split in this experiment.

## Conclusions

**The experiment does not confirm that the function-preserving version is better.** It is better at the growth
step, and worse or equal after training, depending on the ratio.

1. **At the growth step, `preserve` loses nothing and `rescale` loses 1.8 to 6.7 pp** of test accuracy (Table 1).
   Rescaling changes the logits by 50% to 73% of their size.
2. **One epoch later the two are not separated.** `preserve` is 0.2 to 0.3 pp higher at every ratio, but all three
   confidence intervals contain zero (Table 2). `rescale` recovers its loss within one epoch.
3. **At the end of the run the answer depends on the ratio.** `rescale` is higher at ×1.1 (0.67 pp, 8 of 10 seeds)
   and at ×1.5 (1.33 pp, 10 of 10 seeds). `preserve` is higher at ×2.0 (0.44 pp, 8 of 10 seeds).
4. **The training loss moves the same way as test accuracy.** At ×1.5 `rescale` ends with a training loss of 0.492
   and `preserve` with 0.544; at ×2.0 it is 0.592 against 0.521. So the difference is in how well the grown network
   trains in the 5 epochs after each step, not in generalization.
5. **Growing helped in every arm** compared with no growth (+0.2 to +1.9 pp at the end), most with `rescale` ×1.5.

Not explained by this experiment: why `preserve` trains more slowly at ×1.1 and ×1.5, and why `rescale` is worst
at ×2.0 although it is best at ×1.5. The loss at the growth step is also not monotonic in the ratio
(−4.4, −1.8, −6.7 pp).

Useful next experiments:

- The same comparison with 20 or more epochs after each growth step, to see whether `preserve` catches up or
  stays behind.
- `preserve` with small random outgoing weights instead of zeros, and with new incoming weights scaled to the
  old neurons' norm, to test whether the new neurons start learning too slowly.
- One growth step of one layer (a single AddNeurons action) on the trained Experiment 011 networks, and the two
  versions inside `train_generations` with the search choosing the actions.
