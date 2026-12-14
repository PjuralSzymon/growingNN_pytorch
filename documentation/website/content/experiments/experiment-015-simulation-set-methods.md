# Experiment 015: simulation-set methods on CIFAR-100

## Context

This experiment checks whether the way the simulation set is built (Moderate, CCS or EL2N) changes how well Monte Carlo 2 grows a network on CIFAR-100, with three seeds per method.

## Setup

This experiment grows a network on CIFAR-100 nine times from the same starter: three ways to build the simulation set (Moderate, CCS and EL2N), three seeds each. Only the simulation-set method changes; everything else is the same in every run.

The search scores every candidate action by a short training on this small simulation set. Experiment 011 compared five ways to build it on CIFAR-10 and MNIST, with two seeds each, and could not choose one: Moderate was best on CIFAR-10, CCS on MNIST. So here the methods are compared on a harder dataset, in whole growth runs and with three seeds.

| Method | How it picks the 4,500 examples |
| --- | --- |
| Moderate | Selects examples whose distance from their class mean is closest to the class's median distance. |
| CCS | Estimates difficulty with a linear classifier, removes the hardest 30% and samples evenly across the remaining difficulty range. |
| EL2N | Keeps the examples on which a linear classifier makes the largest errors. |

> [!CAPTION] Table 1. The three simulation-set methods. All keep classes balanced and use 10% of the training set (4,500 of 45,000). See Experiment 011 for details.

| Setting | Value |
| --- | --- |
| Dataset | CIFAR-100: 45,000 training, 5,000 validation, 10,000 test images |
| Starter | 8 channels, BatchNorm and one residual block (1.6 thousand parameters) |
| Schedule | 10 generations × 30 epochs, learning rate on a cosine to almost zero |
| Search | Monte Carlo 2, 8 searches of 75 s per candidate, 10 scoring epochs |
| Seeds | 1, 2 and 3 for every method |

> [!CAPTION] Table 2. The fixed setup, the same as CIFAR-100 in Part 2 of Experiment 014, including its finalist step: after each search the 4 best candidates are trained 2 more times and scored on the whole validation set, and the best of them is applied. Seed 1 CCS is the Experiment 014 run; the other eight runs were trained by this experiment.

## Training

![Mean training history over three seeds](/assets/experiments/015-history-all-seeds.png)

> [!CAPTION] Figure 1. Training accuracy (top, solid) and validation accuracy (bottom, dotted) per epoch, the mean of seeds 1–3 for each method. The shaded band spans the lowest to the highest seed. Gray lines are generation boundaries (30 epochs).

On average Moderate and CCS stay together until generation 5, then Moderate pulls ahead (validation 55.5% against 52.3% at the end). EL2N falls behind already in generation 1 and ends at 49.1%. The bands overlap almost everywhere, because one seed of each method grows much faster than the others.

**What we check: does one method lead in every seed?**

![Training accuracy and parameters of every run](/assets/experiments/015-history-every-run.png)

> [!CAPTION] Figure 2. All nine runs: training accuracy per epoch (top) and parameters in thousands, log scale (bottom). One color per method; solid seed 1, dashed seed 2, dash-dot seed 3. Gray lines are generation boundaries (30 epochs).

**Answer: no.** Moderate leads on seeds 1 and 2, CCS on seed 3. In every seed the leader pulls away after generation 1 or 2, when it widens, and the gap then stays to the end. EL2N is last on seed 2; it spent its first action on a convolution of 0.6 thousand parameters and was flat at about 14% for the whole of generation 1.

Two runs overfit: seed 1 Moderate (training 80.5%, validation 62.2%) and seed 3 CCS (75.4% and 58.9%), the two largest networks. Seed 1 EL2N has a 10.0 pp gap (61.2% and 51.2%); the other six stay within 4.1 pp.

### Actions chosen

**What we check: does the moment of the first widening to 64 channels decide the final result?**

![First widening to 64 channels against final test accuracy](/assets/experiments/015-widening.png)

> [!CAPTION] Figure 3. For every run: the generation after which the search first widened a convolution to 64 or more channels (x) and the final test accuracy (y). The marker size grows with the final number of parameters. "Never" means the network stayed at 32 channels or less.

**Answer: yes. Runs that widened to 64 channels early ended higher than runs that widened late or never.** The three runs that widened right after generation 1 (Moderate seeds 1 and 2, CCS seed 3) are the best run of their seed, at 60.9%, 53.4% and 59.4%. The runs that widened late or never (CCS seeds 1 and 2, EL2N seed 2) are at the bottom, at 47.9%, 50.0% and 42.7%. Widening early was the best action the search could choose, and Moderate's simulation set led the search to it in two of three seeds, CCS in one and EL2N in none. With three seeds per method this is a pattern, not a proof.

## Summary

| Method | Seed 1 | Seed 2 | Seed 3 | Mean ± std | Mean parameters (thousands) | Vs CCS, same seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Moderate** | **60.9%** | **53.4%** | 51.5% | **55.3% ± 5.0** | 486.7 | +2.9 pp |
| CCS | 47.9% | 50.0% | **59.4%** | 52.4% ± 6.1 | 265.3 | — |
| EL2N | 51.0% | 42.7% | 52.9% | 48.8% ± 5.4 | 210.5 | −3.6 pp |

> [!CAPTION] Table 3. Final test accuracy after the last generation, not the best one. "Vs CCS" is the mean of the same-seed differences (Moderate: +13.1, +3.4 and −7.9 pp; EL2N: +3.1, −7.4 and −6.5 pp).

**Moderate has the best mean test accuracy, 55.3%, but its lead is smaller than the spread between seeds.** It is 2.9 pp ahead of CCS and 6.5 pp ahead of EL2N, while each method varies by 5.0–6.1 pp between seeds, and the same-seed differences change sign. Moderate also grew the largest networks on average (486.7 thousand parameters against 265.3 for CCS).

The method seems to matter mainly through the search's first choices: Moderate most often led it to widen early. Moderate is the best default for now, and EL2N is the weakest: last on average and never the best on a seed.

## How Moderate builds the simulation set

Moderate keeps, in every class, the images that are neither the closest to the class average nor the farthest from it.

It does not train anything. Each image is treated as one long vector of its pixel values (32 × 32 × 3 = 3,072 numbers for CIFAR-100), and only distances between these vectors are used.

```text
For each class separately (every class gets the same number of images, its quota: 45 of the 4,500 for CIFAR-100):
  1. center   = the mean vector of all training images of the class
  2. distance = for each image, the length of (image - center)
  3. median   = the median of these distances in the class
  4. sort the images by |distance - median|, from the smallest
  5. keep the first `quota` images: those whose distance is closest to the median
The simulation set is the union of all classes.
```

![How Moderate picks the images of the class apple](/assets/experiments/015-moderate.png)

> [!CAPTION] Figure 4. Moderate on the CIFAR-100 class "apple": its 432 training images, of which it keeps 45. Top left: every image at its true distance from the class center (the radius), placed by the class's two main directions of variation so that similar images sit close together; the dashed ring is the median distance. Top right: how many images lie at each distance. Below: the mean image, the ten images closest to it, ten of the kept images and the ten farthest. Drawn by `documentation/website/scripts/generate_experiment_015_moderate.py` with the experiment's split and normalization.

The picture shows what "distance" means here: it is about pixels, not about the object. The images closest to the center are dull, grayish photos that look like the blurred mean image. The farthest have extreme backgrounds, pure white or black. The kept ones, at the median distance, are ordinary photos of apples with normal colors and backgrounds. So Moderate leaves out both the washed-out and the extreme images, and keeps the middle of the class.

In numbers: the distances of the apple images run from 25 to 99, with a median of 57, and Moderate keeps the 45 images between 55.8 and 58.8.

The validation part of the simulation set is chosen the same way from the validation images. Moderate uses no randomness, so all three seeds of this experiment scored candidates on the same simulation set; for CCS and EL2N the seed changes the set.
