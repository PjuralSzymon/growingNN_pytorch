# Action amounts (factor finder)

Code: `growingnn/actions/utils/factor_finder.py`, used by `growingnn/actions/registry.py`. Ranges in `growingnn/core/config.py`.

The actions that change how big a layer is offer **one candidate per layer** instead of one per fixed ratio. The size is a value in [0, 1] mapped into a range set per action:

```text
size = low + value * (high - low)
```

so it can never leave the range. Only the size is chosen this way; what each action does with it is unchanged (since 2026-12-01: `AddNeurons` rescales with `resize_layer_output`, `DelNeurons` blends to the ratio, `WidenConv` keeps old weights and zeroes the new ones where they are read, as on `main`).

| Action | Range (config) | Meaning | Default | `main` offered |
| --- | --- | --- | --- | --- |
| `AddNeurons` | `ADD_NEURONS_FACTOR_RANGE` | new width / old width | 1.1 – 2.0 | ×1.1, ×1.5, ×2.0 |
| `WidenConv` | `WIDEN_CONV_FACTOR_RANGE` | new channels / old channels | 2 – 4 | ×2, ×4 |
| `DelNeurons` | `DEL_NEURONS_KEEP_RANGE` | share of neurons kept | 0.1 – 0.9 | 0.1, 0.5, 0.9 |
| `LowRankFactorize` | `LOW_RANK_KEEP_RANGE` | share of the layer's parameters the two new layers keep | 0.25 – 0.75 | (new action) |

The growth and `DelNeurons` defaults are `main`'s smallest and largest ratios, so the search covers the same span with one candidate per layer instead of two or three.

## The value: how much of its width a layer uses

```text
usage  = (directions needed to keep FACTOR_FINDER_ENERGY (99%) of the variance of the
          layer's standardized outputs) / width                                   in [0, 1]
grow   = usage        AddNeurons, WidenConv: a layer that uses all of its width grows the most
shrink = 1 - usage    DelNeurons, LowRankFactorize: a layer that uses little of its width loses the most
```

Standardized means the correlation matrix instead of the covariance: each output counts the same whatever its scale, as after a normalization layer. Outputs that never vary count as unused. Without a measurement (no data, or a model the sample cannot run through) the value is 0.5, the middle of the range.

On the Experiment 013 origin-run checkpoints, usage ranged from 0.19 (the 64-channel `conv1`) to 0.90 (the classifier). Two alternatives bunched between 0.1 and 0.5 on the same layers: the share at 90% energy, and the effective rank (the exponential of the spectrum's entropy) over the width. They would put most layers at one end of every range.

## Measuring is one forward pass

- `sample_inputs`: the first `FACTOR_FINDER_SAMPLES` (512) inputs of `RunningConfig.calibration_loader`, which `train_generations` sets to the training loader; otherwise of the simulation training loader. Cached on the config.
- `measure_layers`: one pass in evaluation mode without gradients, with hooks on every `Linear` and `Conv2d`. A dense layer gives one row per image. A convolution gives `FACTOR_FINDER_POSITIONS` (8) random pixel positions per image, so its statistics have about 4,000 rows instead of a million. Positions come from a fixed seed, so the same network gives the same candidates.
- Per layer: mean and second moment, then the usage from the eigenvalues of the correlation matrix. Only the usage is passed on; every action gets the same `usage` dictionary and does its weight work in `execute`.

A dense layer wider than the sample (more than 512 neurons) cannot show more than 512 directions, so its usage is underestimated. The value only has to pick a point inside a range that is safe anyway.

On the Experiment 013 origin-run checkpoints (592 to 44,034 parameters, RTX 5050 shared with another run), listing all candidates took 11–39 ms, against 3–29 ms on `main` (median of 5 calls).

Tests (`tests/unit/actions/factor_finder_test.py`) check that listing candidates runs the model over the sample exactly once, adds less than 0.25 s on the test network, gives the same candidates twice, and keeps every size inside its range.

## The valid range of a layer

Before the value picks a size, each action cuts its configured range down to what this layer allows (`valid_range(config_range, lowest, highest)` in the factor finder). The value then picks a point in that smaller range:

```text
configured range (2, 4), layer may grow by at most 2.5   ->   valid range (2, 2.5)
size = 2 + value * (2.5 - 2)
```

A layer gets no candidate only when no part of the configured range is allowed.

| Action | Function | Lowest allowed | Highest allowed |
| --- | --- | --- | --- |
| `AddNeurons` | `AddNeurons.valid_factor_range(layer)` | one more neuron | the weight matrix limit (`largest_linear_output`, from `MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE`) |
| `WidenConv` | `WidenConv.valid_factor_range(conv, max_channels)` | one more channel | `max_channels` (256) |
| `DelNeurons` | `DelNeurons.valid_keep_range(layer)` | `MINIMUM_MATRIX_SIZE_FOR_NEURONS_REMOVAL` (5) neurons kept | one neuron removed |
| `LowRankFactorize` | `valid_keep_range(target)` | rank 1 | one parameter fewer than now |

Examples: a 30-neuron layer that uses almost none of its width keeps 5 neurons (configured low end 0.1 would be 3, which is refused). `Linear(4096 → 200)` may grow to 244 neurons at most, so its range is ×1.1 to ×1.22. A 128-channel convolution has the single size 256. Before 2026-12-01 these layers got no candidate when the one chosen size was refused, where `main` still offered another ratio.

`AddNeurons` and `DelNeurons` store a ratio and compute `int(width × ratio)`; `ratio_for_width` returns a ratio (3 decimals where possible) that gives exactly the chosen width. The remaining checks are unchanged: `can_resize_linear_output` and `can_resize_conv_output` still decide whether the new width can be propagated, and `LowRankFactorize` is offered only if it removes at least `LOW_RANK_MIN_MODEL_SAVING` (1%) of the network.

## Flags

`ACTIONS_ENABLE_ADD_NEURONS_11/15/20` and `ACTIONS_ENABLE_DEL_NEURONS_01/05/09` used to select ratios. Any one of the three now enables the action with its single size. Calling `AddNeurons.generate_all_actions(traced, ratio=...)` (or `DelNeurons`, or `WidenConv` with `ratios=...`) still gives `main`'s fixed-ratio candidates.

## History

Until 2026-11-30 the amounts were measured exactly: the largest shrink whose predictions stayed within a KL budget, found by trying cuts, and a growth formula from fullness and gradient pressure that offered no growth to layers with room. On grown networks that took 2.5–3 s per candidate list, against about 0.01 s on `main`, and the list is built at every search node and twice per rollout. The new growth sizing also withheld most growth the search had used. Both were replaced by the range above. Experiment 018's numbers come from the KL rule.
