[[Actions]]

This page is about `growingnn/actions/add_neurons.py` and the class `AddNeurons`.

It gives one hidden dense layer more neurons, together with every layer that reads them. The new neurons are copies of old ones that differ a little from them. How much they differ is calculated for every layer. Uses `copy_features_of_layer_output` in `growingnn/utils/fx/layer_output_resize.py`, which makes the copies, and `best_difference_for` in `growingnn/actions/utils/best_difference.py`, which says how much they differ.

---

## Exclusion cases

A layer from `traced.resizable_layer_weights()` is skipped when

1. it is not a hidden layer (`traced.hidden_layers()`), so it reads the input of the network or gives its output
2. its weight is not a matrix (`acts_as_dense_layer`); convolutions grow through `WidenConv`
3. the number of neurons stays the same after rounding, or cannot change (`can_resize_layer_output`)
4. the new weight matrix would be larger than `MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE` (`fits_linear_matrix_size_limit`)

---

## Generating actions

`AddNeurons.generate_all_actions(traced, ratio, running_config)` emits `AddNeurons([layer_id, ratio, difference, seed])` for every layer that is left. The action holds everything it needs, so executing it again on the same network gives the same weights.

The trainer puts what the formula needs from the training into the run's configuration: the first 100 validation examples (`examples_to_measure_change`) at the start, and the validation loss of the last epoch (`loss_before_search`) after every generation. These are two separate things: on the examples only the Change is measured, not the loss. Without the two (for example in `gnn.list_candidate_actions`) every action gets the same difference, `ADD_NEURONS_DIFFERENCE_WITHOUT_DATA`.

---

## Executing actions

1. **Exact copies.** Every neuron gets the same number of copies. When that does not come out even, as with ratio 1.5, random neurons get one more. A copy has the weights of its neuron, and the next layer reads every copy with an equal part of the old weight. So the answers of the network stay the same. There are two exceptions: a norm over all neurons changes a little when only some of them are copied, and in an attention whose queries and keys grow together the scores get larger.
2. **A difference.** Equal copies get equal gradients and would stay equal forever. So every copy gets a random change, `difference` times as long as the weights of its neuron. The changes of the copies of one neuron add up to zero, so they almost cancel out where the copies are read.

---

## The best difference

With a bigger difference the network learns more from its new neurons, but it also forgets more of what it knows. [Experiment 022](/experiments/experiment-022-learn-more-and-forget-less) derives the difference where learning minus forgetting is largest:

$$d_{\text{best}} = \left(\frac{n \cdot \text{loss}}{600 \cdot N \cdot \text{Change}^{\,2}}\right)^{1/4}$$

- $N$ is the number of neurons that the layer has, and $n$ is the number of new ones.
- The loss is the validation loss that the training measured after its last epoch, before the search. Every candidate of a search gets this loss, also one that comes after another action.
- The Change comes from a small test on a copy of the network: by how many percent do its answers to the first 100 validation examples change with a difference of 0.1? This is the only part that runs the network. (For a text the first examples that give 100 answers.)
- 600 is the same for every network. It is 4 times `ADD_NEURONS_LEARNING_CONSTANT`.

A difference is never bigger than `ADD_NEURONS_LARGEST_DIFFERENCE`. A layer gets this one when the answers do not change at all in the small test. This happens in a layer without an activation, where the changes of two copies cancel out completely, and in a dead network, which gives the same answer for every example.

All settings are in `growingnn/core/config.py` and start with `ADD_NEURONS_`.

---

## Comparison with the original growingNN paper

Chapter DOI 10.1007/978-3-031-63749-0_25 includes width changes as architecture moves. Add neurons is the grow counterpart to delete neurons; layer-level grow remains in sequential and residual add actions.

---

## Known limitations

- The formula takes the whole loss. When almost nothing of it can still be learned, the difference is too big.
- When the network gives numbers, the loss depends on their unit, and so does the difference. The targets should not be far from 1.
- Large grow hits `MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE` in `growingnn/core/config.py`.
