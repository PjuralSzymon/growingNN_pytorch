"""How different the copies of a neuron should be when ``AddNeurons`` copies neurons.

Exact copies change nothing, but they also learn nothing new: equal copies get equal gradients. So every
copy gets a random change, *difference* times as long as the weights of its neuron. A bigger difference
lets the network learn more from its new neurons, but it also forgets more of what it knows. Both follow
a simple function of the difference d (report 022):

    learning(d)   = L ln(d / start)    with L = n loss / (ADD_NEURONS_LEARNING_CONSTANT N)
    forgetting(d) = F d^4              with F = Change^2

N old neurons get n new ones, and the Change says by how many percent the answers of the network change
in a small test, in which the copies differ by 0.1. Learning minus forgetting is largest at

    d = (L / (4 F)) ^ (1 / 4) = (n loss / (600 N Change^2)) ^ (1 / 4)

``best_difference`` is this formula. The loss is the one the training measured last, before the search
started: every candidate of a search starts from that network. Only the Change is measured here, for
every candidate, because it depends on the copies of that candidate (``best_difference_for``).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable

import torch
import torch.fx as fx

from growingnn.core import config
from growingnn.core.config import RunningConfig
from growingnn.training.task import NEXT_TOKEN_IGNORE_INDEX, Task
from growingnn.utils.fx.dry_run import evaluation_mode
from growingnn.utils.fx.layer_output_resize import copy_features_of_layer_output
from growingnn.utils.fx.width_groups import WidthGroup


def best_difference(new_neurons: int, old_neurons: int, loss: float, change: float) -> float:
    """The formula of report 022, at most ADD_NEURONS_LARGEST_DIFFERENCE. *change* is a part of the size of the
    answers (0.01 for 1%), measured with copies that differ by ADD_NEURONS_TEST_DIFFERENCE. When the answers do
    not change at all, nothing can be forgotten and the largest difference is taken. A *loss* that is not a
    number, after a training that failed, gives ADD_NEURONS_DIFFERENCE_WITHOUT_DATA."""
    if not math.isfinite(loss):
        return config.ADD_NEURONS_DIFFERENCE_WITHOUT_DATA
    strength_of_learning = new_neurons * loss / (config.ADD_NEURONS_LEARNING_CONSTANT * old_neurons)
    # The function goes through the small test: F d^4 = change^2. With d = 0.1 this is the squared Change in percent.
    strength_of_forgetting = change ** 2 / config.ADD_NEURONS_TEST_DIFFERENCE ** 4
    largest = config.ADD_NEURONS_LARGEST_DIFFERENCE
    if strength_of_learning >= 4 * strength_of_forgetting * largest ** 4:
        return largest
    return (strength_of_learning / (4 * strength_of_forgetting)) ** (1 / 4)


def best_difference_for(gm: fx.GraphModule, layer_output: WidthGroup, new_size: int, seed: int,
                        running_config: RunningConfig | None) -> float:
    """The best difference when *layer_output* of *gm* grows to *new_size* with the copies and changes that
    *seed* gives. The loss is the one the training measured (``loss_before_search`` of *running_config*). Only
    the Change is measured here, on ``examples_to_measure_change``. Without them, ADD_NEURONS_DIFFERENCE_WITHOUT_DATA.
    *gm* itself stays as it is."""
    if running_config is None or running_config.loss_before_search is None or running_config.examples_to_measure_change is None:
        return config.ADD_NEURONS_DIFFERENCE_WITHOUT_DATA
    exact, different = (network_with_copies(gm, layer_output, new_size, difference, seed)
                        for difference in (0.0, config.ADD_NEURONS_TEST_DIFFERENCE))
    change = change_of_the_answers(exact, different, running_config.examples_to_measure_change)
    return best_difference(new_size - layer_output.size, layer_output.size, running_config.loss_before_search, change)


def network_with_copies(gm: fx.GraphModule, layer_output: WidthGroup, new_size: int, difference: float, seed: int) -> fx.GraphModule:
    """A copy of *gm* whose *layer_output* grew to *new_size* with copies that differ by *difference*."""
    grown = copy.deepcopy(gm)
    copy_features_of_layer_output(grown, copy.deepcopy(layer_output), new_size, difference, seed)
    return grown


def change_of_the_answers(exact: fx.GraphModule, different: fx.GraphModule, examples: tuple[torch.Tensor, torch.Tensor]) -> float:
    """By which part the answers to *examples* (model inputs and targets) change from the network *exact* to the network
    *different*: ``|A - B| / max(|A|, |B|)``, with the Frobenius norm of the matrices of all their answers (A and B).
    *exact* has exact copies, so A are the answers of the network before it grew."""
    inputs, targets = examples
    with evaluation_mode(exact), evaluation_mode(different):
        before, after = (matrix_of_answers(network(inputs), targets) for network in (exact, different))
    size = max(before.norm(), after.norm()).item()
    return (after - before).norm().item() / size if size > 0 else 0.0


def matrix_of_answers(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """One row for every answer; the padded positions of a text are none. Classes and words are the roots of
    their probabilities: then the squared distance of two answers is half of their Kullback-Leibler divergence,
    when the change is small."""
    rows = outputs.reshape(-1, outputs.shape[-1])
    if targets.is_floating_point():
        return rows
    padded = targets.reshape(-1) == NEXT_TOKEN_IGNORE_INDEX
    if padded.any():
        rows = rows[~padded]
    return rows.softmax(1).sqrt()


def choose_examples_to_measure_change(loader: Iterable, task: Task, device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The first examples of the first batch of *loader*, as many as give ADD_NEURONS_TEST_ANSWERS answers (one text
    has many), as model inputs and targets on *device*. The targets only say what kind of answers these are and
    which of them are padding: no loss is calculated with them."""
    inputs, targets = next(iter(loader))
    answers_of_an_example = max(task.weight(targets) / len(targets), 1e-9)
    kept = max(1, math.ceil(config.ADD_NEURONS_TEST_ANSWERS / answers_of_an_example))
    return task.model_inputs(inputs[:kept].to(device)), targets[:kept].to(device)
