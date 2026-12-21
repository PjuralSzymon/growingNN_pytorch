"""How different the copies of a neuron should be when ``AddNeurons`` copies neurons.

Exact copies change nothing, but they also learn nothing new: equal copies get equal gradients. So every
copy gets a random change, *difference* times as long as the weights of its neuron. A bigger difference
lets the network learn more from its new neurons, but it also forgets more of what it knows. Both follow
a simple function of the difference d (report 021):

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
from torch.func import functional_call

from growingnn.actions.utils.neuron_copies import NeuronCopies
from growingnn.core import config
from growingnn.core.config import RunningConfig
from growingnn.training.task import ClassificationTask, Task
from growingnn.utils.fx.dry_run import evaluation_mode
from growingnn.utils.fx.width_groups import WidthGroup


def best_difference(new_neurons: int, old_neurons: int, loss: float, change: float) -> float:
    """The formula of report 021, at most ADD_NEURONS_LARGEST_DIFFERENCE. *change* is a part of the size of the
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
    *seed* gives. The loss and the test examples come from the training (``loss_before_search`` and
    ``small_test_examples`` of *running_config*); without them, ADD_NEURONS_DIFFERENCE_WITHOUT_DATA. *gm*
    itself stays as it is."""
    if running_config is None or running_config.loss_before_search is None or not running_config.small_test_examples:
        return config.ADD_NEURONS_DIFFERENCE_WITHOUT_DATA
    grown = copy.deepcopy(gm)
    copies = NeuronCopies.add_to(grown, copy.deepcopy(layer_output), new_size, seed)
    change = change_of_the_answers(grown, copies.changes, running_config.small_test_examples, running_config.task or ClassificationTask())
    return best_difference(new_size - layer_output.size, layer_output.size, running_config.loss_before_search, change)


def change_of_the_answers(grown: fx.GraphModule, changes: dict[str, torch.Tensor], examples: list[tuple[torch.Tensor, torch.Tensor]],
                          task: Task) -> float:
    """By which part the answers of *grown* to *examples* change when its copies differ by ADD_NEURONS_TEST_DIFFERENCE:
    ``|A - B| / max(|A|, |B|)``, with the Frobenius norm of the matrices of all answers before (A) and after (B).
    *grown* has exact copies, so A are the answers of the network before it grew. Only the sums of squares are
    kept, because a matrix of words can be large."""
    changed_weights = {name: grown.get_parameter(name) + config.ADD_NEURONS_TEST_DIFFERENCE * change for name, change in changes.items()}
    squared_distance = squared_size_before = squared_size_after = 0.0
    with evaluation_mode(grown):
        for inputs, targets in examples:
            before = matrix_of_answers(grown(inputs), targets, task)
            after = matrix_of_answers(functional_call(grown, changed_weights, (inputs,)), targets, task)
            squared_distance += (after - before).square().sum().item()
            squared_size_before += before.square().sum().item()
            squared_size_after += after.square().sum().item()
    if squared_distance == 0:
        return 0.0
    return math.sqrt(squared_distance / max(squared_size_before, squared_size_after))


def matrix_of_answers(outputs: torch.Tensor, targets: torch.Tensor, task: Task) -> torch.Tensor:
    """One row for every answer; the padded positions of a text are none. Classes and words are the roots of
    their probabilities: then the squared distance of two answers is half of their Kullback-Leibler divergence,
    when the change is small."""
    rows, _ = task.answers(outputs, targets)
    return rows if targets.is_floating_point() else rows.softmax(1).sqrt()


def small_test_examples(loader: Iterable, task: Task, device: str | torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The first batches of *loader* that have ADD_NEURONS_TEST_ANSWERS answers together, as model inputs and
    targets on *device*."""
    batches, answers = [], 0
    for inputs, targets in loader:
        batches.append((task.model_inputs(inputs.to(device)), targets.to(device)))
        answers += task.weight(targets)
        if answers >= config.ADD_NEURONS_TEST_ANSWERS:
            break
    return batches
