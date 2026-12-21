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
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable

import torch
import torch.fx as fx
import torch.nn.functional as F
from torch.func import functional_call

from growingnn.actions.utils.neuron_copies import NeuronCopies
from growingnn.core import config
from growingnn.training.task import Task
from growingnn.utils.fx.dry_run import evaluation_mode
from growingnn.utils.fx.width_groups import WidthGroup


class BestDifferenceCalculator:
    """Calculates the best difference for a network as it is now, from its answers to a few validation
    examples: *batches* of (model inputs, targets) on the network's device."""

    def __init__(self, batches: list[tuple[torch.Tensor, torch.Tensor]], task: Task):
        self.batches = batches
        self.task = task
        self.answers_are_numbers = batches[0][1].is_floating_point()  # otherwise classes or words

    @classmethod
    def from_validation_data(cls, loader: Iterable, task: Task, device: str | torch.device) -> BestDifferenceCalculator:
        """Keeps the first batches of *loader* that have ADD_NEURONS_TEST_ANSWERS answers together."""
        batches, answers = [], 0
        for inputs, targets in loader:
            batches.append((task.model_inputs(inputs.to(device)), targets.to(device)))
            answers += task.weight(targets)
            if answers >= config.ADD_NEURONS_TEST_ANSWERS:
                break
        return cls(batches, task)

    def best_difference(self, gm: fx.GraphModule, layer_output: WidthGroup, new_size: int, seed: int) -> float:
        """The best difference when *layer_output* of *gm* grows to *new_size* with the copies and changes
        that *seed* gives, at most ADD_NEURONS_LARGEST_DIFFERENCE. *gm* itself stays as it is."""
        new_for_every_old = new_size / layer_output.size - 1
        grown = copy.deepcopy(gm)
        copies = NeuronCopies.add_to(grown, copy.deepcopy(layer_output), new_size, seed)
        loss, change = self._loss_and_change_in_the_small_test(grown, copies.changes)

        strength_of_learning = new_for_every_old * loss / config.ADD_NEURONS_LEARNING_CONSTANT
        # The function goes through the small test: F d^4 = change^2. With d = 0.1 this is the squared Change in percent.
        strength_of_forgetting = change ** 2 / config.ADD_NEURONS_TEST_DIFFERENCE ** 4
        largest = config.ADD_NEURONS_LARGEST_DIFFERENCE
        if strength_of_learning >= 4 * strength_of_forgetting * largest ** 4:
            return largest
        return (strength_of_learning / (4 * strength_of_forgetting)) ** (1 / 4)

    def _loss_and_change_in_the_small_test(self, grown: fx.GraphModule, changes: dict[str, torch.Tensor]) -> tuple[float, float]:
        """The loss of *grown*, whose copies are exact, so it answers as the network did before it grew. And how
        much its answers change, as a part of their size, when the copies differ by ADD_NEURONS_TEST_DIFFERENCE:
        ``|A - B| / max(|A|, |B|)`` with the Frobenius norm of the matrices of all answers before and after."""
        changed_weights = {name: grown.get_parameter(name) + config.ADD_NEURONS_TEST_DIFFERENCE * change for name, change in changes.items()}
        loss = squared_distance = squared_size_before = squared_size_after = 0.0
        answers = 0
        with evaluation_mode(grown):
            for inputs, targets in self.batches:
                outputs, wanted = self.task.answers(grown(inputs), targets)
                changed_outputs, _ = self.task.answers(functional_call(grown, changed_weights, (inputs,)), targets)
                answers += len(outputs)
                loss += self._loss(outputs, wanted)
                before, after = self._matrix_of_answers(outputs), self._matrix_of_answers(changed_outputs)
                squared_distance += (after - before).square().sum().item()
                squared_size_before += before.square().sum().item()
                squared_size_after += after.square().sum().item()
        if squared_distance == 0:
            return loss / answers, 0.0
        return loss / answers, math.sqrt(squared_distance / max(squared_size_before, squared_size_after))

    def _loss(self, outputs: torch.Tensor, targets: torch.Tensor) -> float:
        """The sum over all answers."""
        if self.answers_are_numbers:
            return (outputs - targets).square().mean(1).sum().item()
        return F.cross_entropy(outputs, targets, reduction="sum").item()

    def _matrix_of_answers(self, outputs: torch.Tensor) -> torch.Tensor:
        """One row for every answer. Classes and words are the roots of their probabilities: then the squared
        distance of two answers is half of their Kullback-Leibler divergence, when the change is small."""
        return outputs if self.answers_are_numbers else outputs.softmax(1).sqrt()
