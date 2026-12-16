"""Unit tests for ``growingnn.utils.fx.position_average``: the average over positions and attention."""

import pytest
import torch
import torch.fx as fx

from growingnn.utils.fx.position_average import (
    average_over_positions,
    is_plain_position_average,
    is_position_average,
)


def _attention_written_out(query, key, values, only_earlier):
    weights = query @ key.transpose(1, 2) / query.shape[-1] ** 0.5
    if only_earlier:
        later = torch.ones(weights.shape[-2:], dtype=torch.bool).triu(1)
        weights = weights.masked_fill(later, float("-inf"))
    return weights.softmax(-1) @ values


@pytest.mark.parametrize("positions", [1, 5, 600])
def test_only_earlier_averages_each_position_with_the_ones_before_it(positions):
    values = torch.randn(2, positions, 3)

    averaged = average_over_positions(values, 2, only_earlier=True)

    for position in range(positions):
        torch.testing.assert_close(averaged[:, position], values[:, : position + 1].mean(1), atol=1e-5, rtol=1e-4)


def test_all_positions_get_the_same_average():
    values = torch.randn(2, 7, 3)

    averaged = average_over_positions(values, 2, only_earlier=False)

    torch.testing.assert_close(averaged, values.mean(1, keepdim=True).expand(2, 7, 3))


def test_an_image_is_averaged_over_height_and_width_for_each_channel():
    values = torch.randn(2, 3, 4, 5)

    averaged = average_over_positions(values, 1, only_earlier=False)

    torch.testing.assert_close(averaged, values.mean((2, 3), keepdim=True).expand(2, 3, 4, 5))


@pytest.mark.parametrize("only_earlier", [False, True])
@pytest.mark.parametrize("features, width", [(6, 3), (8, 2), (16, 4), (5, 9)])
def test_query_and_key_give_attention_with_one_head(features, width, only_earlier):
    values, query, key = torch.randn(2, 7, features), torch.randn(2, 7, width), torch.randn(2, 7, width)

    averaged = average_over_positions(values, 2, only_earlier, query, key)

    torch.testing.assert_close(averaged, _attention_written_out(query, key, values, only_earlier))


@pytest.mark.parametrize("only_earlier", [False, True])
@pytest.mark.parametrize("shape, feature_axis", [((2, 7, 6), 2), ((2, 6, 4, 5), 1)], ids=["sequence", "image"])
def test_a_query_of_zeros_gives_the_plain_average(shape, feature_axis, only_earlier):
    values = torch.randn(shape)

    weighted = average_over_positions(values, feature_axis, only_earlier, torch.zeros(shape), torch.randn(shape))

    torch.testing.assert_close(weighted, average_over_positions(values, feature_axis, only_earlier))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("features, width", [(6, 3), (8, 2), (8, 4)])
def test_attention_over_an_image_does_not_store_every_weight(features, width):
    values, query, key = (torch.randn(16, size, 32, 32, device="cuda", requires_grad=True)
                          for size in (features, width, width))
    all_weights = 16 * 1024 * 1024 * 4  # bytes
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    average_over_positions(values, 1, False, query, key).sum().backward()

    assert torch.cuda.max_memory_allocated() - before < all_weights


def test_node_checks_tell_a_plain_average_from_a_weighted_one():
    graph = fx.Graph()
    x = graph.placeholder("x")
    plain = graph.call_function(average_over_positions, args=(x, 2, True))
    weighted = graph.call_function(average_over_positions, args=(x, 2, True, x, x))

    assert is_position_average(plain) and is_position_average(weighted)
    assert is_plain_position_average(plain) and not is_plain_position_average(weighted)
    assert not is_position_average(x)
