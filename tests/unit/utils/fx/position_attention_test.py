"""Unit tests for ``growingnn.utils.fx.position_attention``: attention with one head and rotary positions."""

import pytest
import torch
import torch.fx as fx

from growingnn.utils.fx.position_attention import (
    ROTARY_BASE,
    attention_over_positions,
    is_attention_over_positions,
    rotated_by_position,
)


def _attention_written_out(query, key, values, only_earlier):
    weights = rotated_by_position(query) @ rotated_by_position(key).transpose(1, 2) / query.shape[-1] ** 0.5
    if only_earlier:
        later = torch.ones(weights.shape[-2:], dtype=torch.bool).triu(1)
        weights = weights.masked_fill(later, float("-inf"))
    return weights.softmax(-1) @ values


def test_rotation_turns_each_pair_by_its_own_angle():
    vectors = torch.randn(2, 6, 4)

    turned = rotated_by_position(vectors)

    for position in range(6):
        for pair, speed in enumerate((1.0, ROTARY_BASE ** -0.5)):
            angle = torch.tensor(position * speed)
            first, second = vectors[:, position, 2 * pair], vectors[:, position, 2 * pair + 1]
            torch.testing.assert_close(turned[:, position, 2 * pair], first * angle.cos() - second * angle.sin())
            torch.testing.assert_close(turned[:, position, 2 * pair + 1], first * angle.sin() + second * angle.cos())


def test_rotation_keeps_the_length_and_leaves_a_feature_without_a_partner():
    vectors = torch.randn(2, 9, 7)

    turned = rotated_by_position(vectors)

    torch.testing.assert_close(turned.norm(dim=-1), vectors.norm(dim=-1))
    torch.testing.assert_close(turned[..., 6], vectors[..., 6])
    assert turned.shape == vectors.shape


def test_product_of_a_query_and_a_key_depends_only_on_how_far_apart_they_are():
    query, key = torch.randn(1, 1, 6).expand(1, 9, 6), torch.randn(1, 1, 6).expand(1, 9, 6)

    products = rotated_by_position(query) @ rotated_by_position(key).transpose(1, 2)

    torch.testing.assert_close(products[0, 3, 1], products[0, 7, 5])
    torch.testing.assert_close(products[0, 2, 2], products[0, 8, 8])
    assert not torch.isclose(products[0, 3, 1], products[0, 3, 2])


@pytest.mark.parametrize("only_earlier", [False, True])
@pytest.mark.parametrize("features, width", [(6, 3), (8, 2), (16, 4), (5, 9), (4, 16)])
def test_attention_with_one_head(features, width, only_earlier):
    values, query, key = torch.randn(2, 7, features), torch.randn(2, 7, width), torch.randn(2, 7, width)

    averaged = attention_over_positions(values, query, key, only_earlier, width)

    torch.testing.assert_close(averaged, _attention_written_out(query, key, values, only_earlier), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("positions", [1, 5, 600])
def test_a_query_of_zeros_averages_each_position_with_the_ones_before_it(positions):
    values = torch.randn(2, positions, 3)

    averaged = attention_over_positions(values, torch.zeros(2, positions, 4), torch.randn(2, positions, 4), True, 4)

    for position in range(positions):
        torch.testing.assert_close(averaged[:, position], values[:, : position + 1].mean(1), atol=1e-5, rtol=1e-4)


def test_a_query_of_zeros_gives_all_positions_the_same_average():
    values = torch.randn(2, 7, 3)

    averaged = attention_over_positions(values, torch.zeros(2, 7, 4), torch.randn(2, 7, 4), False, 4)

    torch.testing.assert_close(averaged, values.mean(1, keepdim=True).expand(2, 7, 3), atol=1e-6, rtol=1e-5)


def test_only_earlier_never_reads_a_later_position():
    values, query, key = torch.randn(2, 7, 6), torch.randn(2, 7, 4), torch.randn(2, 7, 4)
    changed = [tensor.clone() for tensor in (values, query, key)]
    for tensor in changed:
        tensor[:, 4:] += 1.0

    difference = attention_over_positions(*changed, True, 4) - attention_over_positions(values, query, key, True, 4)

    assert (difference[:, :4] == 0).all()
    assert (difference[:, 4:].abs().amax(dim=(0, 2)) > 0).all()


@pytest.mark.parametrize("query_width, key_width", [(5, 4), (4, 5), (5, 5)])
def test_a_query_or_a_key_of_another_width_than_the_head_is_an_error(query_width, key_width):
    values, query, key = torch.randn(2, 7, 6), torch.randn(2, 7, query_width), torch.randn(2, 7, key_width)

    with pytest.raises(ValueError, match="width 4"):
        attention_over_positions(values, query, key, True, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("features, width", [(6, 3), (8, 2), (8, 4)])
def test_attention_does_not_store_every_weight(features, width):
    values, query, key = (torch.randn(16, 1024, size, device="cuda", requires_grad=True)
                          for size in (features, width, width))
    all_weights = 16 * 1024 * 1024 * 4  # bytes
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    attention_over_positions(values, query, key, False, width).sum().backward()

    assert torch.cuda.max_memory_allocated() - before < all_weights


def test_node_check_finds_the_attention():
    graph = fx.Graph()
    x = graph.placeholder("x")
    attention = graph.call_function(attention_over_positions, args=(x, x, x, True, 4))

    assert is_attention_over_positions(attention)
    assert not is_attention_over_positions(x)
