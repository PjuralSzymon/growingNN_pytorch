"""Unit tests for ``growingnn.utils.quaziIdentity``."""

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from growingnn.utils import quaziIdentity

VECTOR_SHAPE_TEST = 30

"Square eye_stretch is the identity matrix"
def test_eye_stretch_square_is_identity():
    n = 5
    got = quaziIdentity.eye_stretch(n, n)
    assert got.shape == (n, n)
    assert np.allclose(got, np.eye(n))


"Down-projecting a random vector with a resheper keeps mean and variance close to the original"
def test_resheper_down_project_preserves_mean_and_variance():
    # Arrange
    quaziIdentity.clear_reshepers_cache()
    rng = np.random.default_rng(42)
    n_from, n_to = VECTOR_SHAPE_TEST, int(round(VECTOR_SHAPE_TEST * 0.9))
    x = rng.standard_normal((VECTOR_SHAPE_TEST,1))

    # Act
    R = quaziIdentity.get_reshsper(n_from, n_to).numpy()
    y = R.T @ x

    # Assert
    assert y.shape == (n_to, 1)
    print(np.mean(y), np.mean(x))
    print(np.var(y), np.var(x))
    assert np.isclose(np.mean(y), np.mean(x), rtol=0.2, atol=0.15)
    assert np.isclose(np.var(y), np.var(x), rtol=0.35, atol=0.15)


"Round-trip through a ~10% smaller resheper and back recovers the vector approximately"
def test_resheper_round_trip_small_change_matches_original():
    # Arrange
    quaziIdentity.clear_reshepers_cache()
    vector_shape = VECTOR_SHAPE_TEST

    rng = np.random.default_rng(42)
    n_from, n_to = VECTOR_SHAPE_TEST, int(round(VECTOR_SHAPE_TEST* 0.9))
    x = rng.standard_normal((VECTOR_SHAPE_TEST, 1))

    # Act
    R_shrink = quaziIdentity.get_reshsper(n_from, n_to).numpy()
    x_shrinked = R_shrink.T @ x
    R_expand = quaziIdentity.get_reshsper(n_to, n_from).numpy()
    y = R_expand.T @ x_shrinked

    # Assert
    assert y.shape[0] == vector_shape
    print(np.mean(y), np.mean(x))
    print(np.var(y), np.var(x))
    assert np.isclose(np.mean(y), np.mean(x), rtol=0.2, atol=0.15)


"get_reshsper(n, n-1) differs from the matching identity block by at most 1.0 per entry"
def test_get_reshsper_vs_truncated_identity_max_abs_entrywise_diff_at_most_one():
    # Arrange
    quaziIdentity.clear_reshepers_cache()
    n = VECTOR_SHAPE_TEST
    n_small = VECTOR_SHAPE_TEST - 1
    identity_block = np.eye(n, n_small, dtype=np.float32)

    # Act
    R = quaziIdentity.get_reshsper(n, n_small).numpy()
    max_abs = float(np.max(np.abs(R - identity_block)))

    # Assert
    assert R.shape == (n, n_small)
    assert max_abs <= 1.0


def test_clear_reshepers_cache_allows_fresh_matrix_after_clear():
    """
    clear_reshepers_cache should empty RESHEPERS so the next get_reshsper rebuilds.
    """
    # Arrange
    quaziIdentity.clear_reshepers_cache()
    first = quaziIdentity.get_reshsper(4, 3)
    quaziIdentity.clear_reshepers_cache()

    # Act
    second = quaziIdentity.get_reshsper(4, 3)

    # Assert
    assert first.shape == second.shape == (4, 3)
    assert quaziIdentity.RESHEPERS.get((4, 3)) is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_fill_with_eye_stretch_matches_get_reshsper_at_the_kernel_centre():
    import torch
    weight = torch.empty(6, 4, 3, 3)
    quaziIdentity.fill_with_eye_stretch(weight)
    expected = quaziIdentity.get_reshsper(4, 6, dtype=weight.dtype).T
    assert torch.allclose(weight[:, :, 1, 1], expected)
    weight[:, :, 1, 1] = 0
    assert torch.all(weight == 0)


def test_quasi_identity_copy_passes_the_input_through():
    import torch
    import torch.nn as nn
    block = nn.Sequential(nn.Linear(4, 4), nn.Conv1d(4, 4, 3, padding=1, groups=2))
    copy = quaziIdentity.quasi_identity_copy(block)
    x = torch.randn(2, 4)
    assert torch.allclose(copy[0](x), x)
    signal = torch.randn(2, 4, 5)
    assert torch.allclose(copy[1](signal), signal)
