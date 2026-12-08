"""Cached quasi-identity rescaling matrices for weight re-projection."""

from copy import deepcopy

import numpy as np
import cv2 as cv
import torch
import torch.fx as fx
import torch.nn as nn

import growingnn.core.config as config
from growingnn.utils.fx.node_analysis import NORM_TYPES, WEIGHTED_LAYER_TYPES


class LRUCache:
    """LRU Cache with memory monitoring."""

    def __init__(self, max_size=10, max_memory_mb=100, enable_monitoring=True):
        self.max_size = max_size
        self.max_memory_bytes = max_memory_mb * 1024 * 1024
        self.enable_monitoring = enable_monitoring
        self.cache = {}
        self.current_memory_usage = 0

    def _get_memory_usage(self, array):
        if array is None:
            return 0
        return array.nbytes

    def is_memory_limit_reached(self, memory_usage):
        if len(self.cache) < 0.2 * self.max_size:
            return False
        return (len(self.cache) + 1 >= self.max_size or
                (self.enable_monitoring and self.current_memory_usage + memory_usage >= self.max_memory_bytes))

    def get(self, key):
        if key in self.cache:
            return self.cache[key]
        return None

    def put(self, key, value):
        if key in self.cache:
            return
        if self.is_memory_limit_reached(self._get_memory_usage(value)):
            self.clear()
        self.cache[key] = value
        if self.enable_monitoring:
            self.current_memory_usage += self._get_memory_usage(value)

    def clear(self):
        self.cache.clear()
        self.current_memory_usage = 0


RESHEPERS = LRUCache(
    max_size=config.RESHEPERS_CACHE_MAX_SIZE,
    max_memory_mb=config.RESHEPERS_CACHE_MAX_MEMORY_MB,
    enable_monitoring=config.RESHEPERS_CACHE_ENABLE_MONITORING
)


def eye_stretch(a, b):
    if a == b:
        return np.eye(a)
    A = np.eye(max(a, b))
    return cv.resize(A, (a, b)).T


def get_reshsper(size_from, size_to, *, dtype=None, device=None):
    """Return a rescaling matrix as a torch.Tensor (cached on CPU, then cast)."""
    key = (size_from, size_to)
    cached_value = RESHEPERS.get(key)
    if cached_value is None:
        np_matrix = eye_stretch(size_from, size_to)
        cached_value = torch.from_numpy(np.ascontiguousarray(np_matrix, dtype=config.FLOAT_TYPE))
        RESHEPERS.put(key, cached_value)
    if dtype is not None or device is not None:
        return cached_value.to(dtype=dtype, device=device)
    return cached_value


def clear_reshepers_cache():
    """Clear the RESHEPERS cache to free memory."""
    RESHEPERS.clear()


def fill_with_eye_stretch(weight: torch.Tensor, groups: int = 1) -> None:
    """Fill a layer weight of shape (out, in per group, *kernel) in place with the quasi-identity:
    :func:`get_reshsper` between the input and output channels of each group, at the kernel centre,
    and zeros elsewhere. A linear weight (out, in) gets the stretched identity itself."""
    out_channels, in_per_group = weight.shape[:2]
    out_per_group = out_channels // groups
    matrix = get_reshsper(in_per_group, out_per_group, dtype=weight.dtype, device=weight.device).T
    center = tuple((size - 1) // 2 for size in weight.shape[2:])
    with torch.no_grad():
        weight.zero_()
        for group in range(groups):
            weight[(slice(group * out_per_group, (group + 1) * out_per_group), slice(None), *center)] = matrix


def supports_quasi_identity(module: nn.Module) -> bool:
    """True when :func:`quasi_identity_copy` knows how to initialize *module*: linear layers,
    convolutions, norms, containers of those, and modules without parameters."""
    if isinstance(module, WEIGHTED_LAYER_TYPES + NORM_TYPES):
        return True
    children = list(module.children())
    if children:
        return all(supports_quasi_identity(child) for child in children)
    return not any(True for _ in module.parameters(recurse=True))


def region_supports_quasi_identity(gm: fx.GraphModule, nodes) -> bool:
    """True when every module called by *nodes* supports :func:`quasi_identity_copy`."""
    return all(supports_quasi_identity(gm.get_submodule(str(node.target)))
               for node in nodes if node.op == "call_module")


def quasi_identity_copy(module: nn.Module) -> nn.Module:
    """A copy of *module* that (almost) passes its input through: :func:`fill_with_eye_stretch`
    weights and zero biases for linear layers and convolutions, default values for norms."""
    copied = deepcopy(module)
    _initialize_to_quasi_identity(copied)
    return copied


def _initialize_to_quasi_identity(module: nn.Module) -> None:
    if isinstance(module, WEIGHTED_LAYER_TYPES):
        fill_with_eye_stretch(module.weight, getattr(module, "groups", 1))
        if module.bias is not None:
            with torch.no_grad():
                module.bias.zero_()
    elif isinstance(module, NORM_TYPES):
        module.reset_parameters()  # weight 1, bias 0, and reset running statistics
    elif list(module.children()):
        for child in module.children():
            _initialize_to_quasi_identity(child)
    elif any(True for _ in module.parameters(recurse=True)):
        raise TypeError(f"quasi-identity initialization is unsupported for module {type(module).__name__}")
