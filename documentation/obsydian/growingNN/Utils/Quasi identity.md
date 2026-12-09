File: `growingnn/utils/quaziIdentity.py`. Cached quasi-identity matrices for weight re-projection when layer widths change. Used by [[Layer Factory]].

---

### `eye_stretch(a, b)`

If `a == b`, returns `numpy.eye(a)`. Else builds a max-sized identity, resizes with OpenCV `cv2.resize` to `(a, b)`, transposes. `LinearFactory.create_eye_linear` transposes again to match `nn.Linear` layout `(out_features, in_features)`.

---

### Identity initialization of layers

All quasi-identity initialization goes through this file:

- `fill_with_eye_stretch(weight, groups=1)` fills a weight `(out, in per group, *kernel)` in place: `get_reshsper` between input and output channels of each group, at the kernel centre, zeros elsewhere. A linear weight gets the stretched identity itself. `LinearFactory.create_eye_linear` and `ConvFactory.create_eye_conv` use it.
- `quasi_identity_copy(module)` copies a module so it (almost) passes its input through: `fill_with_eye_stretch` for linear layers and convolutions (any dimension, any groups), zero biases, and `reset_parameters()` for norms. The residual block duplicate uses it for the copied modules, except the last ones before the block's sum, which start at zero so the copy adds nothing.
- `supports_quasi_identity(module)` says whether `quasi_identity_copy` can handle a module.

---

### `RESHEPERS` cache

Class `LRUCache` (lines 10 to 47). Global `RESHEPERS` (lines 50 to 54) reads `RESHEPERS_CACHE_MAX_SIZE`, `RESHEPERS_CACHE_MAX_MEMORY_MB`, `RESHEPERS_CACHE_ENABLE_MONITORING` from [[Config]].

`get_reshsper(size_from, size_to)` returns a cached `numpy` array or builds via `eye_stretch`. Public spelling `reshsper` is intentional in code.

`clear_reshepers_cache()` clears the global cache.

---

### Dependency

Imports `cv2`. OpenCV Python bindings must be installed.

---

### Known limitations

Cache eviction clears the whole cache on memory pressure, not per-key LRU. Typo names (`RESHEPERS`, `get_reshsper`) are public API.
