---
name: pattern-facade
description: Facade design pattern in Python, one simple object or entry point in front of a complex subsystem, answering callers' questions in their own words and hiding which internal classes do the work. Use when writing, reviewing or refactoring code where callers import many internal modules to do one thing, repeat the same multi-step setup, recompute the same expensive analysis, or when designing a library's user-facing API.
---

# Facade

> **Use this pattern as much as possible.** Whenever callers need several internal parts to do
> one thing, give them one front object with methods named after their question.

## What it is

A complex subsystem (many classes, a call order, caches to keep consistent) gets one front object
with a few clear methods. Callers talk only to it; it calls the right internals in the right
order, caches what is expensive, and keeps the cache correct.

## When it fits

- Callers import several internal modules, or repeat the same multi-step setup, to do one thing.
- An expensive analysis is recomputed by every caller, or cached in places that can disagree.
- A library needs a small, stable surface for users while its insides change.

Skip it only when the subsystem is already one small class.

## How it works in Python

1. The facade holds the subsystem's central object.
2. Each public method answers one question in the caller's words and delegates to the internals.
3. Expensive answers are cached; one `invalidate()` clears them after any change.

```python
from dataclasses import dataclass, field


@dataclass
class AnalysedModel:
    """A model plus cached answers about its structure."""

    module: nn.Module
    input_shape: tuple[int, ...]
    _layer_shapes: dict[str, tuple[int, ...]] | None = field(default=None, repr=False)

    def layer_output_shapes(self) -> dict[str, tuple[int, ...]]:
        if self._layer_shapes is None:
            self._layer_shapes = ShapeAnalyser.run(self.module, self.input_shape)
        return self._layer_shapes

    def hidden_layers(self) -> list[str]:
        return GraphQuery.layers_between_input_and_output(self.module)

    def invalidate(self) -> None:  # call after any change to the module
        self._layer_shapes = None
```

For a library, the top-level package is the users' facade: `import mylib as ml`, then
`ml.train(...)`, `ml.Config(...)`, with internals re-exported in `__init__.py`.

## Naming hints

Named after what the caller thinks about, not the machinery: `TracedModel`, `AnalysedModel`,
`Trainer`, `Experiment`, `Session`, `Client`, or `...Service`, `...Api`, `...Manager`. Methods are
the caller's questions: `hidden_modules()`, `layer_output_with_its_readers(...)`, `train(...)`.

## Rules

- Callers use the facade; a new question becomes a new facade method, not a new internal import.
- The facade delegates and caches, with no algorithm of its own; long methods mean the logic
  belongs in the subsystem.
- One place clears caches; every change goes through code that calls it.
- Names follow [[descriptive-names]].
