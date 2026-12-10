---
name: pattern-factory-method
description: Factory Method design pattern in Python, one place that decides which concrete object to create and sets it up, so callers ask for a ready object instead of constructing and configuring it themselves. Use when writing, reviewing or refactoring code that constructs objects with setup steps after the constructor, builds objects from a name, enum or config value, repeats the same construction in several places, or has an if/elif deciding which class to instantiate.
---

# Factory Method

> **Use this pattern as much as possible.** Whenever creating an object takes more than a plain
> constructor call, or the class depends on a value, put the creation in a factory.

## What it is

A function or method whose job is to create objects. The caller says what it needs ("a linear
layer, starting as identity") and gets a finished object. The factory knows the class and every
setup step; the caller knows neither.

## When it fits

- Creation needs setup after the constructor, or the same construction appears in several places.
- The class depends on a run-time value: a config name, an enum, an input's shape or type.

Skip it only for a plain constructor call in one place. For several products that must match,
use [[pattern-abstract-factory]].

## How it works in Python

A factory class (or module) with one `create_...` per product, returning finished objects; choosing
by value uses a lookup table and an unknown value raises `ValueError`. It also builds
[[pattern-strategy]] objects from config names.

```python
from enum import Enum

import torch.nn as nn

Initialization = Enum("Initialization", "ZERO IDENTITY")

class LinearLayerFactory:
    @staticmethod
    def create(in_features: int, out_features: int, initialization: Initialization) -> nn.Linear:
        builders = {Initialization.ZERO: LinearLayerFactory.create_zero,
                    Initialization.IDENTITY: LinearLayerFactory.create_identity}
        if initialization not in builders:
            raise ValueError(f"no linear layer for initialization {initialization}")
        return builders[initialization](in_features, out_features)

    @staticmethod
    def create_zero(in_features: int, out_features: int) -> nn.Linear:
        layer = nn.Linear(in_features, out_features)
        nn.init.zeros_(layer.weight), nn.init.zeros_(layer.bias)
        return layer

    @staticmethod
    def create_identity(in_features: int, out_features: int) -> nn.Linear:
        layer = LinearLayerFactory.create_zero(in_features, out_features)
        nn.init.eye_(layer.weight)
        return layer
```

## Naming hints

`...Factory` (`LayerFactory`, `LinearFactory`, `OptimizerFactory`), functions `create_<product>`,
`build_<product>`, `make_<product>`, class methods `from_config` / `from_name`. Product methods say
the product and its setup: `create_identity_linear`, `create_zero_conv`. New construction code
goes into the existing factory.

## Rules

- Factories hold no state; everything they need is an argument. New variants are new table entries or `create_...` methods, never branches at call sites.
  Names follow [[descriptive-names]].
