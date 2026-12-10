---
name: pattern-abstract-factory
description: Abstract Factory design pattern in Python, one factory object per family of related objects that must match each other, so callers create a whole matching set without naming concrete classes. Use when writing, reviewing or refactoring code that creates several objects that must fit together (a layer with its normalization and dropout, a model with its optimizer, reader and writer for one format), branches on a kind (tensor rank, dtype, backend, format) before creating each of them, or adds support for a new kind.
---

# Abstract Factory

> **Use this pattern as much as possible.** Whenever several created objects must match each
> other, get them all from one family object instead of testing the kind before each creation.

## What it is

Objects that come in families: members of one family work together, members of different families
do not. One factory object per family creates every member. The caller picks the family once and
asks it for each product, so products always match and the caller never names a concrete class.
Example: an image family makes `Conv2d`, `BatchNorm2d` and `Dropout2d`, never `LayerNorm`.

## When it fits

- Two or more objects are created together and must be compatible.
- The same "which kind is this?" test (rank, dtype, backend, format) precedes several creations.

Skip it only when there is one product (use [[pattern-factory-method]]) or one family.

## How it works in Python

An ABC lists one `create_...` per product, one class per family, one chooser picks the family:

```python
from abc import ABC, abstractmethod

import torch.nn as nn


class LayerFamily(ABC):
    @abstractmethod
    def create_layer(self, in_size: int, out_size: int) -> nn.Module: ...
    @abstractmethod
    def create_normalization(self, size: int) -> nn.Module: ...
    @abstractmethod
    def create_dropout(self, p: float) -> nn.Module: ...


class ImageLayerFamily(LayerFamily):
    def create_layer(self, in_size, out_size):
        return nn.Conv2d(in_size, out_size, 3, padding=1)
    def create_normalization(self, size):
        return nn.BatchNorm2d(size)
    def create_dropout(self, p):
        return nn.Dropout2d(p)

def layer_family_for_activation_shape(shape: tuple[int, ...]) -> LayerFamily:
    return {2: FlatFeatureLayerFamily(), 4: ImageLayerFamily()}[len(shape)]  # KeyError: no family


family = layer_family_for_activation_shape(activation.shape)
block = nn.Sequential(family.create_layer(c, c), family.create_normalization(c), family.create_dropout(0.1))
```

## Naming hints

`...Family`, `...Kit`, `...Backend`, `...Factory` with several `create_...` methods
(`LayerFamily`, `StorageBackend`); the chooser is named after what it reads
(`layer_family_for_activation_shape`, `backend_for_device`).

## Rules

- Choose the family once; callers never test the kind themselves.
- Every family implements every product, or raises `NotImplementedError` naming family and product.
- A new kind = one family class + one chooser entry. Never mix products of two families.
