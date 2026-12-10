---
name: pattern-strategy
description: Strategy design pattern in Python, a family of interchangeable algorithms behind one interface, chosen by which object is passed in instead of by if/elif. Use when writing, reviewing or refactoring code that has, or will have, several ways to do the same step (if/elif or match on a mode, enum, string or type; a flag that switches behaviour; a growing list of variants).
---

# Strategy

> **Use this pattern as much as possible.** Whenever one step can be done in more than one way,
> write each way as its own strategy class instead of branching on a mode.

## What it is

A family of algorithms that do the same job differently. Each is its own class with the same
interface; the caller holds "some object of that interface" and calls it. Which algorithm runs
depends on the object passed in, not on an `if/elif` in the caller.

## When it fits

- A step can be done in two or more ways, chosen once (config, user, data kind) and used often.
- Code switches on a mode, enum, string or flag, or each new variant edits an existing function.

Skip it only when there is truly one way, or the variants differ by a single number (a parameter).

## How it works in Python

An ABC (or `typing.Protocol`) names the job with one method; one subclass per variant, settings
in `__init__`; the caller receives an instance and only calls the interface method:

```python
import itertools
from abc import ABC, abstractmethod


class StoppingRule(ABC):
    @abstractmethod
    def should_stop(self, epoch: int, metrics: dict[str, float]) -> bool: ...


class StopAtAccuracy(StoppingRule):
    def __init__(self, target: float):
        self.target = target
    def should_stop(self, epoch, metrics):
        return metrics["val_accuracy"] >= self.target


class StopAfterEpochs(StoppingRule):
    def __init__(self, epochs: int):
        self.epochs = epochs
    def should_stop(self, epoch, metrics):
        return epoch + 1 >= self.epochs


def train(model, data, stopping_rule: StoppingRule):  # no if/elif on the kind of rule
    for epoch in itertools.count():
        if stopping_rule.should_stop(epoch, train_one_epoch(model, data)):
            return
```

## Naming hints

`...Schedule`, `...Scheduler`, `...Policy`, `...Rule`, `...Stopper`, `...Selector`, `...Score`,
`...Sampler`, `...Algorithm`, `...Task`; the variant says how it differs (`StopAtAccuracy`).
Classes with these endings and one shared method are a family: add new variants next to them.

## Rules

- One main public method per family. The caller never uses `isinstance` or reads a `mode` field.
- Settings in the constructor; the strategy is passed in, not built inside the caller (a
  [[pattern-factory-method]] may build it from a name).
- A new variant is a new class, never a new branch. Names follow [[descriptive-names]].
