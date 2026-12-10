---
name: pattern-command
description: Command design pattern in Python, a request turned into a self-contained object that holds all its inputs and can be created now and executed later, stored, listed, compared, logged or replayed. Use when writing, reviewing or refactoring code that builds lists of possible operations, queues or schedules work, needs to replay or log what was done, or passes "something to do" between parts of the program.
---

# Command

> **Use this pattern as much as possible.** Whenever an operation is decided in one place and
> carried out in another, or must be listed, logged or replayed, make it a command object.

## What it is

A request becomes an object that holds every input it needs and has one method that carries it
out. It can be created now and executed later, kept in a list or tree, printed, compared, saved,
or executed again on another target with the same effect.

## When it fits

- Code first lists *what could be done* and later *does* some of it (search, planning, menus).
- Work is queued, scheduled, retried, or applied to several copies ([[pattern-prototype]]).
- You need a record of what was done, to replay, report or compare.

Skip it only when an operation is called once, right where it is decided.

## How it works in Python

1. A base class with `execute(target)`, often plus a static method listing all valid commands.
2. The constructor stores inputs as plain data (names, numbers, a seed), never the target.
3. `execute` changes only the target it receives; `__repr__` shows class and inputs.

```python
import random
from dataclasses import dataclass


@dataclass(frozen=True)  # printable, comparable, immutable
class ScaleLayerOutput:
    """Make *layer_name*'s output *ratio* times wider."""

    layer_name: str
    ratio: float
    seed: int

    def execute(self, model) -> None:
        with seeded_random(self.seed):  # same inputs, same result, on any copy
            widen_output(model, self.layer_name, self.ratio)

    @staticmethod
    def all_for(model, ratio: float) -> list["ScaleLayerOutput"]:
        return [ScaleLayerOutput(name, ratio, random.randrange(2**32))
                for name in resizable_layers(model)]


candidates = ScaleLayerOutput.all_for(model, ratio=1.5)  # decide now
max(candidates, key=lambda c: score_on_a_copy(model, c)).execute(model)  # execute later
```

## Naming hints

A verb and its object (`AddNeurons`, `DeleteLayer`, `SendReport`), or `...Command`, `...Action`,
`...Operation`, `...Job`, `...Step`, `...Move`, `...Mutation`. A class with stored inputs and one
`execute` / `run` / `apply` / `__call__` is already a command.

## Rules

- All state in plain fields; never a reference to the target or its parts.
- Deterministic: randomness takes a seed stored in the command.
- No global state read in `execute` that can change between creating and executing.
- Creating is cheap: heavy work (building weights, loading data) waits for `execute`.
- Names follow [[descriptive-names]].
