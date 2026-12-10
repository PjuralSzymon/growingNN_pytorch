---
name: pattern-prototype
description: Prototype design pattern in Python, making new objects by copying an existing one and changing the copy, so the original is never touched. Use when writing, reviewing or refactoring code that tries changes on candidates, keeps several versions of an object, needs "the same as this, but...", builds an expensive object many times, or shows bugs like candidates sharing weights, caches or random state.
---

# Prototype

> **Use this pattern as much as possible.** Whenever you try, score or temporarily change an
> object you do not own, change a copy and leave the original untouched.

## What it is

New objects are made by copying an existing object (the prototype) and changing the copy. The
prototype stays exactly as it was: copy, change, measure, then keep or discard.

## When it fits

- Several variants of one object are tried and compared, and one is kept.
- An object is expensive to build from scratch but cheap to copy.
- Code receives an object it does not own and must change it (train it, switch its mode).
- You need snapshots: "the state before this step".

Skip it only when callers just read the object (share it) or it is cheap to rebuild.

## How it works in Python

1. `copy.deepcopy(original)` copies the object and everything it references, so nothing is shared.
2. Change only the copy; the original is unchanged.
3. Parts that must be shared (loaders, loggers, large read-only data) are shared on purpose in
   `__deepcopy__`, with a comment.

```python
import copy


def best_change(model, changes, score):
    best, best_score = None, float("-inf")
    for change in changes:
        candidate = copy.deepcopy(model)  # the prototype stays untouched
        change.execute(candidate)
        if (candidate_score := score(candidate)) > best_score:
            best, best_score = change, candidate_score
    return best


class Experiment:
    def __deepcopy__(self, memo):
        copied = copy.copy(self)  # shallow: shares everything...
        copied.model = copy.deepcopy(self.model, memo)  # ...but owns its model
        return copied  # self.loader stays shared: read-only
```

## What a copy does not carry

- Random-number state is global: copies that must behave the same need an explicit seed
  (`torch.random.fork_rng()` and `torch.manual_seed`).
- Objects rebuilt by hand (`Wrapper(trained_model, input_shape)`) lose fields not passed in: when
  adding a field to a copied class, check both copying and rebuilding keep it.
- Optimizer state, open files and device handles are recreated, not copied.

## Naming hints

`copy.deepcopy(...)`, methods `clone`, `copy`, `fork`, `snapshot`, `with_<change>`,
`dataclasses.replace(...)`; variables `candidate`, `trial`, `copy_of_...`.

## Rules

- Copy before changing anything you do not own, including mode switches like `model.train()`.
- Never keep a reference into the original inside the copy; copy once per candidate.
- No "undo" on the original instead of copying.
