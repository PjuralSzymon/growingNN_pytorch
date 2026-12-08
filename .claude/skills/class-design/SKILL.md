---
name: class-design
description: How to design classes in Python, an abstract base class with derived classes, functions with the same purpose grouped in one class, a clear hierarchy instead of loose helper functions, and when two loose functions are better left alone. Use when writing, reviewing or refactoring code that adds functions or classes, has many helper functions in one module, repeats the same kind of logic in several places, or branches on a type or mode.
---

# Class design

> **Use classes as much as possible, with a good hierarchy.** Whenever functions share a purpose,
> put them in one class; whenever several classes do the same job in different ways, give them an
> abstract base class and derive them from it.

## Rules

1. **Group by purpose.** Functions that serve the same purpose, read or edit the same object, or
   are always used together belong in one class named after that purpose.
2. **Abstract base, derived classes.** When there are several ways to do the same job, write an
   abstract base class (`abc.ABC`) that names the job and holds what all ways share, and one
   derived class per way. Callers depend on the base class, never on a concrete one.
3. **Common code goes up.** Logic repeated in derived classes moves into the base class; derived
   classes only override what really differs.
4. **One job per class.** The class name says the job in plain words (`LayerResizer`,
   `ReportWriter`, `StoppingRule`). If the name needs "and", split the class.
5. **State lives in the class.** Values several functions pass to each other (a model, a config,
   a cache) become fields set in `__init__`, not long argument lists.
6. **Small public surface.** Public methods are what callers need; helpers start with `_`.
7. **Shallow hierarchy.** One or two levels below the base class are usually enough; prefer
   composition (a field holding another object) to deep inheritance.
8. **Creation in one place.** When the concrete class depends on a value, a factory picks it.

## When not to make a class

Leave plain functions alone when **all** of these hold:

- there is no clear need: nothing to share, no state, no variants to put behind an abstraction;
- there is no good name: the only names you find are "utils", "helper" or "manager";
- the class would have **only one or two methods, and they are not really related**.

Two unrelated functions in a class are harder to find and read than the same two functions on
their own. A strategy whose variants are each one line is a function with a short branch, not an
abstract class with three subclasses and a factory.

## In Python

```python
class StoppingRule(ABC):
    """When training stops."""
    def __init__(self, patience: int):
        self.patience = patience

    @abstractmethod
    def should_stop(self, history: list[float]) -> bool: ...

    def _recent(self, history):          # common code lives in the base class
        return history[-self.patience:]

class StopAtAccuracy(StoppingRule):
    def __init__(self, patience: int, target: float):
        super().__init__(patience)
        self.target = target

    def should_stop(self, history):
        return all(value >= self.target for value in self._recent(history))
```

## Checking a review

- Many loose functions in one module with a shared purpose: group them into a class.
- Classes doing the same job without a common base: add the abstract base class.
- A class with one or two unrelated methods and no good name: make them functions again.
- Names follow [[descriptive-names]]; see the pattern-* skills for specific patterns.
