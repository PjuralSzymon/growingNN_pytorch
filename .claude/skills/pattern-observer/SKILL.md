---
name: pattern-observer
description: Observer design pattern in Python, an object announces events and any number of listeners react, without the object knowing what they do. Use when writing, reviewing or refactoring code that adds logging, reporting, progress output, saving, charts, metrics or notifications to a long-running process, has `if logger:` / `if board is not None:` branches inside core logic, or copies a loop only to record extra values.
---

# Observer

> **Use this pattern as much as possible.** Whenever a process must be logged, saved, charted or
> reported, announce an event and put the recording in a listener, not in the process.

## What it is

An object (the subject) announces what happens to it: "run started", "epoch ended", "search
finished". Listeners subscribe and react. The subject keeps a list of listeners and calls them; it
does not know what they do, and listeners come and go without changing it.

## When it fits

- A long-running process (training, search, pipeline) is watched in several ways: logs, files,
  charts, dashboards, checkpoints.
- Core logic collects `if something is not None: something.record(...)` branches.
- Users copy the process's loop only to record extra values.

Skip it only when the value is the process's result (return it), or when the answer changes what
the process does next (that is a [[pattern-strategy]], like a stopping rule).

## How it works in Python

1. A listener base class with one no-op method per event; listeners override what they need.
2. The subject holds a list of listeners and calls each event on all of them, with plain data.
3. Listeners only read; they never change the subject, the model or the random state.

```python
class TrainingListener:
    def on_run_start(self, model, settings) -> None: ...
    def on_epoch_end(self, epoch: int, metrics: dict[str, float]) -> None: ...
    def on_run_end(self, model, history) -> None: ...


class PrintProgress(TrainingListener):
    def on_epoch_end(self, epoch, metrics):
        print(f"epoch {epoch}: val accuracy {metrics['val_accuracy']:.3f}")


def train(model, data, epochs, listeners: list[TrainingListener] = ()):
    for listener in listeners:
        listener.on_run_start(model, {"epochs": epochs})
    for epoch in range(epochs):
        metrics = train_one_epoch(model, data)
        for listener in listeners:
            listener.on_epoch_end(epoch, metrics)
```

## Naming hints

`...Listener`, `...Observer`, `...Callback`, `...Hook`, `...Handler`, `...Recorder`, `...Writer`,
`...Board`, `...Monitor`. Events are named after what happened: `on_run_start`, `on_epoch_end`,
`on_generation_end`, `on_simulation_finished`. A class with several `on_...` methods is an observer:
add new events there.

## Rules

- Events say what happened (`on_epoch_end`), not what a listener does (`save_chart`).
- The subject passes data; no reporting logic in the subject.
- A listener that computes on the model works on a copy ([[pattern-prototype]]).
- Every event has a no-op default; a failing listener must not change the process's result.
