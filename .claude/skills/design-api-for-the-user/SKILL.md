---
name: design-api-for-the-user
description: Everything a user of growingnn writes, passes or reads must look the way neural networks are trained in PyTorch today, with nothing of the library's inner workings in it. Use before adding or changing an argument, a settings class, a default, a returned value or an error message in growingnn/api.py or growingnn/__init__.py, before changing a function whose arguments come straight from the API (the trainer, gradient_descent, RunningConfig), when an experiment needs something the API lacks and you are about to add it, and before reporting such a change as done.
---

# Design the API for the user

## The rule

A person who trains networks in PyTorch and has never opened `growingnn/` must be able to read a
call to the library and know what every argument does. So before changing anything the user can
see, **write the call the user will write and read it as that person**. If something in it needs an
explanation that plain PyTorch would not need, the design is wrong, even when the code works and
the tests pass.

What the user can see: the names in `growingnn/__init__.py`, the arguments and returned values of
the functions in `growingnn/api.py`, the settings classes, the keys of the returned history, the
error messages, and the examples in the documentation.

## What clear looks like

- **PyTorch things stay PyTorch things.** When PyTorch already has the object (an optimizer, a
  loss, a `DataLoader`, a module, a device), the user creates it the usual way and sends it. No
  library class that copies it with fewer options, and no library factory or builder for it.
- **One way to set one thing.** A second argument or class for something that can already be set
  is removed, not documented.
- **Use the field that is already there.** Before adding an argument, look for one that already
  takes the thing, in the API and in the functions behind it.
- **The library's own work stays inside.** What growingnn must do because the network grows (build
  the optimizer again for a grown network, copy candidates, restart a schedule) is done inside the
  library, from what the user sent. Nothing the user sees is named after how the library works: no
  *factory*, *creator*, *builder*, *resolver*.
- **The words and defaults people already use.** `optimizer`, `criterion`, `epochs`, `device`,
  `weight_decay`, `max_grad_norm`: the names of PyTorch and of the well-known training libraries,
  with the defaults their users expect. The simplest call stays one line.
- **Library classes only for growingnn's own ideas.** `MonteCarlo`, `Score`, `SimulationSet` and
  `Actions` exist because PyTorch has nothing like them.
- **Say where growingnn differs.** When growth makes something behave differently from plain
  PyTorch, the docstring says so in a sentence or two (the optimizer's state starts again for
  every grown network; the learning rate comes from `learning_rate`). What cannot be honoured is
  refused with an error that says why. It is never dropped silently.

## The example this skill comes from

Experiment 021 needed AdamW and the API only had a settings class for SGD. The first version:

```python
# Wrong: a library copy of AdamW, and inside the library an "optimizer creator" passed through
# the trainer next to the optimizer argument gradient_descent already had.
gnn.train_generations(model, train, val, generations=30, epochs=10,
                      optimizer=gnn.AdamW(weight_decay=0.01, max_grad_norm=1.0))
```

For the user this meant two kinds of optimizer (torch's and the library's), only the optimizers
the library had wrapped, fewer options than torch gives, and a mechanism nobody who trains
networks has heard of. What it became:

```python
# Right: what anyone would write.
optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.01)
gnn.train_generations(model, train, val, generations=30, epochs=10,
                      optimizer=optimizer, max_grad_norm=1.0)
```

Every torch optimizer works and there is nothing new to learn. The one thing growth needs, the
same optimizer built again for each grown network, happens inside the library.

The first version passed all its tests. It was wrong because nobody had read the call from the
user's side.

## The double check

Do it before writing the code, and again before reporting the change as done.

1. **Write the user's call** with the change, as it would stand in an experiment script. Show it
   to the user when you propose the change (API changes are proposed first: see the
   `use-public-api` skill).
2. **Write the same training in plain PyTorch,** or as Lightning, Keras or the Hugging Face
   `Trainer` would take it. Every difference between the two must have a reason that comes from
   growing the network. A difference without one is removed.
3. **Go through the list above.** A wrapped PyTorch object? Two ways to set one thing? A field
   that already fits and is not used? A name about the library's insides? A default a PyTorch user
   would not expect? A difference nobody is told about?
4. **Read the docstring as the only documentation.** Can the user make the call from it alone?
5. **Read the callers.** The simplest call and one real experiment script must still read well.

When a check fails, change the design. Do not explain the problem away in a docstring.

## What this does not ask for

- **No ban on factories and builders inside the library.** Code the user never sees follows the
  pattern skills. This rule is about what the user sees.
- **No options for completeness.** Add what a real script needs.
- **No hiding of a real difference** to look more like PyTorch. Say it.
