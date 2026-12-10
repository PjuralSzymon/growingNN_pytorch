---
name: use-public-api
description: Code outside growingnn/ uses the library only through its public API (`import growingnn as gnn`, the names in growingnn/__init__.py), as a user of the library would. Use when writing or changing an experiment in experiments/, a script in scripts/ or documentation/website/scripts/, an integration or end-to-end test, a documentation example, or any code outside growingnn/ that imports growingnn, and whenever that code seems to need something the API does not offer.
---

# Use the public API outside the library

## The rule

Everything outside `growingnn/` is a client of the library and is written the way a user would
write it:

```python
import growingnn as gnn

gnn.seed_all(seed)
model, history = gnn.train_generations(model, train, val, generations=10, epochs=30, ...)
```

Only the names exported from `growingnn/__init__.py` are used (`gnn.train_generations`,
`gnn.Cosine`, `gnn.MonteCarlo`, ...). No `import growingnn.core.config`,
`RunningConfig`, `growingnn.training.trainer`, no setting module-level values such as
`gnn.core.config.MCTS_UCB1_C = 1.0`, and no copying of library internals into the script.

Experiments are the library's real users. If an experiment needs internals, every user does too,
so the API is missing something.

## Where it applies

| Code | Public API only? |
|---|---|
| `experiments/` | yes |
| `scripts/`, `documentation/website/scripts/` that train or build models | yes |
| Examples in the documentation and on the website | yes |
| Integration and end-to-end tests that train a model (`tests/integration/`, tests of experiments) | yes |
| Unit tests of one module in `tests/unit/` | no: they test internals directly |
| `growingnn/` itself | no |

Report generators that only read run files (JSON, `history.pt`) do not import growingnn at all.

Old scripts that already use internals are not rewritten just because of this rule. They move to the
API when they are changed for another reason.

## When the API does not offer what you need

Do not reach past the API on your own, not even "just this once" in an experiment. Stop and take
it to the user in the conversation:

1. **Say what is missing:** what the script needs to do, and which internal name would do it.
2. **Think as a client of the library.** Would a user running growingnn on their own data need this
   too? What would they expect to write? Is it a new argument, a new setting object, a new default,
   or does the script really need something else?
3. **Propose the API change.** Show how the user's call would look with it, with a short name and
   a sensible default so simple calls stay simple. Say whether an existing setting object should
   carry it (for example `MonteCarlo` for a search setting) instead of a new top-level argument.
   Check the call with the `design-api-for-the-user` skill before you propose it.
4. **Ask before using an internal.** If the user agrees the need is real but should not be in
   the API (a one-off diagnostic, a probe into a running search), use the internal with a comment
   saying why the API does not cover it. Do it only with their agreement.

Then, with their agreement, add it to `growingnn/api.py`, export it from `growingnn/__init__.py`,
test it in `tests/unit/growingnn_api_test.py` (does the setting reach the trainer?), and use it
from the script.

## Checking

- `grep -n "import growingnn\|from growingnn" <file>` on a changed client file shows only
  `import growingnn as gnn`.
- Every `gnn.` name the file uses is in `growingnn/__init__.py`'s `__all__`.
