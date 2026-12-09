---
name: descriptive-names
description: Names of functions, methods, modules and variables in growingnn must say what they do in plain words, even when that makes them long. Use when adding or renaming any function, method, module or variable in growingnn/, tests/ or experiments/, or when a reviewer finds a name unclear.
---

# Descriptive names

## The rule

A reader must understand what a function does from its name alone, without opening it. Prefer a
long name that says what happens over a short one that needs a comment.

- **Say the action and its object:** `raise_if_network_output_shapes_changed`, not `resize_group_checked`;
  `build_delayed_layer`, not `materialize`.
- **Use words the reader already knows,** such as layer, output, input, reader. Prefer them over a
  new term (*group*, *width*); when a new term is unavoidable, define it once in the module
  docstring and use the same word for the same thing everywhere.
- **Name what is returned:** `layer_output_with_its_readers(traced, layer)`, not `produced_group` or
  `width_made_by_layer`: say what the thing is in plain words, not how it came about.
- **Booleans read as a question:** `can_resize_layer_output`, `fits_linear_matrix_size_limit`, `acts_as_dropout`.
- **Loops over named items, not dense comprehensions,** when a condition has more than one part:
  a `for` loop with named intermediate values reads better than a one-line filter.
- **Python conventions stay:** `self`, `cls` in a classmethod, `i` for a short loop index, and
  names the standard library or PyTorch defines (`forward`, `state_dict`).

## When renaming

Rename everywhere in one change: code, tests, skills and the Obsidian pages in
`documentation/obsydian/`. Finished experiment reports keep the names they were written with.
