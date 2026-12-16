---
name: no-functions-inside-functions
description: Never define a function inside another function, and never build one on the spot with a lambda to hand over local variables. Use when writing, reviewing or refactoring any Python code in growingnn/, tests/, experiments/ or scripts, when you are about to write a `def` inside a `def`, or when a helper takes a function as an argument.
---

# No functions inside functions

## The rule

**Never write a `def` inside another function or method.** Every function is defined at the top level
of a module or as a method of a class.

The same holds for a lambda that carries local variables into another function, such as
`lambda param: grow(self.tensor(param), size, extra)`. It is the same hidden function without a name.
A lambda that only picks a value for sorting (`key=lambda item: item.name`) is fine.

## Why

- The reader has to stop in the middle of one function to understand another one.
- The inner function quietly uses variables of the outer one, so its inputs are not visible.
- It runs somewhere else, later, so the code does not read from top to bottom.
- It cannot be tested or reused on its own.

## What to do instead

1. **Give it a name and its inputs.** Move it to the module, or make it a method when it needs `self`,
   and pass everything it uses as arguments.
2. **When a helper takes a function as an argument,** let the helper pass all the inputs, so callers
   hand over a plain named function and have nothing to wrap.
3. **When only one place uses it and it is short,** write the lines directly there.

If none of these seems to work, the design around it is wrong. Change that, or ask.

## Example

Before, the helper gave its callback only `param`, so the caller had to hide the rest inside:

```python
def resize(self, output, new_size):
    doubles = new_size == 2 * output.size

    def resized(param):
        rescaled = rescale(self.tensor(param), param.axis, new_size)
        return tell_copies_apart(rescaled) if doubles else rescaled

    self.replace_every_axis(output, new_size, resized)
```

After, the helper passes every input, and the function stands on its own:

```python
def rescale_axis(tensor, param, output, new_size):
    rescaled = rescale(tensor, param.axis, new_size)
    if new_size == 2 * output.size:
        return tell_copies_apart(rescaled)
    return rescaled

def resize(self, output, new_size):
    self.replace_every_axis(output, new_size, rescale_axis)
```

## Old code

Some older files still have functions inside functions. They are not an example to follow. Do not add
new ones, and clean up an old one when your task already changes that function, not on the side.

## Checking before reporting

Look at every `def` in the diff that is indented deeper than its class or module needs, and at every
new `lambda`. None may be left that breaks the rule.
