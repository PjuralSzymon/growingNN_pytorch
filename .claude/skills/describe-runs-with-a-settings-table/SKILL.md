---
name: describe-runs-with-a-settings-table
description: When the user asks what an experiment runs, what is checked, which configurations or how many runs there are, answer with a table that has one row per configuration and one column per setting that differs, under the exact names from the code. Use when describing or proposing an experiment in the chat, in an experiment script's docstring, in a report's setup section, in a summary note, and whenever a configuration is mentioned by a short name the user has not seen defined.
---

# Describe runs with a settings table

## The rule

A short name of a configuration (`today_weight_0`, `normalized_price_0.25`, `rollouts_10`) means nothing
to someone who did not write the script. So whenever you say what an experiment runs, show **the table of
its configurations**: one row per configuration, one column per setting that differs between them, and in
the cells the values that are really set.

This is a rule of the user (23 December 2026): "when you were using names of the arms, I really didn't
have any idea what you mean". The table below is the example the user asked to follow.

| # | Configuration | `normalize` | `weight_countW` |
| ---: | --- | --- | ---: |
| 1 | `today_weight_0` | False | 0.0 |
| 2 | `today_weight_0.1` | False | 0.1 |
| 3 | `today_weight_0.5` | False | 0.5 |
| 4 | `normalized_price_0` | True | 0.0 |
| 5 | `normalized_price_0.1` | True | 0.1 |
| 6 | `normalized_price_0.25` | True | 0.25 |
| 7 | `normalized_price_0.5` | True | 0.5 |
| 8 | `normalized_price_1` | True | 1.0 |

Then one line with what multiplies it: "Each configuration runs on 3 datasets (CIFAR-10, CIFAR-100,
Strawberry), with 2 searches (Monte Carlo 2, Boltzmann search), on 3 seeds: 8 × 3 × 2 × 3 = 144 runs."

## How to write it

- **Columns are the exact names from the code**: the argument or field that is set (`weight_countW`,
  `normalize`, `temperature`, `scoring_epochs`), not a word of your own such as "price" or "weight".
  When the public API and the library use two names for one value, give both once
  (`parameters` in `gnn.Score`, `weight_countW` in `SimulationScore`).
- **Only the settings that differ get a column.** What is the same in every row goes in one line below
  the table ("Fixed: `accuracy=1.0`, `average_last_epochs=2`, 10 generations of 30 epochs").
- **Mark the reference row**, the configuration everything is compared with.
- **Say the multiplication**: configurations × datasets × searches × seeds, with the names of each, and
  the total number of runs. When not all of them are launched, say how many are and which are left out.
- **Two settings varied together** can also be shown as a matrix: one setting in the rows, the other in
  the columns, the configuration's name in the cell, an empty cell for what is not tested.
- **Define a word before using it.** "Arm" means one configuration. Prefer the word the script uses
  (here: scoring), and say once what it means.
- **Put the table first, and only then use the names.** After the table, a name may stand alone.

## Where it applies

- In the chat, whenever the user asks what is run, what is checked, or how many runs there are.
- When proposing a new experiment, before it is written.
- In the docstring of an experiment script and in the setup section of its report
  (`clear-experiment-reports`).

## Checking before sending

1. Is every configuration name in the answer defined by a row of a table above it?
2. Is every column header a name that can be found in the code with a search?
3. Do the values come from the script as it is now (print them), not from memory?
4. Does the total number of runs equal the product you wrote?
