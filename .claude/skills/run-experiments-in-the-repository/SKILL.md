---
name: run-experiments-in-the-repository
description: Experiments, regression checks and other training runs start from this repository's own folder with a plain command, and their results stay in this repository. Never from a git worktree, a "frozen" folder or any other copy of the repository. Use before starting, scheduling, queueing or restarting any run (an experiment in experiments/, tests/regression/, a probe on the GPU), before writing a launcher or queue script, when you want to protect a run from code edits, and when telling the user where a run is or how to start it.
---

# Run experiments in the repository

## The rule

There is one place: this repository's folder. A run starts there, reads the code there and writes
its results there. Do not create a git worktree, a "frozen" copy, a snapshot folder or a second
checkout for a run, and do not copy code or a fix into one.

**Why:** the user works in this repository and expects the code that runs to be the code they see.
A run from a copy (2026-12-10, `growingNN_pytorch-exp021` and `growingNN_pytorch-regression`) hid
which code was running, put results outside the repository, needed the fix copied by hand, and led
the user to wrong conclusions and wrong commands.

## How to start a run

1. **Give the plain command first**, from the repository root, so the user can run it themself:

   ```powershell
   $env:PYTHONPATH = "."; python tests\regression\training\cifar10_growth_regression.py --seeds 1 2 3 --output experiments\output\<experiment>\<run name>
   ```

   No `-u`, no `-m`, no wrapper script, unless the user asks for one.
2. **Results go next to the other results of that experiment**, under `experiments/output/...`, so
   the report can use them. Not `testResults/` of another folder, not a scratch folder.
3. **Start it yourself only when the user asks**, and then say in one or two lines: the command,
   the folder it runs in, where the results go, and how it was started (terminal, scheduled task).
4. **A run that must survive the app** (hours long, or timed) goes through Windows Task Scheduler,
   only when the user asks for scheduling. The task runs the same plain command from the
   repository; a launcher script, if one is needed, lives in the run's output folder.

## Protecting a run from edits

The run reads the code from the repository while it runs (data-loading workers import it again).
So the protection is behaviour, not a copy:

- While a run is going, do not edit `growingnn/` or the script that is running. Say so to the user
  when the run starts, and say it again before any change they ask for in that time.
- If a change is needed during a run, ask the user: wait for the run, or stop it.
- Uncommitted changes are part of the run. Write the commit and the output of `git diff HEAD` into
  the run's output folder at the start, so the result can be traced to its code.

## If you are about to break this

Wanting a copy "to be safe", "to compare two versions" or "to keep the run reproducible" is the
moment to stop and ask the user. Comparing two versions of the code is the only case where a
second checkout can be needed, and it needs the user's yes first, with the folder named.

## When reporting

Never tell the user a run is going without having checked it in that moment (process alive, log
has new lines). If a run you started died, say so as soon as you see it, with the reason.
