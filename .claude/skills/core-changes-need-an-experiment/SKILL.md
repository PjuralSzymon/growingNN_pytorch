---
name: core-changes-need-an-experiment
description: Every big change to what the growing algorithm does (the search, how candidates are scored or chosen, the actions, training, defaults) needs an experiment that clearly shows it is better than the version without it. When there is no such experiment, or only a weak one (one seed, mixed with other changes, never compared without it), something slipped through, and the user must be told loudly and again and again. Use when changing behaviour in growingnn/ or its defaults, when designing or running an experiment that brings such a change with it, when writing or reviewing its report, when results come in, when running the regression, and before suggesting a commit, a merge or a pull request.
---

# Core changes need an experiment that shows they are better

## Why this skill exists

Core changes often arrive on the side: in the middle of an experiment, as a quick fix for something
a run showed, together with other changes. One run looks fine, the change stays on by default, and
every later run, report and regression reference is built on top of it. After a while nobody
remembers that it was added, and no experiment can show any more whether it helped or hurt, because
there is no run without it to compare with. A change to how the algorithm grows networks then reaches
the main branch without any proof that it is better, and it happens quietly.

The fix is not to forbid such changes. It is to make sure the user can never miss that one has no
experiment behind it.

## What is a core change

A change that alters what the algorithm does by default, for every user:

- the search: how candidates are generated, visited, measured, scored, compared or chosen
  (`growingnn/simulation/`, a new step in the search);
- the simulation set, the score and its weights;
- the actions: which ones exist, are on by default, or how they initialize new weights;
- the training loop, the learning rate around actions, stoppers;
- defaults in `growingnn/core/config.py` and in the public API.

Not core: a refactor that keeps the behaviour, a new option that is off by default, reports, charts,
experiment scripts.

## What experiment counts

An experiment that compares **the same setup with and without the change**, and nothing else
different, on **several seeds**, and shows in its report that growth is better with it (or at least
not worse, when the change is needed for something else). Unit tests do not count: they show the code
runs, not that the algorithm grows better networks.

The evidence is missing or too weak when any one of these is true:

- **no experiment** compares the algorithm with and without the change;
- **one seed**;
- the change came **together with other changes**, so no run shows its effect alone;
- only **one dataset or one task**, while the change affects all of them, unless the result is as clear
  as described below;
- the result was **worse or unclear**, and the change stayed anyway;
- the **regression reference already contains it**, so the regression cannot show its effect, and no
  other experiment does.

**A clear before/after report is enough.** When a report shows the same setup before and after the
change, nothing else differs, and the result is better in every seed by much more than the seeds differ
from each other, the change is shown to be good: do not show the warning. What was not tested (another
task, the search choosing the actions) goes into one plain sentence in the report, not into a warning
box. Example: report 020, where doubling a layer was broken, was fixed, and every list that doubles got
much better. When it is not clear whether the result is that strong, warn: a warning too many is better
than silence.

## The rule: say it loudly, and say it many times

The warning starts when both are true: **the change is already in the code** (on the branch, in the
working tree, on by default), and **its experiment is too weak** or there is none. A typical case: the
change came with an experiment, the experiment ran one seed, and the change stayed. That is not enough,
and from that moment on show this block, in these words, every time the topic comes near it:

> **WARNING: core change without an experiment that shows it is better.** <what changed, in one
> sentence>. Evidence so far: <e.g. one seed, together with other changes, never compared without
> it>. If it is merged, a change to how growingnn grows networks goes into the main branch without
> proof that it helps. Needed: <the experiment that is missing>.

Show it:

1. **When the experiment's results come in** and they are not enough (one seed, mixed with other
   changes, no run without the change), even when they look good: one good run is not proof.
2. **In the report** of that experiment: a warning box right under the introduction, not only in the
   limitations.
3. **When the regression is run**: say whether its reference already contains the change.
4. **Before suggesting a commit**: in the message that asks the user to commit, and as a line in the
   suggested commit message (`Core change without a proving experiment: ...`).
5. **Before a merge or a pull request**: every such change on the branch, each with its block, at the
   top of the message and of the PR description.
6. **Whenever later work touches it**: another experiment that runs with the change on, a report that
   builds on it, a new conversation about the branch, the report or the experiment.

Repeat it even if it was said a few messages before. Do not soften it into a limitation line, and do
not hide it in a table. The point is that it is heard every time a decision is made.

## Keep the list

Record every such change in `documentation/notes/core-changes-without-an-experiment.md` (not
published): what changed, the commit, which experiment brought it, the evidence so far, the
experiment that is missing, and its state. Read that file when this skill applies, and warn about
every open entry that the current work touches. Close an entry only with a link to the report of the
experiment that settles it.

## When the warning can stop

- An experiment compared the setup with and without the change on several seeds (at least as many as
  the reference has, never one), and its report shows the result clearly (see "A clear before/after
  report is enough"). Then say once what it showed, and close the entry. If the change turned out worse, say so as loudly as the warning.
- Or the user **explicitly accepts the risk** for this change. Then record that decision in the list,
  and still name the change once in the commit message and the pull request.

## What not to do

- Do not block the work or refuse the change. Warn, and propose the experiment that is missing.
- Do not remove or switch off the change on your own to make the warning go away.
- Do not call a change proven because the run it was part of went well.
