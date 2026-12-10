---
name: do-not-force-experiment-results
description: An experiment measures what the growing algorithm does by itself; its settings must never be arranged so that the wanted result is the only one possible. Use when designing or changing an experiment in experiments/, choosing its settings, limits or decision rules, when a run misses a goal (size, loss, accuracy, time) and you are tempted to add a limit, cap, filter, stopper or special case so the next run meets it, and when choosing which numbers a report shows.
---

# Do not force experiment results

## The rule

The idea of growingnn is that the algorithm grows the network by itself. An experiment exists to
show what the algorithm really does. A setting that makes the wanted result the only possible one
measures nothing: the result is then ours, not the algorithm's, and the report built on it is a lie
to ourselves.

So a goal is something we **check at the end**, never something we **build into the run**:

- **No fences around the goal.** No hard limit on parameters so that the network "stays small", no
  removing candidate actions the search might wrongly choose, no forced or hand-picked action, no
  special case for one run.
- **No choosing the result after seeing it.** Not the best seed, not the best epoch or generation
  picked on test data, not dropping the runs that failed.
- **No moving the target.** The metric, the data and the comparison stay what they were when the
  experiment was designed. If they were wrong (for example a loss compared across different
  tokenizers), fix the comparison openly and say so in the report.

## Why a limit does not even help

Take a goal of "a good network under 500,000 parameters". If the algorithm works, the training
history shows it by itself: at about 300,000 parameters the loss is already good, and anyone can
see that a network of that size can be trained there, take that version, or stop. If the algorithm
does not work, a limit only hides it: the search is stopped at the wall, the network probably has
not learned enough, and we have gone around the thing the algorithm was supposed to do.

## What is fine

- **The algorithm's own mechanisms.** A setting any user of the library would also set, such as
  the weight of parameters in the search score, is part of the algorithm. Test its values openly
  and report every one of them.
- **Reading the history.** "At generation 14 the network had 300,000 parameters and loss X" is a
  true statement about the run. Report it next to the final result, not instead of it.
- **Rules written before the run.** How a winner is chosen, when a stage is skipped for lack of
  time, which run is the final one: decided in the script before any result exists.
- **Technical limits that are already in the library** (for example the largest weight matrix one
  action may create). When a run hit one, the report says so.

## When a run misses the goal

1. Report it as it is: what the goal was and what the algorithm did.
2. Treat it as a finding about the algorithm. Look for what in the algorithm made it happen (the
   score, the actions, the search, the training) and propose a change there, one that every user
   of the library gets.
3. Do not repair it inside the experiment.

## Checking a design

Ask of every setting, limit and rule in the experiment: **if the algorithm were worse than we
hope, would this hide it?** If yes, remove it and measure instead. When unsure, say it to the user
before adding it: which goal it protects, and what the run would show without it.
