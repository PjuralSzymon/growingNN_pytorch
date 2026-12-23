# Experiment 044: launch commands for Eden

Written on 23 December 2026. The experiment is written and unit-tested; it has not run anywhere, not even its quick check.

Experiment 044 asks whether growingnn grows a better TinyStories language model with the two new actions (an attention step and a feed-forward step) than without them. The script is `experiments/exp044_tinystories_attention_and_feed_forward_actions.py`; its docstring holds the runs, the settings and the rules that were fixed before any run.

18 runs: 3 start networks (`one_token_width4`, `convolution_width4`, `convolution_width32`), each without the new actions (`old_actions`) and with them (`new_actions`), on seeds 1, 2 and 3. Nothing else differs between the two kinds of runs.

## Before the long jobs

1. **The code.** Eden needs this branch (`work/new-attention-actions`) with the two actions committed. Every job writes its commit and its uncommitted changes into `code_version.json`, so start from a clean checkout.
2. **The data.** The jobs read the tokenized TinyStories of Experiments 021 and 024 from `experiments/data/tinystories`. When it is missing the first job downloads and tokenizes it; start one job alone then, and the others when the three `*_tokens.pt` files are there.
3. **The quick check.** A few minutes for each run (3 generations of one short epoch, searches of 30 seconds), into `<output>/quick_check`, so it never mixes with the real results:

```bash
python -u -m experiments.exp044_tinystories_attention_and_feed_forward_actions --quick-check --seeds 1
```

It is fine when it ends with a `DONE` line for each of the 6 runs of seed 1, and `quick_check/summary.json` has `"status": "complete"`.

4. **The first generation.** Each generation is 10 epochs. In the first long job, look at the first generation of each start on the experiment board (`<job>/<run>/board`) before the others go on for days: the training loss should be almost flat at its end. When it is still falling fast, the generations are too short to show what an action brings, and the experiment needs longer ones. This was not measured before.

## The jobs

All commands run from the repository root. One job trains its runs one after the other on one GPU. Jobs with different `--job` names can run at the same time; each writes into its own folder `experiments/output/llm/runs/exp044_tinystories_attention_and_feed_forward_actions/<job>`. A job that was stopped continues with the same command: finished runs are not trained again.

One job for each seed. A job trains the three starts in order, each first without and then with the new actions (6 runs):

```bash
python -u -m experiments.exp044_tinystories_attention_and_feed_forward_actions --job seed1 --seeds 1
```

```bash
python -u -m experiments.exp044_tinystories_attention_and_feed_forward_actions --job seed2 --seeds 2
```

```bash
python -u -m experiments.exp044_tinystories_attention_and_feed_forward_actions --job seed3 --seeds 3
```

With more free GPUs a job can be split further, down to one run for each job:

```bash
python -u -m experiments.exp044_tinystories_attention_and_feed_forward_actions --job convolution_width4_new_actions_seed1 --starts convolution_width4 --actions new_actions --seeds 1
```

(`--starts` takes `one_token_width4`, `convolution_width4`, `convolution_width32`; `--actions` takes `old_actions`, `new_actions`. Do not give two jobs the same run: the second would train it again while the first is still at it.)

## How long

Not measured: nothing of this experiment has run. Estimates from report 018, whose settings it copies:

| Run | Estimate | From |
| --- | --- | --- |
| a run with the old actions (10 generations, 9 searches) | about 2 hours | report 018, Table 4: the 100-epoch growth runs took 1.5 to 2.1 hours, with architecture PDFs, which are off here |
| a run with the new actions | longer, maybe twice | every new step gives the older actions more candidates, and the search scores each one |

So a job of 6 runs is about a day.

## While it runs and after

- `experiments/output/llm/runs/exp044_tinystories_attention_and_feed_forward_actions/summary.json` is rewritten after every finished run of every job: all finished runs, each job's progress, and for each start the mean loss and size of each kind of run, the difference to the runs without the new actions seed by seed, how often the search chose a new action, and `is_better` by the rules (it stays `null` until all three seeds of both kinds are there). `new_actions_help_from_every_start` is the verdict over the three starts.
- `<job>/progress.json` says which run a job is at. `<job>/<run>/history.json` has the parameters and the validation loss of every epoch and the action after every generation; the experiment board in `<job>/<run>/board` shows the same while the run trains.
- The report and its generator are not written yet: they come when there are results to show.

## What the result decides

- The new actions may be on by default only when they help from every start (lower by 0.02 or more on average, and lower with every seed).
- From `one_token_width4` the search has one old action to choose from at the start, and no old action lets a token read another one. That start shows what the new actions make possible. The two convolution starts are the closer comparison.
- The two kinds of runs may end with networks of different sizes. The summary gives the parameters next to the loss; nothing limits the size.
