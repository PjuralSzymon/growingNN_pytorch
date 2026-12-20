# Background

Give every action a finite starting score, the prescore, built from earlier searches, and let it decide which actions get analysed at all.
So we want to limit amount of actions with filetrign but we want to merge the idea of filetring to the simalution in a effitient way 
Filetring conflicts with simualtion since simualtion task is also to filter out wrong actions so the question is how to update our simulaiton. Our simualtion now is running tree search in a very nice form, but the problem is that in bigger models we ahve too many actions there should be a way to use previous information to make decision of which action to check in simaution better, we need to find a way to not really 'filter' but simualtion should by itself check previous results and know that some actions dont need to be scored.


# Implemenation view

BTS is a new, separate simulation algorithm. It is not a variant of Monte Carlo 2 and not a part of the
earlier prescore analysis. It may take what works in Monte Carlo 2, but all of its logic lives in its own
file and class (see [Memory](#memory)).

How the code is laid out is in [BTS_Detailed_Design.md](BTS_Detailed_Design.md).

Taken from Monte Carlo 2:

- A candidate's model is a copy of the model with the candidate's actions applied.
- All measurements of one search use the same training seed, so score differences come from the
  architectures and not from the random training draw.
- The search returns `(chosen action, max depth, rollouts)`, as the trainer expects.

Not taken: UCB, random follow-up actions inside a rollout, repeated measurements, finalists, and a child
that continues from its parent's scoring training.
Visit counts are kept, but only to make a much visited candidate less likely, not to average scores.


# Literature

- Sutton and Barto, "Reinforcement Learning: An Introduction", MIT Press, 2nd edition 2018.
  The Boltzmann (softmax) choice with a temperature.
- Xiao, Huang, Mei, Schuurmans, Müller, "Maximum Entropy Monte-Carlo Planning", NeurIPS 2019 (MENTS).
  The softmax choice used inside a tree search.
- Painter, Baioumy, Hawes, Lacerda, "Monte Carlo Tree Search with Boltzmann Exploration", NeurIPS 2023.
  The algorithm published under the name Boltzmann Tree Search.

The references are written from memory. Check authors, titles and venues before citing.

Our BTS shares the softmax choice with the 2023 algorithm, but differs from it:

| | Published Boltzmann Tree Search | Our BTS |
| --- | --- | --- |
| Score of a parent | best child | its own score, changed by how much better or worse than a normal child its children are |
| Visit counts | yes, to average the scores | only to make a much visited candidate less likely; every candidate is measured once |
| Choice | one softmax, mixed with a small uniform share | two softmaxes: prescores for new candidates, scores for scored ones |
| Starting value of a candidate | an initial value | prescore from the previous search |

The article has to state these differences, because the name is the same.


# Decisions

Decided on 2026-12-15.

| # | Topic | Decision |
| --- | --- | --- |
| 1 | Algorithm | A new, separate simulation algorithm called BTS. |
| 2 | Depth | Not limited. A rollout goes down while the chosen candidate is already scored. |
| 3 | Prescore | A sum of four parts, each between 0 and 1, each with its own weight set by the user. The weights sum to about 0.2 as a start; they have to follow the temperature of the task (decision 13). |
| 4 | One measurement | One run of `SimulationScore` (`growingnn/simulation/score_functions/simulation_score.py`). No random follow-up actions. |
| 5 | Repeated measurements | None. A scored candidate is never scored again; its score changes only through the scores below it. |
| 6 | Final choice | The scored root action with the highest score. No finalists. |
| 7 | Budget | Counted in rollouts only: a multiple of the number of root actions, capped at 50 or 100. Time is not used. |
| 8 | Backup | Changed on 2026-12-18 (report 024): children are compared with a normal child, a bad one counts only up to a limit (`child_score_weight`, `bad_child_limit`). Before: a depth-weighted blend. |
| 9 | Exploration | No uniform share. `explore_weight` and the visits set the balance between exploring and exploiting (decision 12); the temperature sets how strongly the better candidate is preferred. |
| 10 | Memory | Only the results of the previous search are stored. The logic lives inside the BTS class. |
| 11 | Experiment | At the end, after the implementation. |
| 12 | Choice rule | Scored candidates compete by score, candidates that are not scored by prescore, and all not scored ones together count as `explore_weight`. A scored candidate keeps its full chance for `visit_patience` visits; every further visit multiplies it by `visit_decay`. `level_influence` makes the search try fewer new candidates when the scores are high. Start values: `visit_patience` 3, `visit_decay` 0.5, `explore_weight` 3, `level_influence` 2. |
| 13 | Temperature | One temperature for both softmaxes, to keep the parameters simple. |
| 14 | Dead end | A scored candidate that allows no further action is closed, and the rollout draws again from the root without it. |
| 15 | Scoring a child | The same way as a root action: its actions applied to a copy of the root model, then one scoring training. It does not continue from its parent's scoring training. Recorded from the discussion; to be confirmed. |

What follows from them:

- **Every rollout is exactly one training** (decisions 4 and 5). The budget in rollouts is the number of
  trainings of the search.
- **Most rollouts score below the root actions** (decisions 2 and 12). About 26% of the rollouts score a
  root action, 56% a child, 17% a grandchild and 1% go deeper (simulated with `level_influence` 0, see below).
- **A wrong memory corrects itself** (decisions 9 and 10). A type or layer that was not measured in one
  search has no history in the next one and gets the neutral value again. So the uniform share is not needed.


# Pseudocode

```text
Algorithm: BTS (Boltzmann Tree Search)
Input:  root (current model),
        sf = score function,                # one run of SimulationScore
        memory = scores of the root actions measured in the previous search,
        rollouts,                           # the budget, see "Amount of rollouts"
        temperature                   # high: almost uniform choice, low: almost always the better candidate
        child_score_weight    = 0.25  # what one child counts; the action's own score counts 1
        bad_child_limit       = 3     # one bad child counts at most this many typical differences
        visit_patience        = 3     # visits a scored candidate gets at its full chance
        visit_decay           = 0.5   # every visit past visit_patience multiplies its chance by this
        explore_weight        = 3     # all not scored candidates together count like this many scored ones
        level_influence       = 2     # 0: the score level is ignored; higher: fewer new candidates when scores are high
Output: the scored root action with the highest score S

function SelectCandidate(node):
    if node.candidates not generated yet then
        node.candidates <- Generate(node)     # root: its actions; action: its children
        for each c in node.candidates do
            c.prescore <- Prescore(c, memory) # see "Prescoring"

    mean_S      <- mean S of the scored candidates of node
    explore_now <- explore_weight * (2 * (1 - mean_S)) ^ level_influence

    for each scored c in node.candidates that is not closed do
        penalty(c) <- visit_decay ^ max(0, visits(c) - visit_patience)        # 1 up to visit_patience visits
        P(c) ∝ exp((S(c) - mean_S) / temperature) * penalty(c)
    for each not scored c in node.candidates do
        P(c) ∝ explore_now * exp(c.prescore / temperature)
                           / sum of exp(prescore / temperature) over the not scored

    # "∝": the probability P(c) is this number divided by the sum of these numbers over all candidates.
    # When nothing is scored yet, only the second line is left: a softmax of the prescores.
    return choose c with probability P(c)

function ScoreCandidate(c):                   # the same for a root action and for a child
    c.model <- copy of the root model with the actions on the path to c applied, c's action last
    return sf(c.model)                        # train for the scoring epochs, then score; done once per candidate

Main:
1:  repeat rollouts times
2:      node <- root;  d <- 0;  path <- empty
3:      repeat                                # go down while the chosen candidate is already scored
4:          c <- SelectCandidate(node);  d <- d + 1
5:          if nothing could be chosen then   # node has no candidates, or all of them are closed
6:              mark node as closed;  go to line 2        # draw again from the root, without that action
7:          if c was not scored yet then
8:              S(c) <- ScoreCandidate(c);  visits(c) <- 1
9:              leave this loop
10:         add c to path;  node <- c
11:     for each action a in path do  visits(a) <- visits(a) + 1
12:     normal, limit <- what a child of this search scores above its parent, how far below that counts
13:     calculate S of all scored candidates again from their children, the deepest first (see below)
14: memory <- (action type, layers, S) of every scored root action
15: return the scored root action with the highest S
```

Depth: root actions are at depth 1, their children at depth 2, and so on.

Notes on the pseudocode, each following from a decision:

- **Lines 2 to 10:** the rollout goes down to any depth (decision 2).
- **Lines 5 and 6:** a scored candidate that allows no further action is closed. `SelectCandidate` never
  chooses a closed candidate again, and the rollout starts again from the root; it does not use up the
  budget. A candidate whose candidates are all closed is closed too. A closed root action can still be
  the final choice. When the root itself is closed, the search ends (decision 14).
- **`ScoreCandidate`:** a child is scored exactly like a root action, with one scoring training. It does
  not continue from its parent's scoring training (decision 15).
- **`S` holds only measured scores.** The prescore is used only to choose among the candidates that are
  not scored yet. The final choice (line 15) and the memory (line 14) do not contain it (decision 6).
- **Lines 11 to 13:** a new score changes its parent, the parent's new score its own parent, and so on.
  Scores in other branches can change too, because the new child is one more example of a normal child.
- **Line 14:** the memory is written at the end of the search (decision 10).
- **`measured_score_weight` is gone.** A prescore and a score are never compared any more, so nothing
  has to be mixed.

## How a candidate is chosen

Every choice in `SelectCandidate` is a probability (decision 12).

- **The softmax.** `exp(x / temperature)` divided by the sum of the same over a group turns the values
  of that group into probabilities that sum to 1. A higher value gives a higher probability, and the
  temperature sets how much higher.
- **Scored candidates** compete by score: the softmax of their scores around `mean_S`, multiplied by
  `penalty(c)`. A scored candidate with the mean score and no penalty counts 1.
- **Candidates that are not scored** compete by prescore: the softmax of their prescores. All of them
  together count `explore_now`, however many there are.
- **`penalty(c)`** is 1 while the candidate has `visit_patience` visits or fewer. Every further visit
  multiplies it by `visit_decay`. So the search returns to a scored candidate a few times and then moves on.
- **`explore_now`** is `explore_weight` when the mean score is 0.5. It grows when the scores are low and
  shrinks when they are high, as strongly as `level_influence` says. With 0 it is always `explore_weight`.
- **Visits:** a candidate has 1 visit when it is scored and gets one more every time a later rollout
  goes through it.

`penalty(c)` with `visit_patience = 3` and `visit_decay = 0.5`:

| Visits | 1 to 3 | 4 | 5 | 6 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `penalty` | 1 | 0.5 | 0.25 | 0.125 | 0.008 |

`explore_now` with `explore_weight = 3` and `level_influence = 2`:

| Mean score of the scored candidates | 0.2 | 0.4 | 0.5 | 0.6 | 0.9 | 0.99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `explore_now` | 7.7 | 4.3 | 3 | 1.9 | 0.12 | 0.001 |

What the rule removes: the number of actions is no longer in the choice, because all candidates that are
not scored count together. So 1,000 and 100,000 root actions behave the same. The accuracy of the network
enters only through `level_influence`, by a chosen amount.

Simulated at the root level with 100 rollouts and the start values (means of 1,500 searches):

| Mean score | Root actions scored | Most visits of one root action | Root actions past `visit_patience` |
| --- | ---: | ---: | ---: |
| 0.2 | 34 | 6 | 13 |
| 0.4 | 29 | 7 | 15 |
| 0.6 | 23 | 8 | 16 |
| 0.9 | 13 | 10 | 12 |
| 0.99 | 8 | 16 | 7 |
| 0.25, as on the language task | 33 | 6 | 14 |
| any, with `level_influence` 0 | 26 | 7 | 16 |

The earlier version (one softmax for all candidates) scored 80, 28, 8 and 2 root actions at 0.2, 0.4,
0.6 and 0.9.

About these numbers:

- **Root level only.** The children were not simulated with `level_influence`, and all scored candidates
  had the mean score.
- **A single search varies.** With `level_influence` 0, between 19 and 34 root actions were scored.
- **Depth, simulated with `level_influence` 0:** 26% of the rollouts score a root action, 56% a child,
  17% a grandchild and 1% go deeper.
- **Other settings, with `level_influence` 0:** `explore_weight` 1 gives 19 root actions, `visit_patience`
  1 gives 32, `visit_patience` 5 gives 23, and 50 rollouts give 16.
- **Source.** One-off simulations during the analysis; they are not yet in
  `documentation/website/scripts/generate_bts_analysis_charts.py`.

## What the backup does

```text
difference(c) = own score of c - own score of its parent        # for every scored child of the search
normal        = median of all differences                       # mostly a little below 0
limit         = bad_child_limit * median of |difference - normal|
surprise(c)   = S(c) - own score of its parent - normal,  but not below -limit
S(a)          = own score of a + w * (sum of the surprises of its children) / (1 + w * number of children)
                                                                # w = child_score_weight
```

- **A normal child changes nothing.** Most children score a little lower than their parent.
- **A good child counts fully:** it shows that the action leads to something good.
- **One bad child counts only up to the limit;** many bad children still lower the action.
- **The order of the children does not matter,** and the own score always counts 1.
- **With fewer than 3 children in the whole search** nobody can say what is typical, and bad children do not count yet.

The rule before was a running average that weighted the newest score most. After three children the own score
counted 12.5%, and one terrible child could ruin a good action (report 024).


# Prescoring

```text
prescore = prescore_action_type  × T
         + prescore_layer        × L
         + prescore_rand         × R
         − prescore_weight_count × weight_countW × G
```

Each part is between 0 and 1:

| Part | Meaning | No history |
| --- | --- | --- |
| `T` | Rank of the action's type among the types of the previous search, by mean score: 0 worst, 1 best. | 0.5 |
| `L` | The same rank for the layers the action names; the mean when it names several. | 0.5 |
| `R` | A random number between 0 and 1, new for every candidate. | – |
| `G` | Share of parameters the action adds: `params_after / params_before − 1`, cut to the range 0 to 1. | – |

- **Ranks and not raw means.** Raw mean scores of two types differ by about 0.01, so a weight of 0.05
  would turn them into nothing. A rank spreads the types over the whole range and one failed action cannot
  squeeze the others together. `ActionBudgetFilter` already remembers ranks for the same reason.
- **First search.** There is no memory, `T` and `L` are 0.5 for every action, and only the random part
  and the parameter part differ.
- **Parameter part.** With `weight_countW ≤ 0` it is 0, because the real score also skips the parameter
  term then (`simulation_score.py`, line 81). The earlier text gave a penalty for a negative weight.
- **Children** use the same memory. A layer created by the parent action has no history and gets 0.5.
- **Weight names.** The earlier text used `prescore_action_type` twice; the second one is `prescore_layer`.


# Memory

**What is stored.** For every root action scored in the last search: its action type, the layers it
names, and its final score `S`. That is at most `rollouts` entries (100 or fewer), replaced after every search.

**Where it lives.** How the trainer calls a search today:

- `config.simulation_alg.get_action(copy.deepcopy(traced), config)` (`growingnn/training/trainer.py`, line 142).
- `simulation_alg` is any object with a `get_action`. Today it is always a module.
- It is stored in `RunningConfig`, which lives for the whole training run.

So BTS can be a class with the same `get_action`, one object per training run:

- File `growingnn/simulation/simulation_algorithms/boltzmann_tree_search_alg.py`, class
  `BoltzmannTreeSearchAlgorithm`. The name `BoltzmannTreeSearch` is kept for the settings class the user sees.
- The memory is a field of that object and survives from one generation to the next.
- The trainer needs no change. All logic stays in this one file.
- The class carries a comment: if BTS proves itself, the better home for the memory is a run-wide object
  held by `RunningConfig` next to `simulation_action_filter`, so other searches and the board can read it.

**Keys.** `action_type(action)` and the action's leading text parameters (its layers) are already
implemented in `growingnn/simulation/simulation_action_filters/base.py` and can be reused.

**Layer names.** Only one action is executed between two searches, so most layer names stay the same.
A name that is not found gets the neutral 0.5.

**Needed outside the class** (small, but the experiment cannot run without them):

- Public API: `train_generations` always uses Monte Carlo 2 (`growingnn/api.py`, line 214). Proposal: a
  second settings class next to `gnn.MonteCarlo`, accepted by the same `search=` argument.
- Board: it reads the search's name from `__name__`, and its candidate and tree views compute UCB from
  `visit_counter` and `value`. BTS needs a name and its own view, or nodes with the same fields.


# What we know

Settings of the latest experiment with all three tasks, `experiments/exp023_action_filter_default.py`:

| Task | Score | Scoring epochs | Simulation set |
| --- | --- | ---: | --- |
| MNIST | accuracy 1.0, parameters 0.0 | 3 | 1,000 examples |
| CIFAR-10 | accuracy 1.0, parameters 0.0, mean of the last 2 epochs | 5 | CCS, 10% of the training set |
| TinyStories | loss 1.0, accuracy 0.0, parameters 0.0 | 2 | 8,000 windows, stratified random |

- All three used no follow-up actions (`rollout_depth=0`), so one rollout was already one training.
- Monte Carlo 2 trained every root action once in each search. This is the cost BTS has to beat.
- The language task scores by loss, not by accuracy: `1 / (loss + 1)`.

How far the scores of one search lie apart, from the runs without a filter of the same experiment
(table in [MCTS_Prescore_Normalization_Design.md](../MCTS_Prescore/MCTS_Prescore_Normalization_Design.md)):

| Task | Best minus median score inside one search |
| --- | ---: |
| MNIST | 0.125 |
| CIFAR-10 | 0.034 |
| TinyStories | 0.0004 |

One measurement is also noisy: in Experiment 013 (CIFAR-10) the same action scored with other training
seeds differed by 3 to 5 points.


# Problems found in the analysis

Each section says whether it is decided, solved or still open. With decision 15 confirmed, nothing here
blocks the implementation.

## Scores from different depths have to be comparable (decided)

About three of four rollouts score a candidate below a root action. Its score is blended into the root
action's score, and the final choice compares these blended scores. So a score at depth 2 or 3 has to
mean the same as a score at depth 1.

If a child started from its parent's trained model, as in Monte Carlo 2, it would have trained twice as
long as its parent, and a grandchild three times as long. It would usually score higher for that reason
alone. Example with 5 scoring epochs: root action A scores 0.41 after 5 epochs; its child B, trained 5
more epochs on top, scores 0.46 after 10. Then:

- A root action's score rises with its visits, whether the action is good or not.
- The final choice prefers the root actions that were visited most.
- The memory carries the same bias into the prescores of the next search.

The numbers in the example are made up; how large the effect would be has not been measured. The two
ways a child can start:

- **From the parent's model before its scoring training.** Every candidate then gets the same amount of
  training, and all scores can be compared. A child then answers: are these two actions together better
  than the first one alone?
- **From the parent's trained model, as in Monte Carlo 2.** Closer to the real run, but the scores need
  a correction for the longer training.

Decided: the first way (decision 15, to be confirmed). A child is scored exactly like a root action: its
actions are applied to a copy of the root model, and it gets one scoring training. The choice rule and
the backup stay as they are. Besides the comparable scores, no trained model has to be kept in memory for
any candidate.

Still worth logging: the score of a root action before and after its backups.

## One temperature has to fit values of two sizes (decided: one temperature)

Both softmaxes use the same temperature, but their values are of different size:

- Prescores lie up to 0.2 apart, with weights that sum to 0.2.
- Scores of one search lie 0.125 apart on MNIST, 0.034 on CIFAR-10 and 0.0004 on TinyStories.

A temperature that fits the scores of TinyStories (about 0.0004) turns the choice by prescore into
"always the highest prescore". A temperature that fits the prescores (about 0.05) makes the choice among
scored candidates weak on CIFAR-10 (the best is 2 times more likely than a typical one) and uniform on
TinyStories.

Decided: one temperature, to keep the parameters simple (decision 13). The user fits the two sizes with
the parameters that are already there:

- The temperature is set to the size of the score differences of the task. A start value is its "best
  minus median".
- The prescore weights are set in proportion to that temperature. A sum of about 2 to 4 temperatures
  lets a good prescore count about as much as a good score.

Example: CIFAR-10 with temperature 0.034 and prescore weights that sum to about 0.1. For TinyStories
both have to be about 100 times smaller.

## `level_influence` reads the score as an accuracy (open, does not block)

`explore_now` treats the mean score as "how good the network is, from 0 to 1". That is true only when
the score is the accuracy alone. Two cases where it is not:

| Case | The score | What the search does |
| --- | --- | --- |
| Language task | `1 / (loss + 1)`: a loss of 3 gives 0.25, a loss of 2.3 gives 0.30 | It always behaves as at about 25% accuracy: wide, about 33 root actions, however well the network has trained. |
| Score with a parameter weight (accuracy 1.0, parameters 0.5, a network of 100,000 parameters) | 40% accuracy gives 0.57 | It behaves as at 57% accuracy: narrower than intended. |

Also, the mean score mostly shows how far the network has trained, not how good the candidate actions are.

Proposed, to keep it simple: no special rule in the code. For a task that is not scored by accuracy
alone, the user sets `level_influence` to 0 and chooses `explore_weight` directly. To be confirmed.

## A scored candidate always beat a candidate that was not scored (solved)

In the earlier version all candidates of a node were in one softmax. A scored candidate then had a value
about 0.8 × accuracy above a candidate that was not scored, so the search depended on the accuracy of the
network. Simulated with temperature 0.045 and 100 rollouts:

| Root actions | Version | 20% accuracy | 40% | 60% | 90% |
| --- | --- | ---: | ---: | ---: | ---: |
| 1,000 | no visit penalty | 80 scored | 27 | 5 | 1 |
| 1,000 | penalty halves after 3 visits | 80 | 30 | 13 | 7 |
| 100,000 | penalty halves after 3 visits | 100 | 91 | 42 | 12 |

A visit penalty softened this at high accuracy but could not help at low accuracy or with a long list,
where one scored candidate is too weak against the sum of all the others. The current choice rule removes
the list size from the choice, and lets the accuracy in only by the chosen `level_influence`.

## Smaller open points

- **One noisy measurement decides.** There are no finalists and no second measurement. The experiment
  should count how often the chosen action stays the best when it is measured again.
- **Cost of the parameter part.** `params_after` needs the action applied to a copy, for every candidate
  of every opened node. It is needed only when `weight_countW > 0`. With a very long list (100,000
  actions) this is not possible; then every action type has to report its parameter change without being
  applied, or the part is left out.
- **Cost of opening a node.** Every scored candidate that is chosen again needs the list of all its
  actions. With the start values that is about 30 to 40 lists in one search, against one or a few in
  Monte Carlo 2. The time of listing the actions of a large model has to be measured.
- **Small temperatures.** With a temperature like 0.0004 the `exp` in the choice rule overflows. The
  probabilities have to be computed in log space.
- **A place part in the prescore.** The filter replays found that a place (type at these layers) repeats
  its score with a correlation of 0.40, and that types carry almost no signal. Worth testing as a fifth part.


# To be reaserched

For the first expeirment about this It should check the foolowing metaparams on cifar-10

## Amount of rollouts: 
The first expeirments should check what budet would be enought, proposition for now is:
  - 1 x all root actions but no more than 30  
  - 1.5 x all root actions but no more than 30 
  - 2 x all root actions but no more than 30 

## Prescores 
- prescore_action_type (values to check: 0.0, 0.1, 0.2)
- prescore_layer (values to check: 0.0, 0.1, 0.2)
- prescore_rand(values to check: 0.0, 0.1, 0.2)
- prescore_weight_count (values to check: 0.0, 0.1, 0.2)

## temperature
- temperature (values to check: 0.015, 0.035, 0.08, 0.2)

## child_score_weight
- child_score_weight (values to check: 0.0, 0.25, 0.5)

## explore_weight
- explore_weight (values to check: 1, 3, 10)

## level_influence
- level_influence (values to check: 0, 2)

## The First exp run should be
The first experiment works as follows. Script: `experiments/exp024_boltzmann_tree_search_settings.py`.

All other params are those of the CIFAR-10 growth regression
(`tests/regression/training/cifar10_growth_regression.py`), so the results can be compared with its older ones:
- starting network: the small residual network with 904 parameters
- main training: 10 generations of 30 epochs (9 searches), batch size 128
- optimizer: SGD, momentum 0.9, weight decay 0.0001, label smoothing 0.1, gradient norm at most 1.0
- learning rate: cosine from 0.1 to 0.001 over 450 epochs
- scoring function: 10 epochs per candidate, accuracy 1.0, loss 0.0, parameters 0.0, mean of the last 2 epochs
- simulation set: CCS, 10% of the training images
- actions: no shrinking, no dropout

The metaparams start from these default values:
- amount of rollouts = 1 x all root actions but no more than 30
- prescore_action_type = 0.1
- prescore_layer = 0.1
- prescore_rand = 0.0
- prescore_weight_count = 0.0
- temperature = 0.035
- child_score_weight = 0.5
- explore_weight = 3
- level_influence = 2
- visit_patience = 3 (not checked)
- visit_decay = 0.5 (not checked)

Then we go over the metaparams one by one, in this order:
1. temperature
2. child_score_weight
3. explore_weight
4. level_influence
5. amount of rollouts
6. prescore_action_type
7. prescore_layer
8. prescore_rand

For each metaparam:
- run all its values on seed 1 and seed 2, with the other metaparams at their current values
- calculate the mean validation accuracy of the two seeds (of each run: the mean of its last 3 epochs)
- keep the value with the highest mean, and continue to the next metaparam with it

The current value of a metaparam was already run in the step before, so it is not run again. This gives 17
settings on 2 seeds, 34 runs. prescore_weight_count is not checked here: with parameters 0.0 in the score it
changes nothing.


# Experiment

Done at the end, after the implementation. It has to show that BTS is better than the search without it:

- Monte Carlo 2 as in exp023 (every root action once).
- Monte Carlo 2 with `ActionBudgetFilter` at the same number of trainings.
- BTS with all prescore weights at 0, to show what the memory adds.
- BTS with the prescore.

Tasks and settings as in exp023, so the numbers can be compared. Compared: the accuracy of the grown
network and the number of trainings the searches needed.

Recorded for every search: how many root actions were scored, the visits of each, and the depth of every
rollout. Without these it cannot be seen whether the choice behaves as simulated.
