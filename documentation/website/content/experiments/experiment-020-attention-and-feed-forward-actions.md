# Experiment 020: an attention action and a feed-forward action for language models

## Context

growingnn grows a language model on TinyStories: it trains the network for a while, a search tries many possible changes (actions) for a short time and applies the best one, and this repeats. Until now no action let a token read the tokens before it, and the networks grown this way stayed small and weak ([Experiment 018](/experiments/experiment-018-tinystories-growth-settings)). This branch adds two actions, the **attention action** and the **feed-forward action**. This experiment runs the same growing training without and with them and compares the results.

> [!NOTE] **Result.** With the two new actions growingnn grew better language models in 8 of 9 pairs of runs. The final validation loss was 0.14 to 0.28 lower from the two convolution starts, at about the same size, and 1.15 to 1.30 lower from the smallest start. In the ninth pair the search never chose a new action and the two runs ended the same.

> [!NOTE] **What to merge.** Both actions are worth merging as options, off by default; merging changes no existing run. They should not be on by default yet: the rule fixed before the runs asked for a gain with every seed from every start, and one pair missed it. The CIFAR-10 regression, which checks that growing image networks did not get worse, passed (section 6).

## 1. The two new actions

Both new actions add a **branch beside the main path** of the network: the branch reads the token vectors at one point, and its result is added back to them. Both start by changing nothing, so right after the action the network computes exactly what it did before and keeps what it has learned. Both are off by default; `gnn.Actions(attention=True, feed_forward=True)` turns them on.

- The **attention action** (`AddResAttentionLayer`) lets every token read all the tokens before it. Until now no action could do that: a token saw only itself, or the few neighbours a convolution covers.
- The **feed-forward action** (`AddResFeedForwardLayer`) adds a wide layer with an activation, which works on every token alone.

![How the attention action and the feed-forward action are built](/assets/experiments/020-two-new-actions.png)

> [!CAPTION] Figure 1. What each new action adds. x is the token vectors at one point of the main path of the network, one vector for each token. Orange boxes are new layers with weights, gray boxes are operations without weights. Both branches end in a sum: the token vectors go on unchanged, and the result of the branch is added to them.

**Attention action.** The query layer and the key layer turn every token vector into 16 numbers each. The query of a reading token times the key of a read token gives the weight. A token reads only itself and the tokens before it, because a language model must not see the tokens it has to predict. Query and key are first turned by an angle that grows with the position of their token (rotary positions), so a weight can depend on how far back a token is. Every token gets the weighted average of the token vectors, and the output layer writes it back. The output layer starts at zero, and so does the query layer: at first every token reads the plain average of the tokens so far.

**Feed-forward action.** The inner layer makes the token vector 4 times as wide, the activation (SiLU) bends it, and the output layer, which starts at zero, brings it back. Every token is handled alone.

**A head stays 16 wide.** No other action widens, removes or attaches a layer to the query and the key. A network gets more attention from more attention actions, not from wider ones.

![The one-token start network before and after the two new actions, drawn by growingnn](/assets/experiments/020-growingnn-drawings.png)

> [!CAPTION] Figure 2. The same three networks as growingnn makes and draws them: the one-token start network, the same network after an attention action, and then after a feed-forward action. The actions are taken from `gnn.list_candidate_actions` and applied with `action.execute`; the pictures are drawn with `gnn.draw_architecture`. Orange: layers added by the attention action; green: added by the feed-forward action. "module" is a layer, with the shape of its weight (outputs, inputs); "function" is an operation without weights; `nary_add` is the sum where a branch is added to the token vectors.

## Setup

Each run grows a network for 10 generations of 10 epochs; after every generation but the last the search applies one action. A run is done **without the new actions** (the actions growingnn already had: make a layer wider, add a linear layer or a norm, copy a block, widen a convolution) or **with the new actions** (the same plus the two new ones). Both kinds start from three start networks on seeds 1, 2 and 3: 18 runs. The two runs of one start and seed form a **pair**: they are the same training until the first search.

| Start network | What it is | Parameters |
| --- | --- | ---: |
| **One-token start** | token vector 4 wide, a norm and the output layer; it reads only the current token | 8,196 |
| **Convolution start, 4 wide** | token vector 4 wide, one convolution over 3 tokens and one feed-forward action (the start of Experiment 018) | 8,328 |
| **Convolution start, 32 wide** | the same network with a token vector 32 wide | 72,896 |

> [!CAPTION] Table 1. The three start networks, all small for this task. The network describes every token by a few numbers, its **token vector**; its width is how many numbers that is.

| Setting | Value |
| --- | --- |
| Data | all of TinyStories, a 1,024-token tokenizer, windows of 256 tokens |
| Training | 10 generations of 10 epochs, 100,000 windows an epoch, batch 128, AdamW, one cosine learning rate from 0.01 to 0.0001 over the run |
| Search | Monte Carlo for 5 minutes (longer until every candidate was tried once); the best 4 are measured again and the best of them is applied |
| Score of a candidate | its validation loss after a short training of 78 steps; the size of the network does not count |

> [!CAPTION] Table 2. Settings, the same for every run.

**The rule, fixed before any run:** from one start the new actions help when the runs with them end at least 0.02 lower on average, and lower with every seed. They go on by default only if they help from every start.

## 2. What does each kind of action bring?

![Fall of the training and validation loss after each kind of action](/assets/experiments/020-loss-change-by-action-type.png)

> [!CAPTION] Figure 3. Every action that the search chose in all 18 runs, one row per kind of action, the new actions above the dashed line; in brackets how many times it was chosen. Bars: the mean fall of the loss from the end of the generation before the action to the end of the generation after it; dots: each single action. Training loss is the mean over the last epoch of a generation, validation loss is measured after it.

**Answer: apart from making the token vector wider, the two new actions bring the largest fall of all: 0.114 of validation loss in the next generation after an attention action and 0.105 after a feed-forward action. The other old actions bring 0.009 to 0.043.**

- **Making the token vector wider falls most (0.357)**, but it came only in the first 6 searches of a run, while the loss still falls fast anyway, and it adds the most parameters. Compared with its paired run in the same generation, which takes the pace of the moment out, an attention action gained 0.067 more than its pair and a feed-forward action 0.078, while the other old actions gained the same as their pair (0.028 against 0.031).
- **Training and validation loss fall by the same amount** for every kind of action (for the attention action 0.117 and 0.114), so what an action brings is not overfitting.
- **Every single new action lowered the loss**, the training and the validation loss: no dot of the two top rows is left of zero.
- **The cleanest case is the first search**, where both networks of a pair are still the same. From the 32-wide start the loss fell by 0.16 in the next generation after the attention action, and by 0.03 after the old action that the other run chose; from the one-token start 0.10 against 0.01.
- **The new actions are cheap:** at a token vector 32 wide an attention action adds 2,112 parameters and a feed-forward action 8,352; making the token vector wider adds 4,430 to 36,144.
- **Neither action was tested alone:** the search always took the attention action first, so every feed-forward action came after one.

## 3. Do the networks end better with the new actions?

![Final validation loss without and with the new actions](/assets/experiments/020-final-loss.png)

> [!CAPTION] Figure 4. Validation loss after the last epoch: the mean of three seeds (bars) and each seed (dots), with the mean and the mean size of the networks at the bottom of each bar. From each dot of a run with the new actions a line leads to the number of new actions (attention and feed-forward actions) that the search took in that run.

**Answer: yes, in 8 of 9 pairs.**

- **Convolution starts:** 0.14 to 0.28 lower, at about the same size (8% and 1% more parameters). Seeds of the same kind differ by at most 0.03, so the gain is several times the noise.
- **One-token start:** 1.15 to 1.30 lower. Without the new actions these networks stayed at 12,598 to 16,688 parameters: the old actions had nothing useful to add to a network that reads one token. With them they grew to 65,454 to 94,944.
- **The miss:** in the 4-wide convolution start, seed 2, the search never chose a new action; the pair ended +0.012 apart. So by the rule the new actions help from two of three starts.

| Start network | Loss without | Loss with | Seed 1 | Seed 2 | Seed 3 | Parameters without | Parameters with | Helps by the rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **One-token start** | 3.939 | 2.708 | +1.296 | +1.149 | +1.247 | 15,311 | 81,193 | **yes** |
| **Convolution start, 4 wide** | 2.939 | 2.775 | +0.230 | -0.012 | +0.276 | 70,851 | 76,467 | **no** |
| **Convolution start, 32 wide** | 2.597 | 2.453 | +0.148 | +0.144 | +0.140 | 101,344 | 102,351 | **yes** |

> [!CAPTION] Table 3. Final validation loss (means of three seeds), the gain of each pair (loss without minus loss with; above zero is better) and the mean size. The test loss gives the same answer in every pair.

## 4. When does the gain come?

![Validation loss during training](/assets/experiments/020-training.png)

> [!CAPTION] Figure 5. Validation loss after every epoch, all 18 runs; blue without the new actions, orange with them, line style for the seed. A triangle marks an attention action, a square a feed-forward action, placed where the search took it. Gray lines are generation boundaries. Each panel has its own scale.

**Answer: in a jump right after a new action. Between the jumps both kinds of runs improve at the same pace.**

- **One-token start:** the runs without the new actions level off after generation 4, at 3.93 to 3.97. The runs with them keep falling, mostly after the search made the token vector wider through the output layer of a new branch (0.89 of the 1.23 gain).
- **32-wide convolution start:** the attention action at the first search gives a lead at once. The lead is largest after generation 3 (0.20) and shrinks to 0.14: in the last generation the runs without the new actions still fell by 0.025, the runs with them by 0.007. With longer training part of the lead may close.
- **4-wide convolution start:** the search first made the token vector wider (2 or 3 times), then took the attention action. In seed 3 the attention action took the place of a widening and the run was behind for one generation, then ahead once the widening came.

![How many candidate actions each search generated](/assets/experiments/020-candidates-by-generation.png)

> [!CAPTION] Figure 6. For every run, how many candidate actions the search generated from the network it started from (the root of its search tree), search by search. One panel per start network; blue without the new actions, orange with them, line style for the seed.

The number of candidates grows with the network: every new layer is one more place where an action can go, and a copy of a block brings a second set of layers at once. From the convolution starts the last search had 276 to 490 candidates with the new actions and 357 to 701 without them: the runs without them copied a block more often (19 against 10 times), so taking the new actions did not make the searches bigger. When there were more candidates than the 5 minutes of a search could try, the search went on until each was tried once.

## 5. Which start gives the best result for its size?

![Final loss and accuracy against the size of the network](/assets/experiments/020-results-against-size.png)

> [!CAPTION] Figure 7. Each start network and each kind of run, after the last generation: validation loss (left) and next-token accuracy, how often the most likely next token is the right one (right), against the number of parameters. One color for each start network and kind of run. A dot is one run (one seed), a diamond with a black edge the mean of its three seeds.

![The same results in two colors: without and with the new actions](/assets/experiments/020-results-against-size-two-colors.png)

> [!CAPTION] Figure 8. The same runs in two groups: blue without the new actions, orange with them, all three start networks together. A dot is one run, the diamond the mean of the 9 runs of its group.

**Answer: the 32-wide convolution start with the new actions gave the best loss (2.45) and accuracy (0.449), at 102 thousand parameters. Starting from the smallest network did not give more for the same size: with the new actions the means of the three starts lie almost on one straight line, about 0.012 lower loss for every thousand more parameters.**

- **The two small starts end alike.** With the new actions the one-token start ended at 2.71 with 81 thousand parameters, the 4-wide convolution start at 2.77 with 76 thousand. The one-token start grew 10 times its size and reached the same place.
- **Without the new actions both convolution starts end above that line**, 0.10 to 0.13 worse in loss than a run with the new actions of the same size. The one-token runs without them stayed far smaller (15 thousand parameters) and far worse (3.94).
- **What decides the size is mostly the start and the 9 actions**, since the score of the search does not count parameters. The runs did not end at the same size, so this experiment cannot say which start is best at one fixed size. Within the sizes reached, the result follows the size, not the start.

## 6. Does growingnn still grow image networks as well as before?

The branch also touches code that every network uses, so before merging we ran the usual CIFAR-10 growth regression on it: a network with 904 parameters grows for 10 generations of 30 epochs, with the actions that make it bigger and without the two new ones. The reference is the same regression with the same search and seeds before the branch ([Experiment 045](/experiments/experiment-024-search-variants)). A run counts by its validation accuracy, as the mean of the last 10 epochs.

**The rule, fixed before the runs:** the branch passes when its three seeds reach at least 72.4% on average. That is the mean of the reference minus 6.2 points, twice the standard error that chance alone gives between two means of three runs.

![CIFAR-10 regression on this branch and before it](/assets/experiments/020-cifar10-regression.png)

> [!CAPTION] Figure 9. The three CIFAR-10 runs on this branch (purple) and the three before it (gray), line style for the seed. Left: validation accuracy, each point the mean of the last 10 epochs. Right: number of parameters. Gray vertical lines are generation boundaries (30 epochs each); one action is applied at each.

| Seed | Validation before | Validation on this branch | Difference | Test before | Test on this branch | Parameters before | Parameters on this branch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 78.8% | 63.0% | -15.9 | 77.9% | 65.1% | 88,688 | 48,968 |
| 2 | 75.0% | 80.0% | +5.0 | 74.2% | 80.1% | 58,848 | 117,536 |
| 3 | 81.9% | 81.7% | -0.3 | 83.3% | 83.0% | 192,832 | 271,200 |
| **Mean** | 78.6% | 74.9% | -3.7 | 78.5% | 76.1% | 113,456 | 145,901 |

> [!CAPTION] Table 4. The CIFAR-10 regression, seed by seed. Validation accuracy is the mean of the last 10 epochs, the difference is in points; test accuracy is measured once at the end.

**Answer: the branch passes, with 74.9% against the 72.4% it needed. But its mean is 3.7 points below the reference, all of it from one weak seed, and three seeds can show only a loss of about 6 points or more.**

- **Seeds 2 and 3 ended like the reference or better** (+5.0 and -0.3 points).
- **Seed 1 ended at 63.0%**, below all 15 earlier runs of this regression with the Boltzmann search, 3 with the same scoring and 12 with 10 scoring epochs all the time (67.6% to 81.9%). Its search kept choosing small actions: in generation 7 the network still had 5,888 parameters, the other five runs 21,424 to 168,672. In both groups the smaller network ended lower, so its size is the likely reason.
- **We found no sign that the branch caused it.** The first search had the same 16 candidates as in the reference with every seed, and no search of the three runs was offered a new action. The same seed does not repeat a run exactly, so a pair of runs can differ a lot by chance. Whether seed 1 was only bad luck was not tested; that needs more runs.

## Summary: what this branch brings

| Change on the branch | What it did to the results | Merge to main? |
| --- | --- | --- |
| **Attention action** as an action, off by default (`gnn.Actions(attention=True)` turns it on) | taken in 8 of 9 runs, always as the first new action; the next generation gained 0.067 more than its pair on average; the first one of a run 0.08 to 0.14 in 7 of 8 runs | **yes**, as an option |
| **Feed-forward action** as an action, off by default (`gnn.Actions(feed_forward=True)`) | taken in 8 of 9 runs, always after an attention action; 0.078 more than its pair on average; the first one of a run 0.04 to 0.16 in all 8 runs; never tested without attention | **yes**, as an option |
| **Both actions on by default** | final loss 0.14 to 1.30 lower in 8 of 9 pairs, +0.012 in the ninth; the rule asked for every pair | **no**, not yet |
| Changes to code that every network uses: the actions that change layers skip the query and key of an attention action | none: a network without an attention action gets the same candidates as before; the CIFAR-10 regression passed (74.9%, at least 72.4% was needed) | **yes** |

> [!CAPTION] Table 5. What each change on the branch did to the results, and whether to merge it. "More than its pair": how much more the run with the new actions gained in the generation after the action than the run without them (section 2).

- **The new actions make grown language models better when the search takes them:** 0.14 to 1.30 lower final loss in 8 of 9 pairs, at the same size from the convolution starts. The search took them by itself, the attention action always first.
- **The one run that took no new action** missed it narrowly: in its best search the attention action was at place 6 of 193, only 0.002 behind the best candidate, just outside the best 4 that the search measures again.
- **Merge both as options, off by default.** Merging changes no run that does not turn them on. Before turning them on by default: help the search choose between candidates whose scores are this close, and test on a second task (on images the two actions are not offered at all).
- **Growing image networks passed its check:** 74.9% on CIFAR-10 against 78.6% before the branch, above the limit of 72.4%. One of the three seeds ended far lower than usual, and a loss smaller than about 6 points could not be seen.
