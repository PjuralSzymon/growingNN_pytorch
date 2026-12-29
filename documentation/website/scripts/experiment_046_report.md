# Experiment 046: how to add neurons, our way next to GradMax and other published ways

## Context

When growingnn adds neurons to a layer, it has to decide how every new neuron starts: its incoming weights, its bias and its outgoing weights. Today our new neurons are **copies** of old ones, and every copy is changed by a calculated difference d ([Experiment 022](/experiments/experiment-022-learn-more-and-forget-less), how to add neurons that learn more and forget less, and [Experiment 045](/experiments/experiment-045-best-formula-without-data), the best formula that needs no data). Other researchers start new neurons in other ways: as exact copies (Net2Net), as random neurons that the next layer does not hear at first, as pairs that cancel out, or with weights taken from the gradient (GradMax).

This experiment puts our way next to theirs: the same networks, the same training, the same zero. It asks where our way stands, why another way is better where it is better, and which way is best in the situation growingnn is made for, a small network that grows again and again while it trains.

It was run in **rounds**. After every round we read the result, changed our way or the experiment, and ran the next round. The report keeps every round, and [a table near the end](#what-changed-from-round-to-round) lists what was changed and what each change did. The rounds end in **our adjusted way**: a new neuron is random, one of its ends is 0, and the shape of the layer and the optimizer say which end.

> [!WARNING] **growingnn adds copies with a calculated difference by default, and no experiment has shown that this is the best way.** In this experiment the copies were never better, by our rule, than random neurons with one end at 0. In one growth of a trained network, random neurons with one end at zero learned [[round6_one_end]]% of the loss and our copies [[round6_ours]]%. A network that grew three times ended [[round8_adjusted]]% below the one that never grows with our adjusted way and [[round8_ours]]% with our copies. The copies replaced growingnn's old way, the quasi-identity, on 21 December 2026. Here the two start from the same networks, which grow three times with the same learning rate: against the old way our copies end [[plain_against_the_old_way]]. The library is not changed by this experiment. Changing it needs a growing run of growingnn itself (the CIFAR-10 regression), which has not been done. What we recommend in place of the copies stands [at the end](#what-do-we-recommend).

## The answer

**When a small network grows three times while it trains, our copies are the [[plain_place_of_ours]] of [[plain_ways]] ways by the loss at the end. They end lower than [[plain_behind_ours]], and higher than [[plain_ahead_of_ours]].**

What we recommend from this stands [at the end](#what-do-we-recommend): stop refining the difference d, start new neurons with outgoing weights of 0, and use the formulas for the question where and how much to grow.

**What was run.** A network starts with 4 neurons in every hidden layer. It trains for one generation, then all hidden layers double, and so three times, up to 32 neurons. The learning rate stays the same after every growth, as growingnn trains. All ways get the same start network, the same examples and the same steps. Only one thing differs: how the new neurons start.

Three ways need examples of the dataset:

- **GradMax** (Evci et al., 2022) takes the outgoing weights of the new neurons from the gradient. Their incoming weights are 0.
- **Firefly** (Wu et al., 2020) makes candidates: old neurons split in two, and new neurons with small outgoing weights. It trains the candidates for a few steps and keeps those that would lower the loss the most.
- **NORTH-Select** (Maile et al., 2022) makes random candidates and keeps those whose answers on examples differ most from the answers of the old neurons. Their outgoing weights are 0.

Three ways need no examples:

- **Net2Net, little noise** (Chen et al., 2015): the new neurons are copies of old ones with a little noise.
- **NORTH-Weight** (Maile et al., 2022): the new neurons look where no old neuron looks, which is calculated from the weights. Their outgoing weights are 0.
- **RandomInit** (the baseline of Maile et al., 2022): random incoming weights, outgoing weights 0. The rounds of this report call it "Random, output 0".

Two ways are growingnn's own:

- **Old way: quasi-identity**: what growingnn did until 21 December 2026. Every old neuron becomes two halves, and the two halves are told apart by a fixed difference of 0.1.
- **Our copies**: copies changed by the calculated difference d. This is what growingnn does today.

All are our own short versions, not the code of their authors (Table 4). There are [[plain_datasets]] datasets, and each has 9 networks: 3 seeds for networks with 1, 2 and 4 hidden layers. That is [[plain_networks]] networks for every way. None of these seeds had a part in any choice.

![The validation loss at the end of a network that grows three times, for eight ways to start the new neurons, in every dataset](/assets/experiments/046-the-loss-at-the-end.png)

> [!CAPTION] Figure 1. The validation loss at the end of the training, as it is. Lower is better. One picture for every dataset and one for the mean of the datasets. Each bar is the mean of the 9 networks of one way, and the number of the lowest bar is bold. The bars stand from the lowest mean loss on the left to the highest on the right, in the same order in every picture. Black line: the same network that never grows. Dashed gray line: a network that has the last size from its first step. Dotted line: the level of our copies, so that every bar can be read against it. Hatched bar: the way needs examples of the dataset.

[[plain_table]]

> [!CAPTION] Table 1. The numbers of Figure 1: the validation loss at the end, the mean of 9 networks in every dataset. The columns stand from the lowest mean loss on the left to the highest on the right. Bold: the lowest of the ways. The text has the largest loss, so it weighs most in the mean of the datasets. "Never grows" and "Big from the start" train with their own best learning rate.

**A critical difference diagram** (Demšar, 2006) puts the eight ways on one line by their mean rank. In every network the way with the lowest loss at the end gets the rank 1 and the way with the highest loss the rank 8. Two ways count as different when their mean ranks are further apart than the critical difference of the Nemenyi test at 5%. A thick bar joins the ways that are closer than that.

![Two critical difference diagrams of the eight ways: their mean ranks over the 63 networks and over the seven datasets](/assets/experiments/046-critical-difference.png)

> [!CAPTION] Figure 2. Critical difference diagrams of the loss at the end. Left is better. In brackets: the mean rank of a way. Ways under one thick bar are not told apart by their ranks. Top: the ways are ranked in each of the [[plain_networks]] networks. Bottom: they are ranked in each of the [[plain_datasets]] datasets by their mean loss, which is the usual form of this diagram. The [[plain_networks]] networks are not [[plain_networks]] separate tasks, because nine of them share a dataset: the top diagram tells more ways apart than it can prove, and the bottom one, with only [[plain_datasets]] datasets, can show only large differences.

- **Over the [[plain_networks]] networks** (critical difference [[cd_of_networks]]) our copies have the mean rank [[cd_rank_of_ours]]. Clearly ahead of them: [[cd_ahead_of_ours]]. Within the critical difference of them: [[cd_level_with_ours]]. Clearly behind them: [[cd_behind_ours]].
- **Over the [[plain_datasets]] datasets** (critical difference [[cd_of_datasets]]) our copies have the mean rank [[cd_rank_of_ours_by_dataset]], and no way is clearly apart from them. The differences that this diagram shows are: [[cd_pairs_by_dataset]].
- **The Friedman test finds differences between the ways in both**: its statistic is [[cd_friedman_of_networks]] over the networks and [[cd_friedman_of_datasets]] over the datasets, where [[cd_friedman_limit]] is the limit at 5%.
- **Why the old way stands among the best here.** These diagrams look only at the loss at the end. There the old way is the [[old_way_place_by_loss]] of the [[plain_ways]] ways (Table 1), and it ends lower than our copies in [[old_way_lower_than_ours_in_networks]] of the [[plain_networks]] networks. What is bad about the old way is the spike right after a growth, where it is the [[old_way_place_by_spike]] of [[plain_ways]] (Figure 5). The quasi-identity without a difference, which hardly learns, is not one of the eight ways of the diagrams.

[[plain_against_table]]

> [!CAPTION] Table 2. Our copies against every other way, in the [[plain_datasets]] datasets. The rows stand from the lowest mean loss at the top to the highest at the bottom. "Clearly" means the same everywhere in this report: the whole range of 95% of the difference between the networks is on one side. Last column: how much lower (−) or higher (+) the loss of our copies is, the mean of the datasets.

- **Against the old way of growingnn:** our copies end [[plain_against_the_old_way]].
- **Against the ways that need examples:** against GradMax our copies end [[plain_against_gradmax]]. Against Firefly: [[plain_against_firefly]]. Against NORTH-Select: [[plain_against_north_select]].
- **Against the ways that need no examples:** against Net2Net our copies end [[plain_against_net2net]]. Against NORTH-Weight: [[plain_against_north_weight]]. Against RandomInit: [[plain_against_random_init]].
- **From the lowest loss to the highest**, the mean of the datasets: [[plain_order]].
- **One network of Firefly went wrong.** On MNIST with plain SGD one of its nine networks ended at a loss of [[plain_firefly_worst_network]]. With it Firefly ends at [[plain_firefly_with_it]] there, without it at [[plain_firefly_without_it]].

Why the old way ends lower than our copies was not tested.

The quasi-identity as growingnn had it at first, without the difference of 0.1, ends at [[plain_old_way_of_main]] (the network that never grows: [[plain_never_grows]]). When a layer doubles, it makes two equal halves of every neuron. Equal neurons get equal gradients, so they stay equal and the wider layer can learn little that the narrow one could not. Here every layer doubles. With growingnn's default of 1.5 times as many neurons the quasi-identity mixes neighbouring neurons and makes no equal halves; that case was not run.

![The validation loss of the same networks through all generations, for the eight ways](/assets/experiments/046-the-loss-while-growing.png)

> [!CAPTION] Figure 3. The same networks while they train: the validation loss, as it is, against the training steps. At every gray line all hidden layers double, and the numbers on top say how many neurons a hidden layer has. Each line is the mean of the 9 networks of a dataset, and our copies are the thick line. A picture starts a little above the loss after the first generation, which all ways share. Two lines are left out so that the others can be seen. The old way is not drawn: right when it adds neurons its loss rises far above the picture, and it comes back down within the generation (Table 3 has its numbers). The network that never grows is not drawn either; Figure 1 and Table 1 have where it ends. "Big from the start" trains with its own best learning rate.

### The spikes at a growth: is that forgetting?

In Figure 3 the loss jumps up at many gray lines. Two different things happen there, and only the first one is what this report and our formulas call forgetting.

1. **Right when the neurons are added**, before any training step. These ways keep the answers of the network, so their loss does not move: [[spike_keep_the_answers]]. These ways change the loss, in % of the loss before the growth: [[spike_change_the_answers]]. The old way halves what the next layer hears of the grown layer, which is why its loss rises so far. For our copies this rise is the forgetting that our formula for the difference d weighs against the learning. Here it is measured on the validation examples, as the loss right after adding minus the loss right before. It is not taken from the weights.
2. **In the first training steps after the growth.** Here the loss shoots up for every way, also for the ways that forgot nothing when they added. These are the spikes of Figure 3. We count a spike as the highest loss in the first 100 steps after a growth, in % above the loss right before the growth.

![How high the loss goes in the first 100 steps after a growth, for seven ways](/assets/experiments/046-the-spikes-after-a-growth.png)

> [!CAPTION] Figure 4. The spikes: the highest loss in the first 100 steps after a growth, in % above the loss right before the growth (0 = no spike). Lower is better. Each bar is the mean of the three growths of the 9 networks of a dataset, with the same learning rate for all. The bars stand from the lowest mean spike on the left to the highest on the right. The number of the lowest is bold. The old way is not drawn, because its bar (+[[spike_of_the_old_way]]% on average) would make all others flat, and neither is the network that never grows (+[[spike_of_never_grows]]%); Table 3 has both. The loss is recorded 1, 2, 3, 5, 8, 12, 20, 30, 40, 50, 80 and 100 steps after a growth, so a spike between two records is not seen.

[[spikes_table]]

> [!CAPTION] Table 3. The numbers of Figure 4, with the old way and the network that never grows. The columns stand from the lowest mean spike on the left to the highest on the right. Last row: how much the loss changes right when the neurons are added, before any training step.

- **From the lowest spike to the highest**, the mean of the datasets: [[spike_order]].
- **Our copies have the [[spike_place_of_ours]] lowest spike** of the [[plain_ways]] ways ([[spike_of_ours]]%). The lowest has [[spike_lowest]], the highest [[spike_highest]].
- **A spike does not say how the training ends.** The old way loses by far the most right when it adds neurons, and it ends with a lower loss than our copies (Table 1).
- **The network that never grows has a spike too** ([[spike_of_never_grows]]%). At every gray line every network gets a new optimizer and a new order of the examples, as growingnn makes a new optimizer after every action. That is why the dashed line of Figure 3 also moves at the gray lines.

**The same diagram for the spikes.** Here the ways are ranked by their spike, the mean of the three growths of a network, and the rank 1 is the lowest spike. A rank has no scale that one way could flatten, so the old way is in this diagram.

![Two critical difference diagrams of the spikes after a growth for the eight ways: their mean ranks over the 63 networks and over the seven datasets](/assets/experiments/046-critical-difference-of-the-spikes.png)

> [!CAPTION] Figure 5. Critical difference diagrams of the spikes after a growth, drawn as Figure 2. Left is a lower spike. In brackets: the mean rank of a way. Top: the ways are ranked in each of the [[plain_networks]] networks. Bottom: they are ranked in each of the [[plain_datasets]] datasets by their mean spike. As in Figure 2, the top diagram tells more ways apart than it can prove, and the bottom one can show only large differences.

- **Over the [[plain_networks]] networks** (critical difference [[cd_spike_of_networks]]) the mean ranks are, from the lowest spike to the highest: [[cd_spike_order]]. Our copies have the mean rank [[cd_spike_rank_of_ours]]. Clearly lower spikes than our copies: [[cd_spike_ahead_of_ours]]. Within the critical difference of them: [[cd_spike_level_with_ours]]. Clearly higher spikes: [[cd_spike_behind_ours]].
- **Over the [[plain_datasets]] datasets** (critical difference [[cd_spike_of_datasets]]) our copies have the mean rank [[cd_spike_rank_of_ours_by_dataset]]. Clearly lower spikes than our copies: [[cd_spike_ahead_of_ours_by_dataset]]. Clearly higher: [[cd_spike_behind_ours_by_dataset]]. All differences that this diagram shows: [[cd_spike_pairs_by_dataset]].
- **The Friedman test finds differences between the spikes of the ways in both**: its statistic is [[cd_spike_friedman_of_networks]] over the networks and [[cd_spike_friedman_of_datasets]] over the datasets, where [[cd_friedman_limit]] is the limit at 5%.

A likely reason for the spikes, which we did not test: the first steps switch on all new neurons at once, and the network needs some steps to fit them in.

### Can a way of our own do better than "Random, output 0"?

The rounds of this report looked for one. They end in **our adjusted way**: a random neuron with one end at 0, where the shape of the layer and the optimizer say which end. It ends lower than all three kinds of GradMax and needs no data, but it is not ahead of plain "Random, output 0", which is RandomInit. From here on the report counts the loss in % of the loss after the first generation, so that datasets with different losses can share one mean. A network that grows three times ends [[round8_adjusted]]% below the same network that never grows with our adjusted way, [[round8_output_0]]% with "Random, output 0", [[round8_ours]]% with our copies, and [[round8_gradmax_then_random]]%, [[round8_gradmax_then_input_0]]% and [[round8_gradmax]]% with "GradMax, then random", "GradMax, then input 0" and GradMax ([[round8_datasets]] datasets, [[round8_networks]] networks). So the part that is ours, the rule for which end is 0, brought no clear gain (round 8).

Three limits belong to everything in this report:

- **Small fully connected networks only.** No convolutions, no CIFAR-10, and growingnn itself did not run here.
- **Few seeds.** The numbers at the top rest on three seeds for every dataset.
- **The differences shrink when the network keeps growing.** After five growths, to 128 neurons in a layer, the kinds of GradMax were level with our adjusted way when every way had its best learning rate ([[five_growths_best_rate]]).

## The ways

A new neuron has two ends. Its **incoming weights** say what it looks at in the layer before. Its **outgoing weights** say how the next layer uses it. The ways differ in how they set the two ends.

![A drawing of a new neuron with its incoming and outgoing weights, for four ways](/assets/experiments/046-the-two-ends.png)

> [!CAPTION] Figure 6. The new neuron (coloured) next to an old one (gray) in four of the ways. A dotted line is a weight that starts at 0. With one end at 0 the new neuron changes nothing at first: either the next layer does not hear it, or it has nothing to say.

| Name in this report | How a new neuron starts | Where it comes from | Needs examples |
| --- | --- | --- | --- |
| **Our copies** | A copy of an old neuron, changed by the calculated difference d. The old neuron and its copies share its outgoing weights. | growingnn today, Experiments 022 and 045 | no |
| Copies, d = 0.3 | The same, with one fixed difference for every layer. | Experiment 022 | no |
| Net2Net, exact copies | An exact copy. The outgoing weights are shared. | Net2Net (Chen et al., 2015) | no |
| Net2Net, little noise | An exact copy with a difference of 0.01. | Net2Net asks for a little noise and gives no size | no |
| Random neurons | Random incoming and outgoing weights, as long as those of the old neurons. | the "random pad" that Net2Net compares with | no |
| Random, output 0 | Random incoming weights, outgoing weights 0. | RandomInit, the baseline of NORTH* (Maile et al., 2022). LoRA (Hu et al., 2021) starts the weights it adds to a trained network in the same way: one random part, one part of 0 | no |
| NORTH-Weight | Outgoing weights 0. The incoming weights are random ones, projected onto the directions that no old neuron of the layer uses, and as long as those of the old neurons. Where the old neurons use every direction, the random weights stay. | NORTH* (Maile et al., 2022) | no |
| NORTH-Select | Outgoing weights 0. Four random candidates for every new neuron; kept are those whose answers on 512 examples, each candidate alone next to the old neurons, give the layer the largest orthogonality metric of the paper. | NORTH* (Maile et al., 2022). The number of candidates and the threshold of the metric are ours | **yes**: 512 examples, one run forward |
| Firefly | Candidates: every old neuron split in two halves that move apart, and as many new neurons as are needed, with small outgoing weights. 20 gradient steps on the candidates, then the candidates with the largest slope of the loss are kept, with a step of 0.01. | Firefly (Wu et al., 2020). The step, the number of steps and of candidates are ours; the paper names no step | **yes**: 512 examples, runs forward and backward |
| Old way: quasi-identity | Every weight on the side of the layer is multiplied by growingnn's quasi-identity. When a layer doubles, every old neuron becomes two with half of its incoming and half of its outgoing weights, and the two are told apart by 0.1 of the next neuron. | growingnn's AddNeurons until 21 December 2026 | no |
| Quasi-identity without a difference | The same without telling the two halves apart. | growingnn at first, and on the branch main | no |
| Opposite pairs | Two neurons with the same random incoming weights and opposite outgoing weights, so they cancel out. | the idea of Variance Transfer (Yuan et al., 2023) | no |
| GradMax | Incoming weights 0. The outgoing weights point where the gradient of the loss is largest. | GradMax (Evci et al., 2022) | **yes**: 512 examples, one run forward and one backward |
| GradMax, then random | GradMax, and the new neurons that it has no direction for are random with output 0. | our addition to GradMax | **yes** |
| GradMax, then input 0 | GradMax, and the new neurons that it has no direction for are "Random, input 0". Only in round 7. | our addition to GradMax | **yes** |
| Random, input 0 | Incoming weights and bias 0. Random outgoing weights, as long as those of the old neurons. | round 4 of this report. The "Random" that the GradMax paper compares with has this form, with very short outgoing weights | no |
| Half and half | Half of the new neurons are "Random, input 0", the other half "Random, output 0". | round 5 of this report | no |
| One end at zero | "Random, output 0" when the network trains with Adam. "Random, input 0" when it trains with SGD. | the rule that the rounds 2 to 5 led to | no |
| Input 0 where there is room | A layer that has more inputs than neurons, also after the growth, gets "Random, input 0". Every other layer gets "Random, output 0". | round 8 of this report | no |
| Half and half where there is room | The same, with "Half and half" in the layers that have room. | round 8 of this report | no |
| **Our adjusted way** | "[[chosen_with_adam]]" when the network trains with Adam. "[[chosen_with_sgd]]" when it trains with SGD: as "Input 0 where there is room", with outgoing weights 0.3 times as long as those of the old neurons. | round 8: two seeds chose it among five candidates | no |

> [!CAPTION] Table 4. The ways. All are our own short versions, not the code of their authors. GradMax finds its directions with a singular value decomposition of the gradient, and it finds at most as many directions as the gradient has; with more new neurons than that, the rest get weights of 0 and never learn. "GradMax, then random" fills them. As GradMax asks for it, ReLU has the slope 1 at exactly 0 here, for all ways.

## What we count

**One zero for the whole report: the same network without new neurons, trained on just as long.** Not the network before the change.

![The loss of a network with and without new neurons while both train on, with the dip and the learning marked](/assets/experiments/046-what-we-count.png)

> [!CAPTION] Figure 7. An example: MNIST, one hidden layer of 8 neurons that gets 8 more as our copies, [[example_networks]]. Black: the same network without new neurons. Both train on with the same batches. Lower is better.

- **Learning** is the gap at the end: how much lower the validation loss is than without new neurons. More is better.
- **Dip** is the largest gap in the wrong direction on the way: how much higher the loss gets than without new neurons. It is what the network forgets while it trains on. A way that changes nothing at the moment of adding can still dip, because the first training steps move the new weights.
- **Jump** is how much the loss rises at the moment of adding, before any training.

All three are in % of the loss before the neurons are added. Every dataset counts the same in a mean.

**When a training fails.** With a high learning rate, a training can leave the range of the numbers of the computer after a growth: the loss ends as "not a number". Such a network has lost everything. It counts as a network that has learned nothing, with the loss of the untrained start network, and the tables say how often it happened. This occurred only when networks grew several times.

**How the tables are ordered.** In every table that compares ways, the best way stands first: in the top row, or in the left column where the ways are columns. The order is that of the mean, with the same learning rate after a growth, and it gets worse downwards or to the right. A table that goes through a setting step by step, such as the length of the outgoing weights, keeps the order of that setting.

**When is a way better than another?** We fixed the rule before the first run. In one dataset, a way leads when the range of 95% of its lead is above zero; for this range we draw the kinds of growth of the dataset again at random, 1,000 times. Over all datasets, a way is **better** when it leads in all datasets but at most one and is behind in none. The tables say **better**, worse, or = for no clear difference.

## Setup

| Dataset | What the network does | Outputs | Activation | Optimizer |
| --- | --- | --- | --- | --- |
| Made-up numbers | gives the numbers of a bigger random network | 4 | tanh | Adam |
| MNIST | says which digit is in a picture | 10 | ReLU | Adam |
| Fashion-MNIST | says which kind of clothes is in a picture | 10 | ReLU | Adam |
| Text | says the next token of a story (TinyStories) | 1,024 | GELU | Adam |
| MNIST with SGD | as MNIST | 10 | ReLU | SGD with a momentum of 0.9 |
| Fashion-MNIST with SGD | as Fashion-MNIST | 10 | ReLU | SGD with a momentum of 0.9 |
| MNIST with plain SGD | as MNIST | 10 | ReLU | SGD without momentum |
| Fashion-MNIST with plain SGD | as Fashion-MNIST | 10 | ReLU | SGD without momentum |
| Made-up numbers with plain SGD | as Made-up numbers | 4 | tanh | SGD without momentum |
| Text with plain SGD | as Text | 1,024 | GELU | SGD without momentum |

> [!CAPTION] Table 5. The datasets. All networks have only fully connected layers. The datasets with SGD came in during the rounds: GradMax was made for SGD, and plain SGD is what growingnn trains with when the user sends no optimizer. The four with plain SGD are in the rounds 7 and 8. The made-up numbers have 8 inputs, the pictures 784 and the text 2,048.

The experiment has two parts.

1. **One growth.** A network with 1, 2 or 4 hidden layers of 8 neurons trains until its loss has levelled off. (For the text: 1 or 2 hidden layers. On the made-up numbers the rounds 1 and 2 also have layers of 32 neurons.) Then one of its layers gets N/4, N or 4N new neurons, once with every way. All these copies train on for a third of the training, with the same batches.
2. **Growing several times.** A network starts with 4 neurons in every hidden layer and doubles all hidden layers three times: 4, 8, 16, 32. One part doubles them five times, up to 128. Between two growths the network trains for a third of the training of its task. Every way grows its own network, so what a way did at the first growth is still there at the second. Next to them train a network that never grows and one that has the last size from the start.

Three things are the same in both parts:

- **A new optimizer after every growth**, as growingnn makes one after every action.
- **Three learning rates after a growth**: 1, 0.3 and 0.1 times the rate before. growingnn keeps the rate by default, so **1 ×** is the main view of this report. "Best rate" is the second view: for every way and dataset the rate that was best on the seeds 5 and 6.
- **Seeds.** The networks have the seeds 5 to 9. The seeds 5 and 6 chose the best rates, and the rounds 3 to 5 were run only on them. The tables of the rounds 1, 2, 6, 7 and 8 and of every part that grows several times use the other seeds, so no way is judged on the networks that chose its rate or its design.

## Round 1: where do our copies stand?

**What we check.** The published ways and our copies, one growth.

[[partial_round_1]]![Learning at the end of every way of round 1, with the same learning rate after the growth and with the best rate of every way](/assets/experiments/046-learning-in-round-1.png)

> [!CAPTION] Figure 8. Round 1, one growth: learning at the end, the mean of [[round1_datasets]] datasets ([[round1_dataset_names]]), [[round1_networks]] networks. 0 = the same network without new neurons. Hatched: needs examples. "Random neurons" raise the loss by [[round1_jump_of_random_in_figure]]% at the moment of adding. With the same rate they train that away and end [[round1_random]]% above zero; with a tenth of the rate they end [[round1_random_with_the_lowest_rate]]% below.

[[table_round_1]]

> [!CAPTION] Table 6. Round 1: learning at the end in % of the loss before, with the same learning rate as before the growth (1 ×). [[round1_seeds]]

**Answer: in the upper half, and one published way is clearly ahead of them.** With the same learning rate as before the growth our copies learned [[round1_ours]]% of the loss before, the mean of the [[round1_datasets]] datasets. GradMax learned [[round1_gradmax]]%, opposite pairs [[round1_pairs]]% and Net2Net with a little noise [[round1_noise]]%. By the rule our copies are [[round1_ours_against_gradmax]]; opposite pairs are [[round1_pairs_against_ours]], and Net2Net with a little noise is [[round1_noise_against_ours]].

- **Random neurons with output 0 learned the most**: [[round1_output_0]]%. They are [[round1_output_0_against_ours]] and [[round1_output_0_against_gradmax]]. From here on they are the way to beat.
- **Exact copies end below zero** ([[round1_exact]]%). A copy that is the same as its parent gets the same gradient and stays the same, so the bigger network can learn nothing that the small one could not.
- **With the best rate of every way** all numbers are smaller ([[round1_best_rate]]), because the network without new neurons trains with its best rate as well.

### Do the other ways forget nothing?

At the moment of adding, yes: every way but our copies and the random neurons leaves the answers of the network as they were (a jump of 0.00 in Table 7; the little noise of Net2Net changes the loss by less than a hundredth of a percent). But forgetting is not over at that moment. The first training steps move the new weights, and the loss can rise above that of the network without new neurons.

![The loss of every way below or above the network without new neurons, from the first step after the growth to the last](/assets/experiments/046-gain-while-training.png)

> [!CAPTION] Figure 9. Round 1, with the same learning rate as before the growth: how much lower (above 0) or higher (below 0) the validation loss of every way is than that of the same network without new neurons, in % of the loss before. Black line at 0: no new neurons. The first steps are drawn wider than the later ones. Every picture has its own scale; on the made-up numbers the loss of the worst way is [[round1_lowest_made_up]]% above in the first steps, which is cut off.

[[table_round_1_dips]]

> [!CAPTION] Table 7. Round 1, with the same learning rate as before the growth: the jump of the loss at the moment of adding (the mean of the datasets) and the dip during the training in every dataset, in % of the loss before.

**Answer: no. Every way dips.** With the same learning rate as before, the loss of every way rises above that of the network without new neurons in the first steps. On the made-up numbers the dip of exact copies, which are the same function as before, is [[round1_dip_of_exact]]% of the loss, that of GradMax [[round1_dip_of_gradmax]]% and that of opposite pairs [[round1_dip_of_pairs]]%. On the real datasets ([[round1_real_datasets]]) it is small: [[round1_dips_of_output_0]]% for random neurons with output 0, [[round1_dips_of_gradmax]]% for GradMax, [[round1_dips_of_exact]]% for exact copies and [[round1_dips_of_ours]]% for our copies.

So "it forgets nothing" is true only for the moment of adding. The likely reason is the new optimizer: the first steps of Adam have about the same size for every weight, a bigger layer has more weights that take them, and so the network moves further from where it was. We did not test this reason by itself. What our copies add to it is small: they jump by [[round1_jump_of_ours]]% of the loss at the moment of adding, and they dip about as much as exact copies, which do not jump at all.

## Round 2: is it the missing forgetting or the bigger difference?

Random neurons with output 0 differ from our copies in two things at once. They forget nothing, because the next layer does not hear them at first. And they are as different from the old neurons as a neuron can be, while our copies differ from their parent only by d. Which of the two makes them learn more?

**What we check.** A new kind of neuron that changes one thing at a time, the **relative**. It takes the incoming weights of an old neuron, its parent, and turns them towards a random direction by the difference d: d = 0 is an exact twin, d = ∞ is a random direction. Its outgoing weights are 0 and the parent stays as it is, so nothing is forgotten, whatever d is.

[[partial_round_2]]![Learning and forgetting against the difference d of relatives with output 0, one picture for every dataset](/assets/experiments/046-learning-and-forgetting-of-relatives.png)

> [!CAPTION] Figure 10. Round 2: learning (blue) and forgetting at the moment of adding (orange) against the difference d of a relative from its parent, every way with its best rate, [[round2_networks]] networks ([[round2_dataset_names]]). Black line at 0: no new neurons. Filled dots: relatives with output 0. Open squares: relatives that take 10% of the outgoing weights of their parent. Dashed line: our copies. Dotted line: random neurons with output 0.

**Answer: the bigger difference.** With output 0 the forgetting is 0 for every d, and learning rises with d. On the made-up numbers: [[round2_curve]]. From about d = 1 it stays at the level of a random direction. Exact twins learn the least.

In Experiment 022 forgetting was what stopped the difference from growing: the best d is where learning minus forgetting is largest. Without forgetting there is nothing to stop it, and the best difference is the largest one. Giving the relatives a part of the output of their parent brought the forgetting back and no gain ([[round2_with_output]]).

**What we changed.** Our new neurons no longer copy an old one. They are random directions with output 0, which is the known way "Random, output 0". The formula for d is not needed for them.

## Round 3: can the weights say where a new neuron should look?

A random direction uses nothing of what the network already knows. Round 3 tries to do better with the weights alone, without data, as our formulas do. The outgoing weights stay 0.

| Idea | The incoming weights of a new neuron |
| --- | --- |
| Half active | A random direction, with the bias set so that the neuron is active for about half of what comes in. What comes in is calculated from the weights of the layers before. |
| Where the layer listens | Random, but large for the inputs that the old neurons weigh strongly. |
| Mirror | The opposite of an old neuron: with ReLU it is active exactly where the old one is not. |
| Mix of the old neurons | A random mix of the incoming weights of the old neurons. |
| Longer or shorter | A random direction, 0.5, 2 or 4 times as long as that of an old neuron. |

[[table_round_3]]

> [!CAPTION] Table 8. Round 3, an exploration on the two tuning seeds: learning at the end in % of the loss before, [[round3_networks]] networks with hidden layers of 8 neurons. In every cell: with 1, 0.3 and 0.1 times the learning rate before.

**Answer: not in a way that matters.** With the same learning rate after the growth, no idea was better than a plain random direction. With the lower rates "Half active" and the mirrors were better by our rule, but by [[round3_largest_lead]] points of the loss at most. What mattered was the **length**: neurons with incoming weights 2 or 4 times as long learned less with every rate ([[round3_longer]]), and shorter ones learned the same with Adam.

**What we changed.** Nothing in the direction: it stays random. Round 4 looks at the length, and at the other end.

## Round 4: which end should be zero?

A new neuron changes nothing at first as long as **one** of its ends is 0. So far it was the outgoing end. Such a neuron has a random feature and learns how to use it. With the incoming end at 0 it is the other way round: the next layer already listens to the neuron, and the neuron learns what to say. This is how GradMax starts its neurons. GradMax then calculates the outgoing weights from the gradient; we take random ones, as long as those of the old neurons, and need no data.

**What we check.** Both kinds, each with shorter and longer weights at its end that is not 0, with three learning rates, with Adam and with SGD. The rounds 3 to 5 together give the lengths.

![Learning and dip against the length of the weights, for new neurons with output 0 and with input 0, with Adam and with SGD](/assets/experiments/046-length-of-the-weights.png)

> [!CAPTION] Figure 11. Rounds 3 to 5, explorations on the two tuning seeds, [[round4_networks]] networks. Left: neurons with output 0, against the length of their incoming weights. Right: neurons with input 0, against the length of their outgoing weights. 1 = as long as the weights of an old neuron. Blue lines: learning at the end with three learning rates. Orange squares: the dip with the full rate; where it leaves the picture it goes up to [[round4_highest_dip]]%. Top: the datasets with Adam. Bottom: the dataset with SGD. Black line at 0: no new neurons.

[[table_round_4]]

> [!CAPTION] Table 9. Round 4: learning at the end in % of the loss before, with 1, 0.3 and 0.1 times the learning rate before.

**Answer: it depends on the optimizer.**

- **With Adam and the full rate, output 0 is best**: [[round4_adam_output]] against [[round4_adam_input]] for input 0, the mean of the two datasets. Neurons with input 0 dip there by [[round4_adam_dip]]% of the loss, those with output 0 by [[round4_adam_dip_of_output]]%.
- **With SGD, input 0 is best at every rate**: [[round4_sgd_input]] against [[round4_sgd_output]] for output 0. It learned more than GradMax ([[round4_sgd_gradmax]]) and than "GradMax, then random" ([[round4_sgd_gradmax_then_random]]), without data.
- With Adam and a tenth of the rate, input 0 is best as well.

A likely reason, which we did not test by itself. With SGD a weight moves in proportion to its gradient. The first step of a neuron with input 0 moves its incoming weights straight to where the error of the network is, through its outgoing weights. This is the direction that GradMax calculates from examples; here the first training step finds it. A neuron with output 0 keeps its random direction and can only learn how to use it. Adam moves every weight by about the same step, whatever its gradient. So with Adam a random direction is no handicap, and a neuron with input 0 is pushed too hard: all its incoming weights move at once while its outgoing weights are already at full length. That is the dip.

The length of the end that is not 0 does what the difference d does for copies: **a longer end makes the first steps of the neuron bigger**. For input 0 with Adam and outgoing weights [[round4_lengths]] times as long as those of an old neuron:

- With a tenth of the rate the steps are too small, and a longer end helps: learning is [[round4_learning_by_length_slow]]%.
- With the full rate the steps are too big, and a longer end hurts: the dip is [[round4_dips_by_length]]% of the loss, and learning is [[round4_learning_by_length]]%.

The best length is where the two balance, and it moves with the learning rate: [[round4_best_lengths]] times the length of an old neuron with 1, 0.3 and 0.1 times the rate.

**What we changed.** The next round keeps both kinds.

## Round 5: both kinds in one layer

**What we check.** If each kind is best with one optimizer, a layer with both could be good with every one: half of the new neurons with input 0, half with output 0 ("Half and half"). Next to it: the same with shorter weights, neurons with input 0 whose outgoing weights are at right angles to each other, and neurons with input 0 and short outgoing weights, as the GradMax paper compares with.

[[table_round_5]]

> [!CAPTION] Table 10. Round 5, an exploration on the two tuning seeds: learning at the end in % of the loss before, with 1, 0.3 and 0.1 times the learning rate before. "Random, output 0" and "Random, input 0" are the same networks as in round 4.

**Answer: half and half is in the middle everywhere.** It is never the best and never far behind: [[round5_half]]. Outgoing weights at right angles changed nothing ([[round5_orthogonal]], the mean of the three datasets). And the length of the outgoing weights matters with SGD: a tenth of the length learned [[round5_short_with_sgd]] with the full length. So a comparison with random neurons whose outgoing weights are very short says little about random neurons.

**What we changed.** We wrote down one rule from the rounds 2 to 5 and call it **One end at zero**: a new neuron is random, it forgets nothing because one of its ends is 0, and the optimizer says which end. With Adam the outgoing weights are 0. With SGD the incoming weights and the bias are 0, and the outgoing weights are as long as those of the old neurons. The rule was made on the seeds 5 and 6 of three datasets. The next rounds and the networks that grow several times judge it on other seeds, and on datasets that had no part in it (made-up numbers, text, MNIST with SGD, and the two with plain SGD).

## Round 6: all ways on new seeds

**What we check.** The rounds 3 to 5 looked at two seeds. Round 6 trains new networks with the seeds 5 to 9 on six datasets and judges the ways on the seeds 7 to 9: our copies, the main published ways, the two kinds, half and half, and the rule.

[[partial_round_6]]![Learning at the end of every way with three learning rates after the growth, one picture for every dataset](/assets/experiments/046-learning-by-rate-and-dataset.png)

> [!CAPTION] Figure 12. Round 6, one growth: learning at the end in % of the loss before, against the learning rate after the growth (1, 0.3 and 0.1 times the rate before), [[round6_networks]] networks. Black line at 0: the same network without new neurons, trained with the same rate. Dashed lines: ways that need examples. Every picture has its own scale. "One end at zero" is the line of "Random, output 0" in the four datasets with Adam and the line of "Random, input 0" in the two with SGD.

[[table_round_6]]

> [!CAPTION] Table 11. Round 6: learning at the end in % of the loss before, with the same learning rate as before the growth (1 ×). [[round6_seeds]]

[[table_round_6_verdicts]]

> [!CAPTION] Table 12. Round 6: every way against GradMax, against "GradMax, then random" and against our copies, by the rule that was fixed before the first run. **better**: it learns more in all datasets but at most one and less in none. worse: the other way round. =: no clear difference.

[[table_round_6_by_new_neurons]]

> [!CAPTION] Table 13. Round 6, with the same learning rate as before the growth: learning at the end for every number of new neurons, the mean of the datasets. N is the number of neurons that the layer has.

**Answer: "One end at zero" learned the most.** With the same learning rate as before the growth it learned [[round6_one_end]]% of the loss before, the mean of the [[round6_datasets]] datasets. "GradMax, then random" learned [[round6_gradmax_then_random]]%, our copies [[round6_ours]]% and GradMax [[round6_gradmax]]%. By the rule "One end at zero" is [[round6_one_end_against_gradmax]], [[round6_one_end_against_gradmax_then_random]] and [[round6_one_end_against_ours]].

- **Both halves of the rule held on the new seeds.** With Adam, output 0 learned [[round6_adam_output_0]]% and input 0 [[round6_adam_input_0]]%. With SGD it is the other way round: input 0 learned [[round6_sgd_input_0]]% and output 0 [[round6_sgd_output_0]]%. MNIST with SGD, the made-up numbers and the text had no part in making the rule.
- **Our copies** are [[round6_ours_against_gradmax]] and [[round6_ours_against_gradmax_then_random]].
- **With the best rate of every way** the leads are smaller ([[round6_best_rate]]): "One end at zero" is [[round6_best_one_end_against_gradmax]], [[round6_best_one_end_against_gradmax_then_random]] and [[round6_best_one_end_against_ours]].

## Growing several times

One growth of a trained network is not what growingnn does. It starts small and grows again and again while it trains, and what a way did at the first growth is still in the network at the second. So this part lets every way grow its own network three times.

[[partial_growing]]![The validation loss of a network that doubles its hidden layers three times, for the main ways, one picture for every dataset](/assets/experiments/046-growing-several-times.png)

> [!CAPTION] Figure 13. The validation loss through the whole training, in % of the loss after the first generation, the mean of the networks of every dataset, every way with its best rate. A generation is a third of the training of the task; at every gray line all hidden layers double, and the numbers on top are the neurons of a hidden layer. Black: the network never grows. Dashed gray: it has 32 neurons from the start.

[[table_growing]]

> [!CAPTION] Table 14. Growing several times: how much lower the loss ends than that of the network that never grows, in % of the loss after the first generation, with the same learning rate after every growth (1 ×). More is better. [[growing_seeds]][[growing_not_a_number]]

[[table_growing_verdicts]]

> [!CAPTION] Table 15. Growing several times: the loss at the end of every way against GradMax, "GradMax, then random" and our copies, by the same rule as in Table 12. The published ways and the kinds of the rounds 4 and 5 grew the same start networks.

[[table_growing_accuracy]]

> [!CAPTION] Table 16. Growing several times, with the same learning rate after every growth: the validation accuracy at the end in %, for the datasets that have classes. For the text it is how often the network says the right next token.

**Answer: our copies end lower than GradMax, and random neurons with one end at zero end lower than both.** With the same learning rate after every growth:

- **Our copies** end [[growing_ours]]% below the network that never grows, GradMax [[growing_gradmax]]% and "GradMax, then random" [[growing_gradmax_then_random]]%. By the rule our copies are [[growing_ours_against_gradmax]] and [[growing_ours_against_gradmax_then_random]].
- **"One end at zero"** ends [[growing_one_end]]% below. It is [[growing_one_end_against_gradmax]], [[growing_one_end_against_gradmax_then_random]] and [[growing_one_end_against_ours]].
- **Big from the start** ends [[growing_big]]% below. Growing costs a part of what the big network learns, with every way.
- **With the best rate of every way** ([[growing_best_rate]]) our copies are [[growing_best_ours_against_gradmax]], and "One end at zero" is [[growing_best_one_end_against_gradmax]] and [[growing_best_one_end_against_gradmax_then_random]].

## Round 7: the optimizer that growingnn uses by default

When the user sends no optimizer, growingnn trains with plain SGD, without momentum. No round so far had this optimizer. The rule of round 5 says what should happen: it is SGD, so the incoming weights should be 0.

**What we check.** The ways of round 6 with plain SGD. One growth: on MNIST, Fashion-MNIST, the made-up numbers and the text. Growing three times: on [[round7_datasets]]. The rule was written down before these networks were trained. One more way joins them, to make GradMax as strong as we can with SGD: "GradMax, then input 0" fills the neurons that GradMax has no direction for with the kind that learned more with SGD.

[[partial_round_7]]### Growing three times with plain SGD

[[table_round_7_growing_by_rate]]

> [!CAPTION] Table 17. Round 7, growing three times, [[round7_growing_networks]] networks: how much lower the loss ends than that of the network that never grows, in % of the loss after the first generation, with 1, 0.3 and 0.1 times the learning rate after every growth.[[round7_not_a_number]]

[[table_round_7_growing_verdicts]]

> [!CAPTION] Table 18. Round 7, growing three times, with the same learning rate after every growth: the loss at the end of every way against the three kinds of GradMax and our copies, by the same rule.[[round7_rule_note]]

[[table_round_7_growing_accuracy]]

> [!CAPTION] Table 19. Round 7, growing three times, with the same learning rate after every growth: validation accuracy at the end in %. First and last row: the network that is big from the start and the one that never grows, each with its own best rate.

### One growth with plain SGD

[[table_round_7_by_rate]]

> [!CAPTION] Table 20. Round 7, one growth, [[round7_networks]] networks: learning at the end in % of the loss before, with 1, 0.3 and 0.1 times the learning rate before.

[[table_round_7_by_hidden_layers]]

> [!CAPTION] Table 21. Round 7, one growth, with the same learning rate as before: learning at the end in the networks with 1, 2 and 4 hidden layers, the mean of the datasets (the text has networks with 1 and 2 hidden layers only). Last row: how far the loss of the network without new neurons rises above its start while it trains on, in % of the loss before.

[[table_round_7_verdicts]]

> [!CAPTION] Table 22. Round 7, one growth, with the same learning rate as before: learning at the end, as Table 18.

**Answer: with the same learning rate after every growth, as growingnn trains, a network that grows with our copies ends lower than with GradMax. Against "GradMax, then random" the lead is not clear by the rule. And the rule of round 5 was wrong here: output 0 ended lower than input 0.**

- **Growing three times with the same rate. This is what growingnn does.** How much lower the loss ends than without growing: [[round7_growing_means]]. By the rule our copies are [[round7_growing_ours_against_gradmax]], [[round7_growing_ours_against_gradmax_then_random]] and [[round7_growing_ours_against_gradmax_then_input_0]]. Random neurons with output 0 are [[round7_growing_output_0_against_ours]], and "One end at zero", which is input 0 here, is [[round7_growing_one_end_against_ours]].
- **A lower rate after a growth turns the order around.** With [[round7_lowest_rate]] times the rate: [[round7_growing_means_lowest_rate]]. With plain SGD our copies and neurons with output 0 need the full rate. Neurons with input 0 and the kinds of GradMax do not. growingnn keeps the rate after an action, so the first line is the one that counts for it.
- **Every way with its best rate.** [[round7_growing_best_rate]]. Our copies are then [[round7_growing_best_ours_against_gradmax]], [[round7_growing_best_ours_against_gradmax_then_random]] and [[round7_growing_best_ours_against_gradmax_then_input_0]].
- **One growth of a trained network.** With the same rate: [[round7_single_means]]. Our copies are [[round7_ours_against_gradmax]], [[round7_ours_against_gradmax_then_random]] and [[round7_ours_against_gradmax_then_input_0]]. With lower rates they learn almost nothing here: [[round7_ours_by_rate]]% with 1, 0.3 and 0.1 times the rate, against [[round7_input_0_by_rate]]% for neurons with input 0. "One end at zero" is [[round7_one_end_against_gradmax]], [[round7_one_end_against_gradmax_then_random]], [[round7_one_end_against_gradmax_then_input_0]] and [[round7_one_end_against_ours]].
- **With this rate the training itself is not calm, least of all in the networks with four hidden layers.** Without any new neuron their loss rises [[round7_rise_of_four_layers]]% above its start while they train on, against [[round7_rise_of_one_layer]]% and [[round7_rise_of_two_layers]]% with one and two hidden layers (last row of Table 21). In that column a way is compared with a zero that moves by itself, so its numbers say less. We fixed the rate before the round and did not change it afterwards. Growing three times does not have this problem, because there the network that never grows trains with its own best rate.

## Round 8: which end, layer by layer

The rule of round 5 lets the optimizer say which end of a new neuron is 0. Growing with plain SGD spoke against its second half. The rule says input 0 for SGD. But with the same rate after every growth, the network that grew with "Random, output 0" ended [[round7_growing_output_0]]% below the one that never grows, and with "Random, input 0" [[round7_growing_input_0]]% (Table 17). In one growth a single layer grows. When a network grows, all its layers grow. So we looked at the layers one by one.

**What we check.** The one growth of the rounds 6 and 7 again, split by the layer that grows. The first hidden layer reads the inputs of the network, 784 pixels or more. A later layer reads the 8 neurons of the layer before it.

[[table_by_place]]

> [!CAPTION] Table 23. Rounds 6 and 7, one growth, with the same learning rate as before: learning at the end in % of the loss before (0 = the same network without new neurons), for a growth of the first hidden layer and of a later one. Mean of the datasets of each optimizer ([[datasets_by_place]]). The made-up numbers are left out, because their networks have only 8 inputs.

**Answer: a neuron with input 0 pays only in the first layer, and only with SGD.** Input 0 against output 0 in the first layer: [[first_layer_input_against_output]]. In the later layers: [[later_layers_input_against_output]].

This look used all seeds of the rounds 6 and 7, also the judged ones. So one growth cannot judge the rule that follows from it. The networks that grow three times can: their judged seeds had no part in it.

A likely reason, which we did not test by itself. A neuron with output 0 keeps the random direction it starts with and learns how to use it. A neuron with input 0 learns its direction from the error of the network. The first layer has hundreds of inputs for 8 neurons, so almost every direction among the inputs is still unused. A random one is rarely a good one there, and a learned one is worth more. A later layer has 8 inputs for 8 neurons. The old neurons already look in every direction, a learned direction finds nothing new, and the full outgoing weights of the new neuron only disturb the first steps.

**What we changed.** One rule, read from the shape of the weights: **a layer has room when it has more inputs than neurons, also after the growth.** Four new ways use it. In a layer without room all four add "Random, output 0".

| Name in this report | What a layer that has room gets |
| --- | --- |
| Input 0 where there is room | "Random, input 0" |
| Half and half where there is room | "Half and half" |
| Both again, with shorter weights | The same neurons with shorter weights at the end that is not 0: outgoing weights 0.3 times and incoming weights 0.5 times as long as those of an old neuron |

> [!CAPTION] Table 24. The new ways of round 8. The shorter lengths are those of "Half and half, quiet" in round 5.

**Our adjusted way** is, for each kind of optimizer, one of five candidates: "Random, output 0" or one of the four new ways. The rule for the choice was written down before these networks were trained: the candidate with which the networks of the two tuning seeds ended lowest when they grew three times with the same rate.

[[table_of_the_choice]]

> [!CAPTION] Table 25. The choice of our adjusted way, on the seeds 5 and 6 only: how much lower the loss ends than without growing (0) when a network grows three times with the same learning rate, in % of the loss after the first generation. Mean of the datasets with Adam and of those with SGD. Bold: the highest of a column.

So our adjusted way is **"[[chosen_with_adam]]"** with Adam and **"[[chosen_with_sgd]]"** with SGD. It needs no examples and no run of the network, only a look at the shape of the weights.

### Growing three times with our adjusted way

**What we check.** The networks grow three times as in "Growing several times", now on [[round8_datasets]] datasets: the four with Adam, Fashion-MNIST with SGD and momentum, and four with plain SGD. The seeds 7, 8 and 9 judge. They had no part in the choice.

[[partial_round_8]]![The validation loss of a network that doubles its hidden layers three times with our adjusted way, with our copies and with two kinds of GradMax, one picture for every dataset](/assets/experiments/046-growing-with-our-adjusted-way.png)

> [!CAPTION] Figure 14. Round 8: the validation loss through the whole training, in % of the loss after the first generation, the mean of the networks of every dataset, every way with its best rate. At every gray line all hidden layers double; the numbers on top are the neurons of a hidden layer. Black: the network never grows. Dashed gray: it has 32 neurons from the start.

[[table_round_8]]

> [!CAPTION] Table 26. Round 8, growing three times with the same learning rate after every growth: how much lower the loss ends than that of the network that never grows (0), in % of the loss after the first generation. More is better. A training that failed counts as a network that has learned nothing (Table 31). [[round8_seeds]]

[[table_round_8_against]]

> [!CAPTION] Table 27. Round 8, growing three times: our adjusted way against the three kinds of GradMax, our copies and "Random, output 0", by the rule that was fixed before the first run. One row for every learning rate after a growth. In brackets: how many points of the loss it ends lower (+) or higher (−), the mean of the datasets.

[[table_round_8_leads]]

> [!CAPTION] Table 28. Round 8, growing three times with the same rate: how many points of the loss our adjusted way ends lower than each other way, in every dataset. Bold: the whole range of 95% of the lead is on the better side. In brackets: the whole range is on the worse side.

[[table_round_8_accuracy]]

> [!CAPTION] Table 29. Round 8, growing three times with the same rate: the validation accuracy at the end in %. First and last row: the network that is big from the start and the one that never grows, each with its own best rate.

[[table_round_8_by_depth]]

> [!CAPTION] Table 30. Round 8, growing three times with the same rate, by the number of hidden layers: how much lower the loss ends than without growing, the mean of the datasets. Bold: the largest of a row.

[[table_round_8_failures]]

> [!CAPTION] Table 31. Round 8, growing three times: in how many of the [[round8_networks]] networks the training of a way left the range of the numbers and ended with a loss that is not a number, for every learning rate after a growth. [[round8_where_it_failed]]

**Answer: our adjusted way ends lower than every kind of GradMax. It is not ahead of plain "Random, output 0", and against our copies the difference is not clear.**

- **With the same rate after every growth, as growingnn trains.** How much lower the loss ends than without growing: [[round8_means]]. The network that is big from the start ends [[round8_big]]% below. Our adjusted way is [[round8_adjusted_against_gradmax]], [[round8_adjusted_against_gradmax_then_random]] and [[round8_adjusted_against_gradmax_then_input_0]]. It is [[round8_adjusted_against_ours]] and [[round8_adjusted_against_output_0]].
- **Our copies** are [[round8_ours_against_gradmax]], [[round8_ours_against_gradmax_then_random]] and [[round8_ours_against_gradmax_then_input_0]].
- **What the rule for SGD brought.** With Adam our adjusted way is "Random, output 0" itself. With SGD it learned this much more than "Random, output 0", in points: [[round8_sgd_against_output_0]]. So it was a little ahead in three datasets and lost the fourth, where one of its trainings failed. Over all datasets it ends [[round8_lead_over_output_0]] points against "Random, output 0". On the two tuning seeds the same comparison was [[round8_choice_on_the_tuning_seeds]] points. The five candidates differ by less than the seeds do.
- **Deeper networks widen the gap to GradMax.** Our adjusted way against "GradMax, then random": [[round8_by_depth]] (Table 30). Against our copies: [[round8_by_depth_of_ours]].
- **Trainings that failed**, with the same rate: [[round8_failures]] (Table 31). All of them were on the text with plain SGD, where the rate that is best for a network that never grows is too high for some ways after a growth.
- **With a third of the rate after a growth** the copies fall behind: [[round8_at_a_third]].
- **With a tenth of the rate after a growth:** [[round8_lowest_rate]]. Then [[round8_best_at_the_lowest_rate]] ends lowest, not our adjusted way: the choice was made for the same rate.
- **On the made-up numbers with plain SGD our copies lead:** [[round8_made_up_with_plain_sgd]]. Their networks have 8 inputs, so no layer has room and our adjusted way is "Random, output 0" there.
- **Every way with its best rate:** [[round8_best_rate]]. Our adjusted way is then [[round8_best_adjusted_against_gradmax]], [[round8_best_adjusted_against_gradmax_then_random]], [[round8_best_adjusted_against_gradmax_then_input_0]], [[round8_best_adjusted_against_ours]] and [[round8_best_adjusted_against_output_0]].

### One growth with our adjusted way

In one growth a single layer grows, and nothing new was trained for it.

- **With Adam** our adjusted way is "Random, output 0", which round 6 trained. On the [[one_growth_datasets_with_adam]] datasets with Adam, with the same rate, learning was: [[one_growth_with_adam]].
- **With SGD** our adjusted way has shorter outgoing weights in the layers that have room. No round of one growth trained such neurons on the judged seeds, so there is no number for it. What one growth says about SGD is in Table 23: in the first layer, where there is room, neurons with input 0 learned more than neurons with output 0.

So only growing three times judges our adjusted way as a whole.

**Where each way is ahead.** One table for all situations of round 8: every learning rate after a growth, every number of hidden layers, and the two datasets where the order is another one.

[[table_of_situations]]

> [!CAPTION] Table 32. Where each way is ahead, when a network grows three times (round 8, [[round8_networks]] networks of the judged seeds): how much lower the loss ends than without growing, in % of the loss after the first generation. Bold: the highest of the five ways of a row. The last column names the highest of all eight ways of round 8.

## Growing five times: does the lead hold when the network keeps growing?

All networks above grew three times, to 32 neurons in a layer. growingnn grows much further. A lead after three growths could be a head start that the other ways catch up with later.

**What we check.** The ways of round 8 grow the same start networks five times: 4, 8, 16, 32, 64 and 128 neurons in every hidden layer. The datasets are [[five_growths_datasets]]. Everything else is as in round 8. This part had no say in any choice. [[five_growths_all_networks]]: [[five_growths_networks]] of the judged seeds and those of the two seeds that choose the best rates.

[[partial_five_growths]]![The validation loss through six generations of a network that doubles all hidden layers five times, for our adjusted way, our copies and two kinds of GradMax](/assets/experiments/046-growing-five-times.png)

> [!CAPTION] Figure 15. Growing five times: the validation loss in % of the loss after the first generation, the mean of the networks of a dataset, every way with its best rate. At every gray line all hidden layers double; the numbers on top are the neurons in every hidden layer. Black: the network that never grows. Dashed: the network that has 128 neurons from its first step.

[[table_five_growths]]

> [!CAPTION] Table 33. Growing five times with the same learning rate after every growth, [[five_growths_networks]] networks: how much lower the loss ends than that of the network that never grows (0), in % of the loss after the first generation. [[five_growths_seeds]]

[[table_five_growths_against]]

> [!CAPTION] Table 34. Growing five times: our adjusted way against the three kinds of GradMax, our copies and "Random, output 0", as Table 27.

[[table_five_growths_accuracy]]

> [!CAPTION] Table 35. Growing five times with the same rate: the validation accuracy at the end in %, as Table 29.

**Answer: no. After five growths our adjusted way, "Random, output 0" and our copies are level with the same rate, and the lead over the kinds of GradMax is not clear any more. With the best rate of every way the kinds of GradMax are level with our adjusted way, and with a tenth of the rate two of them end lower.**

- **With the same rate after every growth:** [[five_growths_means]]. The network that is big from the start ends [[five_growths_big]]% below. Our adjusted way is [[five_growths_adjusted_against_gradmax]], [[five_growths_adjusted_against_gradmax_then_random]], [[five_growths_adjusted_against_gradmax_then_input_0]], [[five_growths_adjusted_against_ours]] and [[five_growths_adjusted_against_output_0]].
- **After three growths, on the same datasets:** [[three_growths_means]]; big from the start [[three_growths_big]]%.
- **The mean of the kinds of GradMax is low because trainings failed:** [[five_growths_failures]]. [[five_growths_where_it_failed]]
- **A network of 128 neurons wants a smaller rate after a growth.** With a third of the rate every way but our copies ends lower than with the same rate: [[five_growths_at_a_third]].
- **With a tenth of the rate:** [[five_growths_lowest_rate]]. [[five_growths_best_at_the_lowest_rate]] ends lowest. Our adjusted way is then [[five_growths_lowest_against_gradmax_then_random]] and [[five_growths_lowest_against_gradmax_then_input_0]]. It is [[five_growths_lowest_against_ours]].

- **Every way with its best rate:** [[five_growths_best_rate]]. Our adjusted way is then [[five_growths_best_against_gradmax_then_random]] and [[five_growths_best_against_ours]].
- **On Fashion-MNIST with Adam the big network is not ahead.** The network that has 128 neurons from the start ends [[five_growths_big_on_fashion_mnist]]% below the one that never grows there, and every way that grows ends lower ([[five_growths_fashion_mnist]]). Its validation loss rises from the second generation on (Figure 15). A likely reason is that it starts to learn the training examples by heart. We did not record the training loss, so this reason is not tested.

So the clear lead of round 8 belongs to small networks that train on with the same rate. When the network gets bigger, a smaller rate after a growth is better, and with a smaller rate the neurons with input 0, GradMax among them, catch up and pass. growingnn keeps the rate after an action. Whether it should lower the rate as the network grows is a question that this experiment opens and does not answer.

## Round 9: a little forgetting on purpose

Every way that was ahead so far forgets exactly nothing at the moment of adding. Is nothing the best amount? A neuron with output 0 has a handicap at its first step: the gradient for its incoming weights passes through its outgoing weights, and those are 0. If the next layer hears the neuron a little, it learns from the first step, and a little is forgotten. The Experiments 022 to 045 balanced exactly this for copies.

**What we check.** One growth, with random neurons whose outgoing weights are s times as long as those of an old neuron: s = 0 ("Random, output 0"), 0.03, 0.1, 0.3 and 1 ("Random neurons"). All five draw the same random numbers, so only s differs. Next to them train our copies and "Random, input 0". The round has [[little_datasets]] datasets, three with Adam and four with SGD, and [[little_networks]] networks of the seeds 7, 8 and 9.

**The forgetting function, written down before the run.** What the next layer hears from the new neurons, against what it heard before, is

$$\text{Change}^2 = \frac{n}{N} \cdot s^2$$

- $n$ is the number of new neurons and $N$ the number of old ones in the layer. Both are read from the structure.
- $s$ is the length of the outgoing weights of a new neuron, in lengths of an old one. It is set by the way.

The new neurons look at the same inputs with incoming weights as long as those of the old ones, so each says about as much as an old one, and the next layer weighs it s times as strongly. No example and no run of the network is needed. So forgetting should rise with the square of s and in proportion to n / N. What one unit of this change costs in loss differs from network to network, and we did not calculate it here.

![Learning and forgetting against the length of the outgoing weights of random new neurons, with Adam and with SGD](/assets/experiments/046-a-little-output.png)

> [!CAPTION] Figure 16. Round 9, one growth, [[little_networks]] networks. Top: learning at the end against s, with three learning rates after the growth; black line at 0: the same network without new neurons. Bottom: the forgetting at the moment of adding (the jump of the loss) against s; squares: measured; black line: the calculated shape s², set to the measured value at s = 0.1. The bottom pictures show s up to 0.3; s = 1 is far above them. Left: the datasets with Adam (made-up numbers, MNIST, Fashion-MNIST). Right: the datasets with SGD (MNIST and Fashion-MNIST, each with momentum and without).

[[table_little_outputs]]

> [!CAPTION] Table 36. Round 9: learning at the end in % of the loss before (0 = the same network without new neurons), with 1, 0.3 and 0.1 times the learning rate before, the mean of the datasets with Adam and of those with SGD. Bold: the highest of a column among the random neurons. [[little_seeds]]

[[table_forgetting_by_output]]

> [!CAPTION] Table 37. Round 9: the forgetting at the moment of adding, in % of the loss before, the mean of the datasets, for N/4, N and 4N new neurons and for all. Last two columns: how it stands against the forgetting of s = 0.1, measured and calculated (s² / 0.1²).

**Answer: no. Forgetting rises as calculated, with the square of s, and learning does not rise with it. With Adam a little output learns less. With SGD it learns half a point more at the end and costs many times that at the moment of adding.**

- **The forgetting function gives the right shape: over all datasets every measured ratio is within 30% of the calculated one.** Measured forgetting: [[little_jumps]]. Against s = 0.1 that is [[little_ratio_of_0_03]] times as much for s = 0.03 and [[little_ratio_of_0_3]] times for s = 0.3, where the calculation says 0.09 and 9. At s = 1 it is [[little_ratio_of_1]] times, not 100: a loss that is already many times its size rises more slowly. By the number of new neurons, for N/4, N and 4N, it stands as [[little_by_share]], calculated 0.25 : 1 : 4. Apart by optimizer the fit is less even. At s = 0.3: [[little_shape_by_kind]] (Figure 16).
- **With Adam, learning falls with s.** With the same rate: [[little_learning_with_adam]].
- **With SGD a little output learns a little more at the end.** With the same rate: [[little_learning_with_sgd]]. Against s = 0, the neurons with s = 0.3 are [[little_sgd_0_3_against_0]]. "Random, input 0" learned [[little_input_0_with_sgd]]% there, and it forgets nothing at the moment of adding.
- **Learning minus forgetting is highest at s = 0.** This is the measure by which the Experiments 022 to 045 choose the difference d. With Adam: [[little_minus_forgetting_with_adam]]. With SGD: [[little_minus_forgetting_with_sgd]].
- **The length that learned the most at the end, rate by rate.** With Adam: [[little_best_with_adam]]. With SGD: [[little_best_with_sgd]].

So the trade that the difference d makes for copies exists for random neurons too, but it is lopsided. A little output is paid for with the square of its length at the moment of adding, and almost nothing comes back. With SGD, where a neuron with output 0 starts slowly, a neuron with input 0 learns as much as one with a little output and forgets nothing. **For a random neuron the best amount of forgetting is none.**


## What happened to the difference d?

The Experiments 022 to 045 looked for the best difference d of a copy from its parent. Learning rises with d, forgetting rises faster, and the best d is where learning minus forgetting is largest:

$$\text{learning}(d) = L \cdot \ln\frac{d}{d_0}, \qquad \text{forgetting}(d) = F \cdot d^4, \qquad d_{best} = \left(\frac{L}{4F}\right)^{1/4}$$

- $d$ is the difference of a new neuron from the old neuron it copies: 0 for an exact twin, large for a neuron that looks somewhere else.
- $L$ says how much there is to learn. It is calculated from the loss that the training recorded, the number of new neurons and the size of the layer.
- $F$ says how strongly the next layer hears the new neurons. It is calculated from the weights: what the new neurons say, times their outgoing weights, against what the layer said before.
- $d_0$ is a constant of the formula.

No letter needs an example of the dataset or a run of the network. The exact forms are in [Experiment 045](/experiments/experiment-045-best-formula-without-data). This experiment changes what the result is worth, in four steps.

1. **Forgetting can be made exactly 0, for every d: $F = 0$.** What the next layer hears from a new neuron is what the neuron says times its outgoing weights. When the outgoing weights are 0, or when the incoming weights and the bias are 0 and the neuron says nothing, this product is 0, however long the other end is. This is read from the weights. No example and no run of the network is needed. Measured at the moment of adding in round 1: our copies raise the loss by [[round1_jump_of_ours]]% of the loss before, random neurons with both ends at full length by [[round1_jump_of_random]]%, and every way with one end at 0 by 0.00%.
2. **Without forgetting, the best difference is the largest.** With $F = 0$ the formula has no best d any more: learning minus forgetting keeps rising with d. The measurement agrees. In round 2 learning rose from exact twins to a random direction ([[round2_curve]]) and nothing was forgotten on the way. For such neurons the formula for d has nothing left to balance. They are simply random.
3. **For copies the formula still gives a sound d, but copies are the smaller family.** A copy shares the outgoing weights of its parent, so it always speaks at once, and a larger d always forgets more. When a network grew three times, copies with the calculated d ended [[growing_ours]]% below the network that never grows and copies with one fixed d of 0.3 [[growing_fixed_difference]]%. "Random, output 0" ended [[growing_output_0]]% below on the same networks.

4. **A little forgetting on purpose does not pay either.** Round 9 gave random neurons a little output. The forgetting rose as calculated from the structure, with $\frac{n}{N} \cdot s^2$, and learning did not rise with it. So for random neurons too the best amount of forgetting is none (Table 36).

What takes the place of d for a neuron with one end at 0 is the **length of its other end**. A longer end makes the first steps of the neuron bigger. With a low learning rate that helps. With the full rate it deepens the dip after the growth (Figure 11). On the two tuning seeds of round 8 the shorter weights changed the result by [[shorter_weights_on_the_tuning_seeds]] (Table 25). A formula for this length from the weights and the learning rate, as there is one for d, is still open.

## What changed from round to round

Every round changed our way to add neurons or the experiment. The figure shows what the changes of our way did where it counts, in the networks that grow three times. The table lists every change.

![Our way after every round that changed it, on the networks that grow three times, next to the two kinds of GradMax](/assets/experiments/046-our-way-round-by-round.png)

> [!CAPTION] Figure 17. Our way after every round that changed it, on the same networks that grow three times, with the same learning rate after every growth: how much lower the loss ends than that of the network that never grows (0), in % of the loss after the first generation. Mean of [[growing_datasets]] datasets, [[growing_networks_in_tables]] networks. Dashed lines: the two kinds of GradMax on the same networks. Round 3 has no bar, because nothing of it was kept.

| Round | What we changed | Why | What the change did |
| --- | --- | --- | --- |
| 1 | Nothing yet: our copies as growingnn makes them, next to the published ways. | The first fair comparison: one zero, three learning rates, the loss recorded from the first step. | Our copies learned [[round1_ours]]%: more than GradMax ([[round1_gradmax]]%), less than random neurons with output 0 ([[round1_output_0]]%). |
| 2 | Our neurons became **relatives** with output 0: the incoming weights of an old neuron, turned away by a difference d from 0 to ∞. | Round 1 could not say if random neurons win by forgetting nothing or by being different. | Learning rose with the difference and levelled off at a random direction ([[round2_curve]]), and forgetting stayed 0. So the difference decides, and without forgetting the best difference is the largest. |
| 3 | The direction of a new neuron is calculated from the weights of the network (four ideas), and its length changes. | A random direction uses nothing that the network knows. | Nothing: no idea was ahead of a random direction by more than [[round3_largest_lead]] points. Longer weights learned less. |
| 3, the experiment | "GradMax, then random" joins the ways. A dataset with SGD joins the datasets. | GradMax left [[gradmax_unused]]% of its new neurons without weights, where a layer got more neurons than the gradient has directions. And GradMax was made for SGD. | With SGD the order of the ways turned around: output 0 learned least there. Round 4 followed this up. |
| 4 | The other end at zero: "Random, input 0". Both kinds with shorter weights. | A neuron needs only one end at 0 to forget nothing. | With SGD input 0 learned [[round4_sgd_input]]% with the three rates and output 0 [[round4_sgd_output]]%. With Adam and the same rate output 0 stayed ahead ([[round4_adam_output]]% against [[round4_adam_input]]%). |
| 5 | Both kinds in one layer. More lengths for input 0. | Each kind was best with one optimizer. | Half and half was in the middle everywhere, never the best. We wrote down the rule "One end at zero". |
| 6 | The rule "One end at zero". A second dataset with SGD (MNIST). All seeds, six datasets. | The rounds 3 to 5 used two seeds, and what is best with SGD rested on one dataset. | "One end at zero" learned [[round6_one_end]]% with the same rate: [[round6_one_end_against_gradmax]] and [[round6_one_end_against_ours]]. With Adam output 0 was ahead ([[round6_adam_output_0]]% against [[round6_adam_input_0]]%), with SGD input 0 ([[round6_sgd_input_0]]% against [[round6_sgd_output_0]]%). |
| Growing several times | The published ways, our copies and the kinds of the rounds 2 to 5 grow a network three times. | One growth is not what growingnn does. | Our copies end [[growing_ours]]% below the network that never grows, GradMax [[growing_gradmax]]%. "One end at zero" ends [[growing_one_end]]% below: [[growing_one_end_against_gradmax]] and [[growing_one_end_against_ours]]. |
| 7 | Datasets with plain SGD. | It is the optimizer of growingnn when the user sends none, and no round had it. | When a network grows three times with the same rate, our copies end [[round7_growing_ours]]% below the one that never grows and GradMax [[round7_growing_gradmax]]%. The rule of round 5 failed: output 0 ended lower than input 0 ([[round7_growing_output_0]]% against [[round7_growing_input_0]]%). |
| 8 | The rule "a layer has room when it has more inputs than neurons". Four new ways that use it. **Our adjusted way**: the best of five candidates on two seeds, for Adam and for SGD. | Split by layer, input 0 paid only in the first layer and only with SGD (Table 23). | When a network grows three times with the same rate, our adjusted way ends [[round8_adjusted]]% below the one that never grows: [[round8_adjusted_against_gradmax]], [[round8_adjusted_against_gradmax_then_random]] and [[round8_adjusted_against_ours]]. It is not ahead of plain "Random, output 0" ([[round8_output_0]]%). |
| 8, the experiment | A training that ends with a loss that is not a number counts as a network that has learned nothing. Before, it was left out of the mean. And such a network no longer stops the record of the other ways that grew the same start network. | On the text with plain SGD some trainings failed after a growth. Leaving them out made a way look better the more often it failed. | The failures show in the numbers. In round 8, with the same rate: [[round8_failures]]. "Opposite pairs" in round 7 got worse. Nothing else that was read before changed. |
| Growing five times | The ways of round 8 grow a network five times, to 128 neurons. | A lead after three growths could be only a head start. | The lead did not hold as a clear one. With the same rate our adjusted way is [[five_growths_adjusted_against_gradmax_short]] and [[five_growths_adjusted_against_gradmax_then_random_short]]. With a tenth of the rate two kinds of GradMax end lower. |
| 9 | Random neurons that the next layer hears a little: outgoing weights 0.03, 0.1, 0.3 and 1 times as long as those of an old neuron. | Every way that was ahead forgets nothing at the moment of adding. A little forgetting might buy learning, as the difference d does for copies. | Nothing: forgetting rose with the square of the length, as calculated, and learning did not rise with it. Our way is not changed. |
| All tables | Every way is compared with GradMax and "GradMax, then random" too, not only with our copies. | After round 5 our copies were no longer the way to beat. | The rule of the comparison stayed as it was fixed before the first run. |

> [!CAPTION] Table 38. What was changed after every round. The rounds 3 to 5 were run on the two tuning seeds only, so what they chose is judged in the rounds 6 and 7 and in the networks that grow several times, on other seeds. A round that grew networks three times with some ways of the rounds 2 to 5 (relatives, shorter weights) was stopped after 40 of its 75 networks, when the computer was needed for round 8; it is not in this report.

## What it costs

[[table_cost]]

> [!CAPTION] Table 39. Round 6, with the same learning rate as before the growth: what a way needs before it can add neurons, how long adding takes (the mean of one growth, in thousandths of a second), and how many of its new neurons are still unused at the end of the training (outgoing weights below 1% of those of an old neuron).

GradMax needs examples of the dataset, a run forward and backward through the network and a singular value decomposition for every layer that grows. The ways with one end at zero need a random number generator. Our copies need the calculation of the difference d.

## Summary

### How does our way stand next to the ways that exist?

[[essence_table]]

> [!CAPTION] Table 40. The [[plain_ways]] ways when a small network grows three times with the same learning rate after every growth: the mean of [[plain_datasets]] datasets, [[plain_networks]] networks for every way. Loss at the end: the validation loss, as it is (Table 1). The two last columns are in % of the loss right before a growth (Table 3). The rows stand from the lowest loss at the end at the top to the highest at the bottom. Bold: the best of a column. RandomInit is what the rounds of this report call "Random, output 0".

- **By the loss at the end our copies are the [[plain_place_of_ours]] of the [[plain_ways]] ways.** They end lower than [[plain_behind_ours]], and higher than [[plain_ahead_of_ours]].
- **The three best ways are one idea:** random incoming weights and outgoing weights of 0. They end at [[plain_three_best]], and their ranks do not tell them apart (Figure 2).
- **Against the old way of growingnn** our copies end [[plain_against_the_old_way]].
- **The accuracy says the same.** When a network grows three times, "Random, output 0" reaches [[round8_accuracy_of_output_0_over_ours]] points more validation accuracy than our copies, the mean of the datasets that have classes, and by our rule it is **better** there (round 8).
- **A low spike does not give a low loss at the end.** Our copies have the [[spike_place_of_ours]] lowest spike of the [[plain_ways]] ways and the old way the highest, and the old way ends with the lower loss.

### What do we recommend?

> [!IMPORTANT] **Stop refining the difference d of the copies. Start new neurons with random incoming weights and outgoing weights of 0; for growingnn the first choice is NORTH-Weight. Use the formulas for learning and forgetting for another question: where a network should grow, and by how much.** This rests on small fully connected networks and three seeds. The library is not changed by this report, and it should change only after a growing run of growingnn itself.

- **Why stop with the difference d.** It is calculated so that learning and forgetting are in balance at the moment of adding. Two results speak against that idea. The old way forgets about [[old_way_forgets_times]] times as much as our copies at that moment and still ends with the lower loss. And for random neurons the best amount of forgetting was none (round 9).
- **Which start was the best.** NORTH-Select, RandomInit and NORTH-Weight, all three with outgoing weights of 0. None of them is clearly ahead of the two others.
- **Which one fits growingnn.** NORTH-Weight. It needs no examples, and the action that adds neurons has only the network. It has the lowest spikes of the [[plain_ways]] ways (Figure 5). Where the old neurons of a layer already use every direction it is the same as RandomInit, and that is how growingnn starts new convolution channels today. NORTH-Select needs examples and a run forward.

### Where to go from here?

1. **Put NORTH-Weight into the action that adds neurons, and run the growth regression.** That is the CIFAR-10 growth regression of the repository against its reference, and one language model, where the new neurons stand before a normalization layer. Only such a run can decide about the library.
2. **More seeds for the [[plain_ways]] ways.** The order at the top rests on three seeds, and a round like this one takes minutes.
3. **Where to grow, and by how much.** With outgoing weights of 0 the forgetting is exactly 0. One function is left: how much a layer gains from n new neurons. If the weights can say that, the search of growingnn can judge an action that adds neurons without training it. [Experiment 025](/experiments/experiment-025-adding-neurons-learning-and-forgetting) (learning and forgetting against the number of new neurons) measured this with copies, so it has to be measured again with the new start.
4. **The spikes.** Every way has them, and their cause was not tested. growingnn tries an action for a short time before it chooses one, and whether a spike makes an action look worse in that trial is open. A lower learning rate for the first steps after a growth and keeping the optimizer through a growth are the first things to try.

### Can forgetting be calculated for these neurons, as it is for copies?

Yes, from the structure alone. What the next layer hears from random new neurons is $\frac{n}{N} \cdot s^2$ of what it heard before, with n new neurons for N old ones and outgoing weights s times as long. The measured forgetting followed this shape within 30% (round 9). With one end at 0 it is exactly 0. Learning did not rise with s, so the best s is 0, and a formula for a best difference is not needed for random neurons. Two things are not calculated: what one unit of this change costs in loss in a given network, and how much a neuron learns.

### What is still open?

- **growingnn itself.** Every network here was trained by the small loop of this experiment, with fully connected layers only. The runs for CIFAR-10 are prepared and were not started.
- **Why the old way ends lower than our copies.** No run tested it.
- **The learning rate after a growth.** A network of 128 neurons ended lower with a smaller rate after a growth, a network of 32 with the same rate. A rule for this rate from the size of the network was not looked for.
- **Layers in the middle that have room.** In these networks only the first hidden layer has more inputs than neurons, so our rule for which end is 0 was not tested on a narrow layer behind a wide one.
