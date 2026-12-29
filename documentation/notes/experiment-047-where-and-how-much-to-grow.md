# Experiment 047: where to grow and by how much (notes)

Not published. The report is `documentation/website/content/experiments/experiment-047-where-and-how-much-to-grow.md`, made by
`documentation/website/scripts/generate_experiment_047_report.py`.

## 29 December 2026, 12:33 to 14:00: a first look, asked by the user

The user's task: after report 046 the work on the difference d stops; find a way that says where to add neurons and how many. A
method may look at the structure, the history of the training, the weights, the loss and the gradients that flowed through the
network before any change. It must not depend on the dataset in any other way, and it must be quick. One and a half hours, a few
short rounds on this computer, then a report on the direction and its potential.

What I took this to allow: the gradients of training examples through the network as it is (the last training steps make them
anyway). Not allowed: training or running a grown network for a signal.

- **12:33, what we had.** Experiment 042 (how many neurons, copies with d, CIFAR-10, 60 of 90 networks, older than report 046):
  learning falls with more neurons at the end of a long training (overfitting), it is there after a tenth of it; all 50 methods end
  above adding nothing at the end. Its learning models use only n / N, so they cannot say which layer.
- **12:36, round 1 (part signals).** 117 networks (13 structures of 4, 16 and 64 neurons, 3 datasets, seeds 30 to 32), every layer
  tried with 2, 8 and 32 new neurons, random incoming weights and outgoing weights of 0. 13 signals graded. Result: the narrowest
  layer names a layer with 20.2% gain (best layer 20.8, random 12.1, always first 18.8). No signal from the gradients is better.
  Among equal layers the first gains about 2.7 times as much as a later one.
- **12:44, round 2 (part policies).** 18 networks grow four times by 8 neurons, 12 policies. Narrowest layer 46.6% of the loss of
  never growing, short trial of every layer 46.4%, always first 52.1%, random 56.1%.
- **12:47, the formula, written down before round 3** (`formula_fixed_before_the_check.json`):
  gain = G x P x (1 / sqrt(N) - 1 / sqrt(N + n)), P = 2.7 for the first hidden layer and 1 for later ones, G = 28 (Fashion-MNIST),
  91 (made-up numbers), 78 (MNIST), fitted to round 1. Other shapes tried on round 1: ln(1 + n/N), n/(N+n), 1/N - 1/(N+n),
  N^-0.25; the square root had the highest mean of the explained parts. P as a function of the inputs of the layer was worse than
  "first or later".
- **12:51, round 3 (part check).** 78 new networks (seeds 33, 34) with 1, 4, 16 and 64 new neurons. The fixed formula explains 90%
  (Fashion-MNIST), 90% (MNIST) and 59% (made-up numbers) of the differences; rank correlation inside a network 0.79; the choice it
  names has 95% of the best gain. It gives too little for layers of 64 neurons.
- **12:58, G from the training.** Five quantities of the training before were tried for G; the best is within a factor of two in
  57% of 195 networks. G is not found.
- **12:58, round 4.** The policy "formula" and a deeper start (8, 8, 8, 8) joined the part policies. Result over the 27 networks of the
  rounds 2 and 4, loss at the end in % of the loss of the network that never grows: formula 52.5, short trial of every layer 52.5,
  narrowest layer 52.9, directions wanted 54.1, wanted for every neuron 54.3, always the first layer 56.7, random layer 60.4.
- **13:05, other powers.** On all 1530 choices of the rounds 1 and 3 (after the check, so not a prediction): the square root
  explains 78% and is 3.1 times too low for layers of 64 neurons; a power of 0.1 is 1.5 times too low there and explains 74%.
- **13:13, round 5 (part budget).** Every growth may add half of the weights of the network; a plan splits them between the layers.
  The split by the formula gives one neuron at a time to the layer with the most gain for the weights it adds, which leads to
  N proportional to (P / c)^(2/3), with c the weights of one neuron. Result over 27 networks: short trial of the four plans 51.1,
  split by the formula 53.4, all to the narrowest layer 57.2, all to the first layer 58.9, every layer by the same part 59.1 (this
  plan used fewer weights, because whole neurons in the same part leave budget unused). On the made-up numbers "all to the first
  layer" is lower than the split by the formula.
- **13:27, finished.** Page checked in the browser: 5 figures, 7 tables, formulas rendered. 13 unit tests pass.

## What is not done

- growingnn itself did not run. The library is not changed.
- Only fully connected layers, only adding neurons, three seeds, short trainings.
- Removing neurons (too many) was not measured.

## 29 December 2026, 13:55 to 14:05: more formulas and a look at the literature, asked by the user

The user found "the narrowest layer" and the size formula too simple to present, and asked for formulas that give every layer a
score and every number of new neurons a score, built on the learning and forgetting formulas of the earlier reports; and for a
search of the papers: is there serious research on where and how much to grow, and is there a definite answer.

- **Round 6 (part letters).** No grown network was trained. The 195 networks of the rounds 1 and 3 were trained again to the moment
  before their growth (the loss matched the saved one), and the letters of the earlier formulas were calculated for every layer:
  D, L, F and the best d of report 045, q_r, q_kappa and C of Experiment 042. 16 formulas give a score to every choice; a letter a
  is chosen on round 1 from a short list; graded on round 3.
- **Result.** Order inside a network on the check: size and place 0.79; size, place and reach (D^0.25) 0.79; size, place and Wanted
  0.79; size and inputs for a neuron 0.76; learning of report 025 with the place 0.76; size alone 0.71; learning of report 045
  0.70; the best difference d of report 045 and L / F: -0.11. No formula is clearly better than size and place. The formulas for
  copies do not carry over: with outgoing weights of 0 there is no forgetting to weigh.
- **Literature (five searches, abstracts and summaries only, no paper read in full).** Serious and active, no settled answer:
  GradMax and Firefly (gradient of new neurons), Self-Expanding Neural Networks (natural expansion score; its authors call the
  problem largely unsolved after 30 years), TINY (an expressivity bottleneck of every layer from backpropagation, with the expected
  gain), NORTH* (orthogonality triggers), ROOTS (history of the training), MorphNet and AutoSlim (widths under a budget, with
  training), the Growing Wiki (overview). All use gradients or activations on data, or a search with training; no formula from the
  structure alone was found. Not tried here: the natural expansion score and the bottleneck of TINY.
- Not done: no unit test for the grading of the 16 formulas yet.

## 29 December 2026, 14:13 to about 14:50: a search through half a million formulas, asked by the user

The user: 1 / N is too simple to present; do not copy the GradMax style; use what we know about learning and forgetting; run a
huge number of formulas, keep the best three for every question, compare them with three papers in one figure, grow networks by
them, and write the report shorter with the three questions at its end.

- **Round 7, part features** (3 minutes, no grown network trained): about 25 more quantities for every layer of the 195 saved
  networks: the history of the training (how far the weights into and out of a layer moved since the start and in the last half),
  sizes and ranks of the weights, the outputs of the layer on 512 training examples, and two scores in the style of papers: the
  effective rank of the outputs (NORTH) and the expressivity bottleneck (TINY). GradMax is "wanted by the best n" of round 1.
- **Round 7, the search** (`exp047_search_of_formulas.py`, 15 seconds): score = size x up to five quantities with powers, 53
  quantities, five forms of the size part. 276,713 formulas with everything, 154,031 without gradients. Graded on round 1 for
  three questions, the best three of each graded on the check (the 78 new networks of round 3).
- **Results on the check.** Question 1 (gain of the named layer; the best layer 20.9): found 20.4, narrowest layer 20.2, NORTH
  18.9, GradMax 17.9, TINY 16.9. Question 2 (order inside a network): found 0.80, size and place 0.79. Question 3 (order over
  all networks and datasets): found 0.83, size and place 0.74, NORTH 0.61; tells what is worth more than 1% with 0.89 against
  0.84; within a factor of two 62% against 50%.
- **What the found formulas have in common:** how far the incoming weights of a layer moved since the start of the training
  (m_in), divided by the size of the outgoing weights. For question 3 also the last weights and 1 / loss, which stand in for G.
- **Round 8, networks that grow** (27 networks, four growths of 8 neurons; the formulas were written to
  search/formulas_that_grow.json before the run), loss at the end in % of never growing: found formula for question 1 51.3,
  size and place 52.5, short trial 52.5, found for question 3 52.7, narrowest 52.9, found for question 2 53.5, NORTH style
  55.9, GradMax style 60.3 (it chooses as "Wanted" does), TINY style 64.6. The found formula for question 1 is lower than size
  and place in only 12 of 27 networks: the lead of its mean comes from a few networks.
- **Round 9, learning minus forgetting** (84,240 formulas: a best product minus a weight times one quantity): level with the
  products on all three questions (20.4 / 0.81 / 0.85).
- **Round 10, three more seeds** (33 to 35, 189 runs, in policies_more_seeds/). All six seeds, 54 networks, loss at the end in %
  of never growing: found formula for question 1 51.6, size and place 52.5, short trial 52.7, narrowest 53.0, found for
  question 3 53.2, found for question 2 54.3. The found formula for question 1 against size and place: lower in 24 networks,
  the same in 17 (same layers chosen), higher in 13. Its mean is lower on both sets of seeds (51.3 and 51.9 against 52.5).
- **What a second training knows** (the gains of the same network with another seed, used as a score, on the check): question 1
  20.5 (found 20.4, narrowest 20.2), question 2 0.80 (found 0.80, size and place 0.79), question 3 0.88 and within a factor of
  two for 80% (found 0.83 and 62%). So the questions 1 and 2 are at the limit of these networks, and question 3 has room.
- **Report:** rewritten shorter (4 figures and 6 tables, were 6 and 8), ending with the three questions: what is known, what we
  have, a check. The generator prints the facts of the rounds 1 to 5 that the short text no longer uses; the unused code for
  them (tables of round 1 and 3, the budget figure, the digest of Experiment 042) is still in the generator.
- **Limits.** The found formulas are a result of a search, chosen on one set of networks and held on another of the same kind.
  The scores "in the style of" the papers are our short versions as a score for a layer, not the full methods. The natural
  expansion score of Self-Expanding Neural Networks was not computed.
