# To-do: found during the attention actions analysis

For later. None of this is part of the attention actions task.

- [ ] **Review where every existing action is offered.** Today each action is offered wherever it is possible, not where it makes sense: the pool has 21 to 872 candidates after 12 actions (measured). Write a rule per action, and measure the pool before and after. First to check: the residual linear layer (59% to 79% of the pool in the TinyStories runs), the sequential linear layer (two linear layers in a row are one), norm and dropout after every layer.
- [ ] **Norm in more places.** RMSNorm, and a norm in front of one branch only. Needed when many branches are stacked.
- [x] **Rotation of positions (RoPE).** Done on 23 December 2026: the attention step turns its query and key by their positions . A bias by distance measured a little worse and costs parameters.
- [ ] **Fewer candidates after a new step.** Every layer a new step adds is a new place for the residual linear layer and the sequential linear layer, and the search scores every candidate. A first part is done (23 December 2026): the query and the key of a head are not layers to the other actions, so one attention step takes the pool of a small TinyStories network from 93 to 117 candidates and not to 163. Still open: a feed-forward step adds 52 (its two layers are ordinary layers), and the pool keeps growing with every step.
- [ ] **Attention for images.** The attention step is offered only for sequences; the turning by position is written for one axis of positions.
- [ ] **The width probe widens a query and key that are as wide as the stream.** It then enlarges them together with the stream, which changes the output. The attention step avoids it with a fixed head width; attention written by a user (the attention start of Experiment 024) still has it.
- [ ] **Refinements of attention.** Norm on query and key, fewer key heads than query heads.
- [ ] **A way back.** `DelLayer` cannot remove an activation, a gate, scores or a position table.
- [ ] **Change the kind of an existing activation.** Low value, the kinds are close.
- [ ] **Harden a blend.** Set `a` to 1 and drop the extra number once training has opened the activation.
- [ ] **Late searches choose between candidates that the score cannot tell apart.** Experiment 044 (report, Table 5): in the last three searches of the convolution runs the tenth candidate was at most 0.007 behind the first, every candidate was tried once, and only the best 4 are measured again. In one run the attention step was at place 6 of 193, 0.002 behind the first, and was never chosen; that run ended about 0.25 higher than the two seeds that took it. Ideas: measure more than 4 again when the scores are this close, or give fewer candidates more short trainings.
- [ ] **The score does not see neutral actions.** Every new action starts by changing nothing; a short score reads that as "no action". Ideas: a longer score for new kinds, or short lists of atoms offered as one candidate.
- [ ] **Changing the number of positions.** No action makes an image or a sequence shorter (stride, pooling).
- [ ] **Loops over positions.** Mamba, xLSTM, RWKV, Qwen3.5's linear attention. Out of reach: the capture unrolls the loop.
- [ ] **DeepSeek at tiny size.** The probe could not build V2 or V3; try again when the census is rerun.
