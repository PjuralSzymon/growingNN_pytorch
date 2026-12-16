# To-do: found during the attention actions analysis

For later. None of this is part of [the attention actions task](attention-actions-analysis.md).

- [ ] **Review where every existing action is offered.** Today each action is offered wherever it is possible, not where it makes sense: the pool has 21 to 872 candidates after 12 actions (measured). Write a rule per action, as design 1 does for the activation, and measure the pool before and after. First to check: the residual linear layer (59% to 79% of the pool in the TinyStories runs), the sequential linear layer (two linear layers in a row are one), norm and dropout after every layer.
- [ ] **Norm in more places.** RMSNorm, and a norm in front of one branch only. Needed when many branches are stacked.
- [ ] **Rotation of positions (RoPE) and bias by distance.** Needed to reach Llama, Qwen and Gemma blocks exactly. A variant of Add Scores.
- [ ] **Refinements of attention.** Norm on query and key, fewer key heads than query heads.
- [ ] **A way back.** `DelLayer` cannot remove an activation, a gate, scores or a position table.
- [ ] **Change the kind of an existing activation.** Low value, the kinds are close.
- [ ] **Harden a blend.** Set `a` to 1 and drop the extra number once training has opened the activation.
- [ ] **The score does not see neutral actions.** Every new action starts by changing nothing; a short score reads that as "no action". Ideas: a longer score for new kinds, or short lists of atoms offered as one candidate.
- [ ] **Changing the number of positions.** No action makes an image or a sequence shorter (stride, pooling).
- [ ] **Loops over positions.** Mamba, xLSTM, RWKV, Qwen3.5's linear attention. Out of reach: the capture unrolls the loop.
- [ ] **DeepSeek at tiny size.** The probe could not build V2 or V3; try again when the census is rerun.
