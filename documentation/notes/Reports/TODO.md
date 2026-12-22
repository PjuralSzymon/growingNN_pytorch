1. [  ] Generators of actions are missing implementation with safeguards against creating layers that are too large.
2.  [  ] Residual and sequential actions currently do not support convolutional layers as input layers.
3.  [  ] Adding linear layers have no check to edit only LInear layers it only cahnges not convolutional but there can be others in bigger modules 
4.  [x] Action generation is not general enought we are specifying very specific types of conenction and cahnges beetwen very specific types what about more general types or very specific types like dropout , norms and so on ( Remove EDITABLE_MODULES)
5. [x] Detecting if a layer is hidden is badly written
6. [  ] Generating seimualiton dataset is depracated and need more reaserch 
7. [  ] Monte Carlo 2: UCB1 cannot tell candidates apart. Scores are accuracies about 0.50-0.58 that differ by 0.01-0.03, while the legacy exploration term C*log(N)/n is about 3.9 at 50 candidates, so visits are handed out in turn. Normalize the reward at each node (gain over the parent, divided by measurement noise, or min-max among siblings), use the sqrt form (MCTS_UCB1_USE_SQRT=True) and tune C on that scale. Check offline first on the Experiment 013 Phase 15a measurements (16 arms x 3 measurements x 5 settings, real result known).
8. [  ] Monte Carlo 2: the search budget is too small for UCB1 to exploit: 24 s per candidate at 16-25 s per measurement is about 1 visit each. UCB1 needs many more visits than candidates. Give about 75-100 s per candidate (3-4 measurements) and drop Dropout and shrinking actions from the candidates.
9. [  ] Monte Carlo 2 depth is unfair to shallow nodes: a grandchild continues from the trained child model, so it is measured after twice the simulation epochs and its raw accuracy is not comparable with the child's own score. Its mean also mixes good and bad random follow-ups. Score every node by its gain over its parent and back up the best continuation (max) instead of the mean of all. Verify the training-length bias on Phase 12/14 simulation files first.
10. [  ] Scoring setting from Experiment 013 Phase 15a: 10 scoring epochs on 10% of the training data ranks candidates best (Spearman 0.77-0.79 against the mean of the last 5 real epochs); 15 epochs is worst. Use it in the next full-growth run.





# Generalization follow-ups (torch.export, any layer type)
1. [ ] User guide to model capture: which models export, what an export error means and how to fix it. Update the pages that still describe `fx.symbolic_trace` (Torch.fx, Training loop, Actions, Registry, Residual Conv Action, Node analysis, Layer resize).
2. [ ] Keep a submodule that cannot be exported (value-dependent `if`) as one closed node instead of failing the whole import.
3. [ ] Models with several or keyword inputs (`input_ids`, `attention_mask`): `TracedModel` holds one input shape and dtype.
4. [ ] Helpers that still call `fx.symbolic_trace` on a plain `nn.Module`: route them through `TracedModel`. Same for most regression scripts.
5. [ ] Text generation from a grown model needs a KV cache; decide how grown models are exported for generation.
6. [ ] Task: let a user pass their own loss or metric (or a whole task) next to `ClassificationTask` and `NextTokenTask`.
7. [ ] Check every action's initialization with a before/after test in evaluation and training mode.
8. [ ] Convolutions: LFM- and Qwen3.5-style short convolutions are edited since 9 December: the capture reads a parameter reshaped back to its own shape (`w.squeeze(1).unsqueeze(1)`) directly, so `WidenConv` offers fewer groups, and causal convolutions grow their kernel on the past side (Qwen3.5: 4 -> 6; LFM3's kernel 7 is already `WIDEN_CONV_MAX_KERNEL_SIZE`). Left: more channels for a depthwise convolution (it has no width of its own; the width comes from `in_proj`, whose output is split in three, and `max_channels` is 256 while LFM3 has 2048); conv inserts still build `Conv2d` on 4-D activations only; widening before a depthwise convolution leaves its `in_channels`/`out_channels` stale. The census was rerun on 9 December (`exp016_action_census/v6`); report 016 shows WidenConv on LFM3 (13) and Qwen3.5 (36).
9. [ ] `TracedModel.param_count` misses weights used through function calls, so the parameter score is too low for such models.
10. [ ] Hand-kept lists left: `_SUM_TARGETS`, the norm choice per class, the activation/norm lists in `node_analysis.py`, `_TORCH_FUNCTIONS`, and in `model_export.py` `_CASTS` and `_ORDER_KEEPING_RESHAPES` (9 December).
11. [ ] Growing a width that a norm averages over (LayerNorm, RMSNorm) changes the output. The residual block duplicate keeps the output since 9 December (its copy's last layers before the sum start at zero) and is offered on RMSNorm blocks (Qwen2.5, Qwen3.5). Left: it is not offered where a block ends in a module that cannot start at zero, GPT-2's `Conv1D` (a Hugging Face class, found as a layer by role but not by `WEIGHTED_LAYER_TYPES`) and LFM3's RMSNorm after the last layer (an RMSNorm gives zero for zero, so zeroing the layer before it would do); and a copy that ends in an activation other than ReLU (GELU after the sum) is not exact. The CIFAR-10 regression grows with the duplicate: rerun it before merging.
12. [ ] Layers written as functions (`get_attr` + `matmul`) are resized but not offered to insertion or delete actions.
13. [ ] The probe input of `TracedModel.create` uses the global random generator, and candidate order follows the capture, so a seed does not replay `main`'s run. Use a seeded generator and a capture-independent order.
14. [ ] A gated MLP's width is listed once per producing layer (two identical candidates).
15. [ ] Scale: candidates grow with the square of depth; every candidate deep-copies the model; repeated blocks should give one action; size limits are absolute (`MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE` blocks every LLM-sized layer); role analysis could run on `meta` tensors.
16. [x] DelLayer removes only the module it names (9 December): a norm, dropout or activation hands its input to its readers, even at the end of a residual branch; a layer leaves a sum only when it is the whole branch; a layer as wide as its input (GPT-2's `attn.c_proj`) is offered even when the layer before it is wider; a layer that ends a longer branch and changes the width (an MLP's `down_proj`) is not offered, `ResidualBlockAction` removes whole branches. The capture also skips casts that change nothing, so Hugging Face RMSNorms are module calls. A module called in more than one place is deleted from one place (`DelLayer([module, call])`, `delete_one_call`) and stays for the others.
17. [x] Rerun the census on the current code (`pipenv run python -u experiments/llm_exp016_action_census.py`, about 15 minutes on the CPU, with no GPU training running) and regenerate report 016; then write its Part 2 conclusions from the data.
18. [ ] `residual_block.py` is hard to follow: `ResidualBlockOperation` with `DuplicateBlock`, `RemoveBlock` and `MergeBlocks`, the `_OPERATIONS` table and `ResidualBlockAction` in one file (user review, 9 December). Simplify when the residual block action is next changed.
19. [ ] With shrinking on, DelLayer now also offers norms, activations and dropouts (ResNet-18: 10 -> 51 candidates), so a search budget is split among more candidates. Check in the next run with shrinking whether these deletions are ever chosen.

# Quasi-identity: experiments and a possible switch (future task, added 11 December)
Background: conv channel widening used the quasi-identity from `06af924` and the CIFAR-10 regression fell from about 81% to 64%. `WidenConv` now grows the way `main` did (old weights kept, new channels with the default initialization, read with zero weights, output exactly the same) and the regression is back at 81.2% and 81.5% (seeds 1 and 2). Measurements and the bug story: `documentation/notes/Reports/cifar10-regression-action-analysis.md`.

1. [ ] Experiment: for everything that still uses the quasi-identity, compare it with the `WidenConv` way (`add_features_to_layer_output`), right after the action and after training, over several seeds, on a dense network, a conv network and the TinyStories language model. Places that use it today:
    - `AddNeurons` and `DelNeurons` (`resize_layer_output` -> `reproject_axis` -> `get_reshsper`);
    - new layers from `layer_Factory.py` (`fill_with_eye_stretch`), used by the add-layer actions;
    - the residual block duplicate (`quasi_identity_copy` in `residual_block.py`).
2. [ ] Decide per place, from the numbers, whether to switch. First measurements (10 December, small networks, 2-3 data orders): on a width that a norm averages over (the language model's residual stream through RMSNorm) the quasi-identity is better (loss 3.60 against 3.80); on other widths both end the same at ratio 1.5; growing by a whole factor (2.0) with the quasi-identity leaves exact copies that never separate. So a switch may need to depend on what reads the width, not be the same everywhere.
3. [ ] `DelNeurons` cannot use "zero readers" (it removes features): look at what it should do instead (drop the least used neurons, or keep the quasi-identity).
4. [ ] Four tests in `tests/unit/core/hf_language_models_test.py` (`test_widths_that_no_norm_reads_grow_without_changing_the_output`) expect `AddNeurons` to keep the output exactly; they fail since `06af924` and CI skips them (no `transformers`). Settle them with the decision in point 2.
5. [ ] If nothing uses the quasi-identity afterwards, remove `growingnn/utils/quaziIdentity.py` and the `clear_reshepers_cache` calls in the trainer and the search algorithms.

# Action that adds attention (future task, added 11 December)

Why: the search can widen a convolution's kernel, but no action adds attention, so a grown language model has attention only when its starting network has it. In Experiment 018 stage 2 (fixed networks of about 380,000 parameters) attention in the last two blocks lowered the validation loss from 2.048 (best convolution-only network) to 1.998, and to 1.921 with learned positions.

Short design:

- **What it does.** Adds one causal self-attention step as a new residual branch on the token stream: `x + out_proj(attention(q_proj(n), k_proj(n), v_proj(n)))` with `n = norm(x)`. One head, the stream's width, no bias, as `CausalAttention` in `experiments/exp021_tinystories_growth_settings.py`.
- **Where.** One candidate for each place on the residual stream where the data is (batch, sequence, width): after the embedding and after each residual sum. Only in networks that read a sequence.
- **Initialization (keeps the output).** The new part enters through an addition, so `out_proj` starts at zero and the network computes exactly the same function in training and evaluation mode. `q_proj`, `k_proj` and `v_proj` get the default initialization, so `out_proj` gets a gradient from the first step. The new norm is a copy of the kind the neighbouring steps use, with weight ones.
- **Causal.** When the network is causal (the library already knows this from its convolutions), the attention is causal too. It must never read a later token.
- **Cost.** 4 × width² parameters plus the norm (width 64: about 16,400).
- **Learned positions.** A second, separate small action: add a position embedding to the token embedding, starting at zero (output unchanged). Without it the attention cannot tell how far back a token is.
- **API.** One switch in `gnn.Actions` (for example `attention=True`), off by default until the experiment below is done.

To do:

- [ ] Write the action in `growingnn/actions/`, following the shape of the layer-adding actions there.
- [ ] Check that the existing actions handle the new nodes: `AddNeurons` on the stream width (it must also resize `q_proj`, `k_proj`, `v_proj`, `out_proj`), `DelLayer`, the block duplicate.
- [ ] Unit tests: the output is unchanged right after the action in both modes; the parameter count grew; `out_proj` gets a non-zero gradient; changing a later token does not change an earlier output.
- [ ] Experiment: grow from the convolution-only start with the action on, against the attention start of Experiment 018 stage 3. Does the search choose it, when, and does the grown network reach the attention start's loss?

# Filter that removes small actions when growth has stalled (idea, added 11 December)

Only an idea to check in the future. Not decided, nothing to implement now.

Why: in Experiment 021 (stage 3, the stopped 300-epoch run from 8,328 parameters) the network stayed near 20,000 parameters after generation 2. The candidates' scores were almost tied (best and median about 0.004 apart in loss), about 80% of the candidates were a small extra linear layer of 20 to 90 parameters, and the search chose such a layer in 20 of the next 23 generations. The action that adds real size (widening the main width, about 8,000 parameters) was never chosen again.

The idea: an action filter (as on the filtering branch) that looks at the run's history. When the network has not progressed for some generations, it removes the candidates that add only a small number of parameters, so the search has to choose among the larger ones.

Open questions before any code:

- [ ] What "not progressing" means: the validation loss fell by less than some amount over the last N generations, or the parameter count grew by less than some share.
- [ ] What "small" means: an absolute number, or a share of the current parameter count (for example under 1%).
- [ ] Is it a limit that forces a result? It makes the network grow whether or not the scores say so. Compare with fixing the cause instead: scores that can tell the candidates apart (longer scoring, repeated measurements) and fewer near-identical candidates.
- [ ] Experiment: the same start and seed with and without the filter. Does the grown network end with a lower loss, or only with more parameters?

# Documentation website cleanup
1. [ ] The docs (vault `documentation/obsydian/growingNN/`, every page is published) are getting messy: go over every page and keep only user documentation; move plans and notes to `documentation/notes/`.
2. [ ] Pages out of date with the code: `Layer resize.md` (describes the removed `layer_resize.py`), `Del neurons Action.md` (the same file), `Node analysis.md`, and every page that still describes `fx.symbolic_trace`.
3. [ ] Decide if `Candidate Simulation Algorithms.md` and `Simulation Search Common Steps.md` are docs or notes (written from an experiment's point of view).
4. [x] Decide if the `tests/regression/` pages belong on the website: removed with the old regression scripts.
5. [ ] One clear structure and entry page (`General.md`): how to install, train with `import growingnn as gnn`, what the actions do.

# Nice to haves/Ideas
1. [ ] It would be nice to also add posibility to change the default type on which we are working for example somone created a block called FeedForward and wants to operate on this as a deafult layer used to grow not nn.Linear for example in LLMs it can ba a single transormer block 
2. [ ] Actions need deeper research in terms of what configuration can be best for global use, for example how to configure weight initialization range for non-zero residual layers.
3. [ ] I didn't use the growingNN orginal appraoch to delete layers I didn't use the Q identity because I thought it will be more benefitial to not use it so when we delet layer we delete only those for which the shapes will much so no additional reshaping is needed thsoe two aprpaoch with QI and more deletion can be reaserched some day. 
4. [ ] Analyze the Learning Rate Scheduler there is a risk that the current config is not stable 
5. [ ] Add supportr for adding droput / avg pool maybe generalization of seq and res actions to be parameterized with layer type 
6. [ ] Downsampling action (low priority). No action creates a stride or a pooling layer today: every convolution action adds a stride-1 layer, so all feature maps stay at the input size (32x32 on CIFAR) until the final global average pooling, and a network with resolution stages cannot be reached from the small starter. Standard networks halve the map two or three times, which gives later layers a larger view of the image and makes wide layers cheap. Evidence: a random-growth run with 5,388k parameters reached 85.7% test on CIFAR-10 (98.3% training), while ResNet-20 reaches about 91% with 270k (published). Idea: an "add downsampling" action, so the search decides if and where. A 2x2 average pooling placed directly before the global average pooling keeps the output unchanged (an average of averages over equal blocks), and layers added after it later work on the smaller map; a stride-2 convolution is the other option but does not keep the function. To check first: whether the graph tools and the residual, sequential and widening actions handle layers at two resolutions (a residual link across a pooling needs its own pooling). Related to idea 5.
7. [ ] 


# AddNeurons: how different the copies are
1. [ ] **A Change that depends only on the structure of the network, not on data.** Today the small test of `best_difference_for` (`growingnn/actions/utils/best_difference.py`) runs the first 100 validation examples through the network, once with exact copies and once with copies that differ by 0.1, because forgetting comes from how the bent activations react at real inputs. Wanted: the same number from the network alone. Checked on 21 December 2026 on saved networks of Experiment 024: the weights alone give the same Change for every layer (a doubled layer always 71%), random inputs make the difference about 40% too small for pictures (right only where the data itself looks random), and one example is far too noisy. An idea to try: what the layer's inputs look like (for example the running statistics of a normalization before it) instead of examples. A start: Experiment 024.3 calculated the forgetting of one dense layer from its weights and one pass over the examples (0.99 to 1.02 times the measured one). Its script and the note with the derivation, `learning-forgetting-formulas-for-experiments.md`, are in the commit c88ebf4.

