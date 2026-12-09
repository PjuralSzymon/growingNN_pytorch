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
8. [ ] Convolutions: LFM-style short convolutions (weight reshaped before the call, causal) cannot grow groups or kernel. Confirmed on LFM3-1.7B (census v3, 9 December): 13 depthwise `aten.conv1d` calls (groups 2048, padding 6, output sliced to stay causal) are recognized as convolutions, but each weight is `squeeze` then `unsqueeze` of the parameter, so `convolution_nodes` skips them and `WidenConv` offers 0 candidates. Fix: follow the weight through shape-only ops back to its parameter (then fewer groups and more channels can work; no kernel growth on causal convs), rerun `experiments/llm_exp016_action_census.py` and regenerate report 016; conv inserts still build `Conv2d` on 4-D activations only; widening before a depthwise convolution leaves its `in_channels`/`out_channels` stale.
9. [ ] `TracedModel.param_count` misses weights used through function calls, so the parameter score is too low for such models.
10. [ ] Hand-kept lists left: `_SUM_TARGETS`, the norm choice per class, the activation/norm lists in `node_analysis.py`, `_TORCH_FUNCTIONS`.
11. [ ] Growing a width that a norm averages over (LayerNorm, RMSNorm) changes the output; the residual block duplicate is not offered on RMSNorm blocks.
12. [ ] Layers written as functions (`get_attr` + `matmul`) are resized but not offered to insertion or delete actions.
13. [ ] The probe input of `TracedModel.create` uses the global random generator, and candidate order follows the capture, so a seed does not replay `main`'s run. Use a seeded generator and a capture-independent order.
14. [ ] A gated MLP's width is listed once per producing layer (two identical candidates).
15. [ ] Scale: candidates grow with the square of depth; every candidate deep-copies the model; repeated blocks should give one action; size limits are absolute (`MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE` blocks every LLM-sized layer); role analysis could run on `meta` tensors.
16. [ ] DelLayer on the last module of a residual branch removes the whole branch, but is named after the module.
17. [ ] Rerun the census on the current code (`pipenv run python -u experiments/llm_exp016_action_census.py`, about 15 minutes on the CPU, with no GPU training running) and regenerate report 016; then write its Part 2 conclusions from the data.

# Documentation website cleanup
1. [ ] The docs (vault `documentation/obsydian/growingNN/`, every page is published) are getting messy: go over every page and keep only user documentation; move plans and notes to `documentation/notes/`.
2. [ ] Pages out of date with the code: `Layer resize.md` (describes the removed `layer_resize.py`), `Node analysis.md`, and every page that still describes `fx.symbolic_trace`.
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
