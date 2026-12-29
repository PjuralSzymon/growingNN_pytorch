This page lists defaults in `growingnn/core/config.py`. Other modules import this file as `growingnn.core.config` or `import growingnn.core.config as config`.

### Why a central config

One file keeps numbers for init ranges, cache limits, which module types count as editable, and logging flags. [[Logger]] reads the log-related keys here. [[Layer Factory]] reads `ADDING_RES_LAYERS_WEIGHT_INITIALIZATION_RANGE` and `RES_CONV_TO_LINEAR_GLOBAL_POOL_TYPE`. [[Quasi identity]] reads `FLOAT_TYPE`, `RESHEPERS_CACHE_*`, and uses the same float type for cached arrays.

### Main symbols

`FLOAT_TYPE` is `numpy.float32` at line 6.

`RESHEPERS_CACHE_MAX_SIZE` is `10` at line 10. `RESHEPERS_CACHE_MAX_MEMORY_MB` is `100` at line 11. `RESHEPERS_CACHE_ENABLE_MONITORING` is `True` at line 12. These feed `RESHEPERS` in [[Quasi identity]] (`growingnn/utils/quaziIdentity.py` lines 50 to 54).


`RES_CONV_TO_LINEAR_GLOBAL_POOL_TYPE` is the string `"max"` at line 13. Allowed values in code are `"avg"` or `"max"`. Used in `ConvFactory.create_zero_conv_before_linear` in `layer_Factory.py` lines 103 to 110.

`EDITABLE_MODULES` is a list `[nn.Linear, nn.Conv2d, nn.Conv1d, nn.Conv3d]` at line 17. [[Torch.fx]] uses it in `ModuleClassifier.is_editable_module` to decide which `call_module` nodes count as editable. `PASSTHROUGH_MODULES`, `PASSTHROUGH_FUNCTIONS`, and `PROPAGATION_RESIZABLE_MODULES` feed `node_analysis.py` and `layer_resize.py`.

`MAX_POSITIONS_FOR_ATTENTION` is `1024`: [[Add Res Attention Action]] is not offered for more positions. `ATTENTION_HEAD_WIDTH` (`16`) is the width of the query and key of a new attention head. `FEED_FORWARD_WIDTH_RATIO` (`4`) is how many times wider than its input the inner layer of [[Add Res Feed Forward Action]] is.

Logging block: `ENABLE_LOGGING` `True` line 18. `LOG_LEVEL` `"DEBUG"` line 19. `LOG_TO_FILE` `True` line 20. `LOG_FILE_NAME` `"growingnn.log"` line 21. `LOG_FILE_MAX_BYTES` `100 * 1024 * 1024` line 22. `LOG_FILE_BACKUP_COUNT` `9` line 23. Rough cap near 1 GB total with one active file plus backups.

### Running config

`RunningConfig` in the same file holds per-run training and search wiring. Users do not build it: `gnn.train_generations` in `growingnn/api.py` builds one from its arguments (a torch optimizer, `Cosine`, `BoltzmannSearch`, `MonteCarlo`, `Score`, `SimulationSet`, `Actions`, `Board`) and passes it to `train_generations` in `growingnn/training/trainer.py`. Older experiment drivers still build it themselves.

Training fields: `generations`, `epochs`, `lr_scheduler`, `stopper`, `criterion`, `device`, `simulation_set_size`.

Search fields: `simulation_alg`, `simulation_scheduler`, `simulation_score`, `sim_train_loader` / `sim_val_loader` set via `set_simulation_loaders`.

Action enable flags (default all `True` in `__init__`):

| Group | Attributes |
|-------|------------|
| Grow | `ACTIONS_ENABLE_ADD_RES_LAYER`, `ADD_RES_CONV`, `ADD_SEQ_LAYER`, `ADD_SEQ_CONV`, `ADD_SEQ_DROPOUT_01/02/05`, `ADD_NEURONS_11/15/20`, `ADD_RES_ATTENTION`, `ADD_RES_FEED_FORWARD` (these two are off by default and are not turned on with the other grow actions) |
| Shrink | `ACTIONS_ENABLE_DEL_LAYER`, `DEL_NEURONS_01/05/09` |

Helpers: `update_grow_actions(bool)` and `update_shrink_actions(bool)` flip whole groups. `registry.py` reads these flags when building the move list.

Constants of the default search, [[Boltzmann Search]]: `BS_MAX_ROLLOUTS`, `BS_ROLLOUTS_PER_ACTION`, `BS_VISIT_PATIENCE`, `BS_VISIT_DECAY`, `BS_TEMPERATURE`, `BS_EXPLORE_WEIGHT`, `BS_PRESCORE_WEIGHT`, `BS_SCORING_EPOCHS`.

MCTS constants on the module: `MCTS_UCB1_C`, `MCTS_ROLLOUT_DEPTH`, `MCTS_ROLLOUT_EPOCHS`, `MCTS_UCB1_USE_SQRT`, `MCTS_PROPAGATE_ROLLOUT_VALUE`. `RunningConfig(mcts_ucb1_c=..., mcts_rollout_depth=...)` sets the first two for one run (`gnn.MonteCarlo(ucb_c=..., rollout_depth=...)`); left out, the module values are used.
