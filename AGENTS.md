# GrowingNN project guide

## Project overview

GrowingNN is a PyTorch project that trains a model while evolving its architecture. The core implementation is in `growingnn/`; changes there should follow the algorithm below.

```text
Algorithm 1 Training algorithm.
1: Input: Dataset
2: Output: Model
3: Initialization:
4:     SimSet <- Create simulation set
5:     Model <- Create a model with basic structure
6:     for each generation do
7:         GradientDescent(Model, Dataset, epochs)
8:         if canSimulate() then
9:             Action <- MCTS.simulation(Model)
10:            Model <- Action.execute(Model)
11:        end if
12:    end for
```

## Main folders

- `growingnn/` — the algorithm: model/configuration, generation training, simulation/MCTS, graph actions, and `torch.fx` graph tools.
- `experiments/` — experiment definitions and scripts that run configured training studies.
- `documentation/` — the website: user documentation (the Obsidian vault `obsydian/growingNN/`, every page is published) and experiment reports with their data/charts. Internal plans, to-dos and progress notes go in `documentation/notes/`, which is not published.
- `tests/` — unit, integration, and regression checks for the implementation. When a feature is finished (its experiments and reports are done and the PR comments are answered) and the branch is ready to merge, run `tests/regression/training/cifar10_growth_regression.py` and compare it with its reference results, to make sure the branch does not make growing worse.
- `growingnn_board/` — experiment board UI and support code for inspecting runs.
- `scripts/` — helper scripts for repository and experiment workflows.
- `article/` — article or paper material related to the project.
- `testResults/` — test result artifacts.

## Experiments and reports

Add and run experiment scripts in `experiments/`. A script and its report share one number: `exp022_difference_of_copied_neurons.py` belongs to `experiment-022-learn-more-and-forget-less.md`, and further scripts of the same report are `exp022_1_...`, `exp022_2_...`. A new experiment takes the next free number, and its report goes into a group in `documentation/website/content/experiments/groups.json`. The numbers used before 29 December 2026 are in `documentation/notes/experiment-numbers.md`. Experiments, scripts and integration tests use growingnn only through its public API (`import growingnn as gnn`, see `growingnn/api.py`); when something is missing, propose an API change instead of importing internals. `experiments/createsummary.py` processes run output into summaries. Website content and chart-generation scripts live in `documentation/website/scripts/` (for example, `generate_content.py` and `generate_experiment_005_charts.py`). Published report pages are in `documentation/website/content/experiments/`; reusable snapshots are in `documentation/website/data/experiments/`, with generated charts in the website assets.

A typical report should include:

- A short purpose and the research question(s).
- Tested and fixed parameters, plus links or paths to the run script and result data.
- Measured charts with labeled axes and a caption directly below each chart.
- Grouped result tables and a concise explanation of important training-history patterns.
- Limitations, including incomplete runs or seed variation where relevant.
- Evidence-based conclusions and useful next experiments.

Keep claims traceable to recorded results; distinguish training from validation measurements and explain how the reported data was selected or grouped.
