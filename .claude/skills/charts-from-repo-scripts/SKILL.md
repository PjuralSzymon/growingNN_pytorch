---
name: charts-from-repo-scripts
description: Every chart or result image shown to the user, in a report or only in a discussion, must be drawn by a Python script in documentation/website/scripts/ that belongs to the experiment. Use whenever you are about to draw a chart, plot or table image from run results or from a replay/simulation of them.
---

# Charts from repository scripts

## The rule

No result image may come from code outside the repository. Every chart, whether it goes into a report or is only
shown in a discussion, is drawn by a script in `documentation/website/scripts/` that belongs to the experiment it
is about, so anyone can rerun it and get the same picture.

- Report charts: `generate_experiment_<NNN>_charts.py`.
- Analysis and discussion charts of the same experiment: `generate_experiment_<NNN>_analysis_charts.py`.
- Never scratchpad scripts, one-off scripts in another folder or repository, hand-typed numbers, or HTML widgets
  for results. A one-off script can hold mistakes nobody can find or rerun.
- Running the script many times is fine. To change a chart (another line, another setting, another seed), edit the
  chart's function in the script, rerun it, and show the new image in the chat. A chart that is only for the
  discussion still lives in the script; it just is not added to the report.

## How

1. **Add each new chart as a function in the experiment's script**, and add it to the script's chart list. A
   command-line argument picks one chart, e.g. `python documentation/website/scripts/generate_experiment_019_analysis_charts.py seed1-target`.
   With no argument, the script draws all of them.
2. **Write the images to `documentation/website/app/public/assets/experiments/`** with the experiment prefix
   (`019-...png`), and the numbers behind them to `documentation/website/data/experiments/`.
3. **Print the numbers that each chart draws**, so the console output can be checked against the picture.
4. **Only read run files.** Never import or change code that a running experiment uses. Simulations use the real
   classes from `growingnn/` (for example `GroupBanFilter`).
5. **If a simulation replays a real run, check it.** With the run's own setting, it must give back the run's real
   numbers; the script stops with an error if it does not.
6. **After running it, tell the user the exact command** and the image path, and send the image.

## Keeping charts honest

- **Draw a real line from the run files with the same name it has in the report.** Do not rename it.
- **Label every simulated or replayed line "(simulated)"** and say which run's lists it uses.
- **Compare a filtered line only with lines that come from the same network.** When a line comes from another run
  (another network), say so in the legend.
- **Add only the lines the user asked for.** An extra line that rescales the axis needs a clear name and a reason.
