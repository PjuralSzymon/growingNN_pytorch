---
name: clear-experiment-reports
description: How an experiment report in this project should read - a short story that says what we test, goes through the checks one question at a time with a figure and a plain answer, and ends with a short summary of what it brings. Use when writing, restructuring, shortening or reviewing a report in documentation/website/content/experiments/, when writing or changing its generator in documentation/website/scripts/, when adding new results to a report, and when choosing which figures, tables and sections a report needs.
---

# Clear experiment reports

## The idea

A report tells a story to someone who was not there: what we wanted to know, what we checked, what
each check showed, and what we take from it. The reader should get the point from the headings, the
figures and the answers alone, and never have to ask "why is this here?" or "so is it used or not?".

Good examples to read before writing: Experiments 014, 015 and 016 in
`documentation/website/content/experiments/`. Copy how they read, not their exact sections. The
shape below is a starting point; an experiment that needs something else gets it, as long as it
stays a clear story.

## The shape

1. **Context**: a few sentences. The problem and what this experiment checks. If the reader must
   know one thing before trusting the numbers (for example a single seed), add one short note.
2. **Setup**: first what *this* experiment does (what is compared, on what data, how many runs),
   and only then the background from earlier experiments that explains why. Settings go in a table.
3. **The checks**, the middle of the report. Each one is a small loop:
   - a question, in the heading or as a "What we check" line;
   - the figure or table that answers it;
   - a direct **Answer** in bold ("yes", "no", "X was best"), then the few sentences that explain it.
4. **Summary**: a few bullets or one small table with a few sentences, covering the *whole*
   experiment, not only its last part. It says whether the new thing is better or worse than what we
   had, or what it brings.
5. **How it works**, optional, after the summary: an explanation of a method the reader may have
   forgotten, with a picture or a small example when that helps.

Use only as many sections as the story needs. A simple experiment can be Setup, Training and
Summary; "Part 1, Part 2" are for an experiment that really has parts.

## When one step leads to the next

In an experiment with stages, the links between them matter as much as the results:

- A stage opens with why it exists: what the previous one decided, and what is compared now.
- It closes with what was chosen, what was dropped, and **exactly what goes on** to the next stage.
  If nothing does, say so and say why the stage was still worth running.
- Name a stage after what is compared ("building block type"), not after an internal term or key.
  Steps that answer one bigger question belong under one heading.

## Keep it short

- **Every figure and table must add something.** If two show the same thing, keep the clearer one.
  Put the most important one first in its section.
- **Show the current state, not the road to it.** Intermediate fixes, reruns and old versions of the
  code stay out, unless comparing them is the question of the report.
- **Stay inside this experiment.** Earlier ones may be mentioned as background; later ones never.
- **Leave out** sections that repeat or pad: Limitations, Room for improvement, Data, Next
  experiments. A limit that changes how to read a result goes next to that result, in one sentence.
- **No script or result paths** in the text or captions; keep them in the generator and the data
  snapshot.

## Make it easy to understand

- Plain words and short sentences. Explain a term the first time it appears, and use one name for
  one thing everywhere.
- A figure must make sense with its caption alone: what is drawn, what the axes, colors, line styles
  and units mean, and how the shown items were chosen (all of them, a random sample, which seeds).
- After a figure, say what it *means*, not only which numbers are in it: "widening early was the
  best action the search could choose, and Moderate led the search to it most often".
- Keep one color per compared thing through the whole report.
- Compare runs fairly: several finished runs on both sides where they exist, not one that stopped early.

## Stay honest

- Every number comes from recorded results. Check each claim, also words like "all", "never" and
  "only", against the data again after editing the text.
- Say how strong the evidence is: how many seeds, whether the difference is bigger than the spread
  between them, and whether a cause was tested or is only likely.
- **A negative result is a full result.** Say early and plainly that the idea did not work, show by
  how much, try to show why, and say what happened to it (dropped, kept aside).
- Short does not mean hiding. Shortening may remove repetition, never a result that speaks against
  the conclusion, or the warning box that `core-changes-need-an-experiment` asks for.

## Before saying it is done

1. Read only the headings, answers and summary. Do they tell the whole story?
2. For each figure, table and paragraph: would the reader miss it? If not, remove it.
3. Is every choice followed by what it was used for?
4. When the report has a generator, change the generator and regenerate, so the next run does not
   undo the edit. Then open the page and check that the figures, tables and notes render.

Related skills: `generation-aligned-charts` for training charts, `live-experiment-results` for a
report of a run that is still going, `do-not-force-experiment-results` for which numbers to show.
