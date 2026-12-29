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

## Who reads it

Every report has two readers, and one text serves both:

- **A person with very little background** understands it after some time.
- **An expert**, such as a professor, finds the answer or checks a number in a short time.

Aim for **efficient** text: the fewest words that still work for both. Say a thing once, where it is
needed. The headings, figures and bold answers carry the expert. A short explanation at the first use
of a term carries the beginner.

This is a rule for the writer, not content. Never write a "How to read this report" section, and never
say in the report who should read which part.

## The shape

1. **Context**: a few sentences. The first one says which situation the report is about, so that a new
   reader knows where they are. Then what earlier experiments showed, and what this experiment checks.
   Results, scores and details come later, at most the main formula with a note in words. If the reader must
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

## No walls of text

People read a report through its figures: they look at a picture that shows a concept or a result,
and then read the few lines around it. A long stretch of text with no figure is not read.

- **Every check is built around a figure or a table.** A section that has none gets one: draw the
  idea (a small example of the mechanism, next to the measured counts), or fold the section into a
  neighbour.
- **Around a figure:** one or two sentences before it, the caption, the bold answer, and at most
  three bullets of one or two sentences. What does not fit goes into the figure, into a table, or
  out of the report.
- **Several settings with their values are a table**, not a sentence or a numbered list. The plan
  for the next experiment is such a table: setting, value, why.
- **A caption says what is drawn.** What it means goes into the answer.
- **A number drawn on a chart says what it is**, on the chart ("spread 0.019", not "0.019") and in
  the caption.
- **Long text only where it is really needed**: a derivation, or a definition that nothing can draw.
- **Check it on the rendered page.** A screen that shows only text is a wall. Counting the words
  between two figures or tables finds them: above about 200, cut.

Example (Experiment 038, 29 December 2026). One screen of the report held a table caption of 96
words, an answer, four bullets, then a whole section with an answer, four more bullets and no figure,
then a "What we check" paragraph of 110 words: 640 words between two figures. The repair: the section
without a figure got one (two example candidates, one of which breaks the network, next to how many
chosen actions did so), every list of bullets went down to two or three short ones, and the
seven-point plan for the next experiment became a table. The longest stretch is now about 220 words.

## Make it easy to understand

- Plain words and short sentences. Explain a term the first time it appears, and use one name for
  one thing everywhere.
- A figure must make sense with its caption alone: what is drawn, what the axes, colors, line styles
  and units mean, and how the shown items were chosen (all of them, a random sample, which seeds).
- After a figure, say what it *means*, not only which numbers are in it: "widening early was the
  best action the search could choose, and Moderate led the search to it most often".
- Keep one color per compared thing through the whole report.
- **Bring in one thing at a time**: first a picture with only the measurements, then our function on the
  same dots, then what follows from it. The picture that shows everything at once comes at the end.
- **Explain a quantity before it is on an axis**, with what a small and a big value mean.
- **A definition gets one short note**: what is zero, what each part of a fraction is for, and one
  example with easy numbers.
- **A baseline gets a strong color and a label on the line.** A gray line at zero looks like the axis.
- **Two things with similar names** (the largest sensible value and the best one) each get their own
  place in the story, and one sentence that says how they differ.
- When the user or a reader does not understand a figure, replace it with a simpler one or remove it.
  A longer caption does not help.
- Compare runs fairly: several finished runs on both sides where they exist, not one that stopped early.

## When the result is a formula

- **Explain every letter directly below the formula where it first appears**: what it is, what a bigger
  value does, and how to get it. A reader who does not know what a letter is cannot follow the rest.
- **Derive it in one chain.** Start from the formulas that the measurements decided, and say so. Each
  step says what we have, what we look for and why, also the steps that look easy (the function, its
  derivative, why we set something equal). The last line is the result, so nothing comes out of thin air.
  One picture shows the same steps.
- Calculate the same real example next to every step, instead of a separate example section.
- **Explain every fitted number**: what it means, how it was found, and how much the result changes
  with another one.
- One table lists every letter and where it comes from.
- Proofs come last, and only for what is not obvious. The text links to a proof and says in one
  sentence what it shows.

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
4. Scroll the page. Does any screen show only text? Then it is a wall of text: see above.
5. When the report has a generator, change the generator and regenerate, so the next run does not
   undo the edit. Then open the page and check that the figures, tables and notes render.

Related skills: `generation-aligned-charts` for training charts, `live-experiment-results` for a
report of a run that is still going, `do-not-force-experiment-results` for which numbers to show.
