---
name: follow-folder-pattern
description: New or changed code in a folder of similar files (actions, simulation sets, schedulers, stoppers, score functions, tests of them) must follow the shape its sibling files share, and a new variant of an existing concept goes into the existing file and class. Use before adding or changing any file in such a folder, before adding a variant or option to something that already exists, and before reporting such work as done.
---

# Follow the folder's pattern

## Why

Folders such as `growingnn/actions/` hold many files that are written the same way on purpose:
anyone who has read one action can read all of them. One file in a different shape does not look
like much, but each such file makes the next one easier to justify, and after a few months every
file is different. Keeping the shape is part of the task, not a matter of taste.

## The rule

1. **Read the siblings first.** Before writing, open two or three files in the same folder and
   write down, in a few lines, what they share:
   - one class per file and how file and class are named;
   - the methods and their signatures (for an action: `_execute`, `can_be_infulenced`, a static
     `generate_all_actions(traced, ...)` that returns ready actions, `__str__`);
   - the form of the parameters (for an action: `params` is a plain list);
   - where helpers live (graph work in `growingnn/utils/fx/`, weight work in
     `growingnn/actions/utils/`) and where limits live (`growingnn/core/config.py`);
   - how files are registered (for an action: `registry.py`, one call per enabled flag).
2. **Extend, do not wrap.** A new variant of an existing concept goes into the existing file and
   class as a new case of it (a new value of a parameter, a new branch of `_execute`, more
   candidates from `generate_all_actions`). Do not add a new class that the old one delegates to,
   and do not add a second name for the same thing.
3. **The local pattern comes first.** General design skills (strategy, factory, class design)
   shape the code *inside* the folder's pattern. They never justify a file that looks different
   from its siblings.
4. **When the pattern cannot hold the change, stop and ask.** Say what does not fit and propose
   either a change of the pattern for the whole folder or a reasoned exception. Do not invent a
   one-off structure.
5. **A plan agreed in conversation says what to build, not how the folder looks.** It does not
   override the folder's shape unless the user agreed to change the shape.

## Checking before reporting

- Compare the outline of every new or changed file with a sibling:
  `grep -n "^class \|^    def \|^def " <new file> <sibling file>`. Every difference has a reason
  you can state in one sentence.
- No new file whose class wraps or is wrapped by an existing class of the same folder.
- Limits and switches are in `growingnn/core/config.py`, not constants in the module.
