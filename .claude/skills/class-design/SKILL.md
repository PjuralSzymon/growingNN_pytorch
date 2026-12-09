---
name: class-design
description: How to design classes in Python - first extend the module or class that already does the job, group functions with one purpose in a class, use factories and builders for creation, and add an abstract base class only for real interchangeable variants. Use when writing, reviewing or refactoring code that adds functions or classes, has many helper functions in one module, repeats the same kind of logic in several places, or branches on a type or mode.
---

# Class design

> **Code goes where its job already lives.** Before writing a new class, find the module or class
> that already reads, edits or builds the same thing, and add to it. A new class needs a reason
> the existing code cannot give; a new abstract class needs real variants that callers swap.

## First: find the existing home

Search for what already does this kind of work (analysing a thing, editing it, creating it):

- **It exists:** add to it, in its style: query functions next to query functions, a static
  method on a class of static methods. Do not build a parallel layer beside it.
- **It does not exist:** only then create something new, following the rules below.

A new file with its own classes for work an existing module does splits that work in two places.

## Rules

1. **Group by purpose.** Functions that read or edit the same object or are always used together
   belong together: in the existing home for that purpose, or in one new class named after it.
2. **Creation in one place.** Setup steps, or a choice by kind, config or shape, go in a factory
   or builder, not in every caller (see [[pattern-factory-method]], [[pattern-abstract-factory]]).
3. **An abstract base class only for real variants**, when all of these hold: several ways to do
   the same job, each with logic of its own; callers choose or swap them, or new ones will come;
   each derived class holds more than a line or two. Data stored in different places (an
   attribute here, an argument there) is not a variant: one function that branches once.
4. **Common code goes up.** Logic repeated in derived classes moves into the base class.
5. **One job per class.** The name says the job in plain words; if it needs "and", split it.
6. **State lives in the class.** Values passed between its functions become fields.
7. **Small public surface, shallow hierarchy.** Helpers start with `_`; one or two levels below
   the base are enough; prefer composition to deep inheritance.

## When not to make a class

Plain functions are better when **any** of these holds:

- an existing module already holds functions for this job;
- there is nothing to share and no state;
- the only names you find are "utils", "helper" or "manager";
- the class would have one or two unrelated methods;
- the "variants" are one line each: a short branch, not subclasses and a factory.

## Example of the mistake

A setting had to be read and changed on two kinds of graph node: one keeps it on a module, the
other as a call argument. The code already had a module of node queries and a class of graph
edits. The wrong solution added a new file with an abstract base and one derived class per node
kind. The right one added a few query functions and one edit method to those existing places,
each branching once on the node kind.

## Checking a review

- A new class or file for work existing code already does: move it there, in that code's style.
- An abstract base whose derived classes differ only in where data is stored, or in one line:
  replace it with one function that branches.
- Loose functions with a shared purpose and no existing home: group them.
- Classes that callers swap for the same job, without a common base: add the abstract base.
- Construction repeated in several callers: move it to a factory or builder.
- Names follow [[descriptive-names]], folder shapes [[follow-folder-pattern]]; see pattern-*.
