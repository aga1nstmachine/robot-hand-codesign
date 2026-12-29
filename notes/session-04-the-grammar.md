# Session 4 — The grammar (2026-12-29)

## The big idea
A **grammar** is a set of rewrite rules. Start from one symbol and keep replacing
UPPERCASE symbols (unfinished parts, *nonterminals*) until only lowercase symbols
(finished parts, *terminals*) remain. This is the core idea of RoboGrammar.

| Symbol | can become | meaning |
|---|---|---|
| `HAND` | `palm FINGER FINGERS` | palm + at least 2 fingers |
| `FINGERS` | `FINGER FINGERS` / `FINGER` | add another finger / last finger |
| `FINGER` | `finger MOUNT LEN CHAIN` | where it sits + first segment + more |
| `CHAIN` | `LEN CHAIN` / *(nothing)* | add a segment / end the finger |
| `MOUNT` | `mount_0` … `mount_315` | 8 spots around the palm edge |
| `LEN` | `seg_S` / `seg_M` / `seg_L` | 2 / 3.5 / 5 cm |

Extra limits (checked in `allowed_choices`): max 5 fingers, max 4 segments per finger,
one finger per mount spot.

## Why this matters
1. **Every design is valid** — the rules can't produce a hand with no palm or an empty finger.
2. **A design = its list of choices.** `derive(choices)` rebuilds it exactly.
   Today the choices are random; later a **search algorithm** makes them smartly.

## Pipeline so far
```
grammar choices ──► tokens ──► FingerSpec list ──► MJCF XML ──► MuJoCo
 (grammar.py)                  (to_finger_specs)   (hand.py)
```

## What we built
| File | What it does |
|---|---|
| `handgen/grammar.py` | `RULES`, `allowed_choices`, `apply_choice`, `derive`, `random_design`, `to_finger_specs` |
| `scripts/grammar_demo.py` | prints one derivation step by step, makes 6 random hands, checks each |

## Key concepts
- **Leftmost derivation**: always expand the *first* uppercase token. So each step is fully
  described by one number (which option), and the order is always the same.
- **Constraints beyond the rules**: some limits depend on the whole design so far
  (finger count, used mounts). `allowed_choices` removes options that would break them.
- **Random seed**: `random.Random(7)` gives the same "random" sequence every run → reproducible.
- **`if __name__ == "__main__":`** — code under it runs only when the file is run directly.

## What we observed
- In the step-by-step demo the limits worked: the first finger stopped at 4 segments,
  and at 4 fingers `FINGERS` was forced to `FINGER` (the 5th and last).
- The 6 random hands were mostly small (2 fingers, 1–2 segments). Random choices
  favor short derivations — a reason we will need a smarter search, not just random sampling.

## Commands
```bash
.venv/bin/python -m scripts.grammar_demo
.venv/bin/python scripts/view_model.py models/generated/random_4.xml
```

## Can I explain it?
- What is the difference between `FINGER` and `finger` in the token list?
- Why does `allowed_choices` need to look at the whole token list, not just one symbol?
- Why is a list of choices enough to describe a whole hand?

## Exercises
1. Change `SEED` and rerun. Find a seed that produces a 4-finger hand.
2. Add a 4th length `seg_XL` (6.5 cm) to `SEGMENT_LENGTHS`. Did anything else need changing? Why not?
3. Change `MAX_FINGERS` to 3 and rerun. Check the outputs respect it.

## Next session
Give each hand a **score**: put it in a task (start with holding/rotating the cube) and
measure how well it does — the first step toward comparing designs.
