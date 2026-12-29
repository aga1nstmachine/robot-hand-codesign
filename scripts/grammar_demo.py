"""Watch the grammar build a hand step by step, then generate random hands.

Run from the project folder:
    .venv/bin/python -m scripts.grammar_demo
"""

import random
from pathlib import Path

import mujoco

from handgen.grammar import (START, RULES, allowed_choices, apply_choice, derive,
                             first_nonterminal, random_design, to_finger_specs)
from handgen.hand import make_hand_xml

SEED = 7          # same seed -> same "random" designs every run (reproducible)
NUM_HANDS = 6


def show_one_derivation(rng):
    """Build one design while printing every step."""
    print("=== One design, step by step ===")
    tokens = list(START)
    step = 0
    print(f"start   : {' '.join(tokens)}")
    while (i := first_nonterminal(tokens)) is not None:
        symbol = tokens[i]
        allowed = allowed_choices(tokens, i)
        c = rng.choice(allowed)
        tokens = apply_choice(tokens, c)
        step += 1
        rhs = " ".join(RULES[symbol][c]) or "(nothing)"
        print(f"step {step:2d} : {symbol} -> {rhs:28s} | {' '.join(tokens)}")
    print()


def main():
    rng = random.Random(SEED)
    show_one_derivation(rng)

    print(f"=== {NUM_HANDS} random hands ===")
    out_dir = Path("models/generated")
    out_dir.mkdir(parents=True, exist_ok=True)

    for n in range(NUM_HANDS):
        tokens, choices = random_design(rng)

        # Check: replaying the choices must give back exactly the same design.
        assert derive(choices) == tokens

        fingers = to_finger_specs(tokens)
        xml = make_hand_xml(fingers)
        path = out_dir / f"random_{n}.xml"
        path.write_text(xml)
        model = mujoco.MjModel.from_xml_string(xml)  # fails loudly if invalid

        segs = [len(f.lengths) for f in fingers]
        print(f"random_{n}: {len(fingers)} fingers, segments per finger {segs}, "
              f"{model.nu} motors, {len(choices)} choices")


# This block runs only when the file is run directly, NOT when another file imports it.
if __name__ == "__main__":
    main()
