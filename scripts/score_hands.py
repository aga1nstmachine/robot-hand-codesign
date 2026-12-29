"""Score hands on the spin task, then run a RANDOM SEARCH for the best design.

Run from the project folder:
    .venv/bin/python -m scripts.score_hands
"""

import json
import random
import time
from pathlib import Path

from handgen.evaluate import EPISODE_SECONDS, evaluate_spin
from handgen.grammar import random_design, to_finger_specs
from scripts.make_hands import designs as hand_made_designs

SEED = 0
NUM_RANDOM = 100   # how many random grammar designs to try
TOP_K = 5          # how many of the best to show


def describe(fingers):
    """Short text like '3 fingers, segments [2, 1, 1]'."""
    return f"{len(fingers)} fingers, segments {[len(f.lengths) for f in fingers]}"


def main():
    print(f"Task: spin the cube for {EPISODE_SECONDS:.0f} s. Score = turns (0 if dropped).\n")

    # --- 1. Our hand-made designs from session 3 ---
    print("=== Hand-made designs ===")
    for name, fingers in hand_made_designs.items():
        r = evaluate_spin(fingers)
        print(f"{name:14s} score {r.score:.3f}  (turns {r.turns:+.3f}, dropped {r.dropped})")

    # --- 2. Random search: generate many designs, score all, keep the best ---
    print(f"\n=== Random search over {NUM_RANDOM} grammar designs ===")
    rng = random.Random(SEED)
    results = []
    start = time.time()
    for n in range(NUM_RANDOM):
        tokens, choices = random_design(rng)
        fingers = to_finger_specs(tokens)
        r = evaluate_spin(fingers)
        results.append({"score": r.score, "turns": r.turns, "dropped": r.dropped,
                        "choices": choices, "summary": describe(fingers)})
    seconds = time.time() - start

    results.sort(key=lambda item: item["score"], reverse=True)  # best first
    dropped = sum(item["dropped"] for item in results)
    print(f"Scored {NUM_RANDOM} designs in {seconds:.1f} s; {dropped} dropped the cube.\n")
    for rank, item in enumerate(results[:TOP_K], start=1):
        print(f"#{rank}  score {item['score']:.3f}  {item['summary']}")

    # --- 3. Save the winner's choices so we can rebuild and watch it later ---
    out = Path("results/best_random.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results[0], indent=2))
    print(f"\nBest design saved to {out}")


if __name__ == "__main__":
    main()
