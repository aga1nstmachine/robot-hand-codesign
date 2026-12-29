"""Score the same designs with two controllers: the fixed wave vs. the planning MPC.

Run from the project folder (takes about half a minute):
    .venv/bin/python -m scripts.compare_controllers
"""

import json
import random
import time
from pathlib import Path

from handgen.evaluate import WaveController, evaluate_spin
from handgen.grammar import random_design, to_finger_specs
from handgen.mpc import PredictiveSampler
from scripts.make_hands import designs as hand_made_designs

SEED = 0
NUM_RANDOM = 30


def main():
    # Collect designs: the hand-made ones plus some random grammar ones.
    candidates = [{"name": name, "fingers": f} for name, f in hand_made_designs.items()]
    rng = random.Random(SEED)
    for n in range(NUM_RANDOM):
        tokens, choices = random_design(rng)
        candidates.append({"name": f"random_{n}", "fingers": to_finger_specs(tokens),
                           "choices": choices})

    print(f"Scoring {len(candidates)} designs with both controllers...")
    start = time.time()
    for c in candidates:
        c["wave"] = evaluate_spin(c["fingers"], WaveController).score
        c["mpc"] = evaluate_spin(c["fingers"], PredictiveSampler).score
    print(f"done in {time.time() - start:.0f} s\n")

    # Rank by each controller (1 = best) to see how much the ranking changes.
    for key in ("wave", "mpc"):
        for rank, c in enumerate(sorted(candidates, key=lambda c: -c[key]), start=1):
            c[f"{key}_rank"] = rank

    print(f"{'design':14s} {'fingers':>7s} {'wave':>7s} {'rank':>5s} {'MPC':>7s} {'rank':>5s}")
    for c in sorted(candidates, key=lambda c: -c["mpc"])[:12]:
        print(f"{c['name']:14s} {len(c['fingers']):7d} {c['wave']:7.3f} {c['wave_rank']:5d} "
              f"{c['mpc']:7.3f} {c['mpc_rank']:5d}")

    # Save the best GRAMMAR design under MPC (hand-made ones have no choices to save).
    best = max((c for c in candidates if "choices" in c), key=lambda c: c["mpc"])
    out = Path("results/best_mpc.json")
    out.parent.mkdir(exist_ok=True)
    summary = f"{len(best['fingers'])} fingers, segments {[len(f.lengths) for f in best['fingers']]}"
    out.write_text(json.dumps({"score": best["mpc"], "choices": best["choices"],
                               "summary": summary}, indent=2))
    print(f"\nBest grammar design under MPC ({best['name']}) saved to {out}")


if __name__ == "__main__":
    main()
