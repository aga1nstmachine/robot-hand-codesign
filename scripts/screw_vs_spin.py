"""Is a good spinner also a good screwer? Score the same designs on both tasks.

Run from the project folder (~1.5 min):
    .venv/bin/python -m scripts.screw_vs_spin
"""

import random

import numpy as np

from handgen.evaluate import average_score
from handgen.grammar import random_design, to_finger_specs
from handgen.mpc import PredictiveSampler
from handgen.screw import average_screw_score
from scripts.make_hands import designs as hand_made_designs
from scripts.watch_spin import load_design

NUM_RANDOM = 20


def ranks(values):
    """1 = best. ranks([0.5, 0.9, 0.1]) -> [2, 1, 3]"""
    order = np.argsort(-np.array(values))
    r = np.empty(len(values), dtype=int)
    r[order] = np.arange(1, len(values) + 1)
    return r


def main():
    candidates = dict(hand_made_designs)
    candidates["spin_champion"] = load_design("results/best_evolved.json")
    rng = random.Random(0)
    for n in range(NUM_RANDOM):
        candidates[f"random_{n}"] = to_finger_specs(random_design(rng)[0])

    names = list(candidates)
    spin, screw = [], []
    for name in names:
        spin.append(average_score(candidates[name], PredictiveSampler))
        screw.append(average_screw_score(candidates[name]))
        print(f"  scored {name}", flush=True)

    spin_rank, screw_rank = ranks(spin), ranks(screw)
    print(f"\n{'design':14s} {'fingers':>7s} {'spin':>6s} {'rank':>5s} {'screw':>7s} {'rank':>5s}")
    for i in np.argsort(screw_rank):
        print(f"{names[i]:14s} {len(candidates[names[i]]):7d} {spin[i]:6.2f} {spin_rank[i]:5d} "
              f"{screw[i]:7.3f} {screw_rank[i]:5d}")

    # Rank correlation: +1 = same order on both tasks, 0 = unrelated, -1 = opposite.
    rho = np.corrcoef(spin_rank, screw_rank)[0, 1]
    print(f"\nrank correlation between spin and screw: {rho:+.2f}")


if __name__ == "__main__":
    main()
