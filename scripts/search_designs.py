"""Evolution vs. random search, same budget of MPC evaluations, several seeds.

Run from the project folder (takes a few minutes):
    .venv/bin/python -m scripts.search_designs
"""

import json
import random
import time
from pathlib import Path

from handgen.evaluate import average_score
from handgen.grammar import to_finger_specs
from handgen.mpc import PredictiveSampler
from handgen.search import Scorer, evolve, random_search

BUDGET = 100       # MPC evaluations per run
SEEDS = [0, 1, 2]  # one run is luck; several runs show a pattern


REPEATS = 3        # MPC runs per design, averaged (one run is too noisy - session 9)


def mpc_score(fingers):
    return average_score(fingers, PredictiveSampler, repeats=REPEATS)


def describe(tokens):
    fingers = to_finger_specs(tokens)
    return f"{len(fingers)} fingers, segments {[len(f.lengths) for f in fingers]}"


def main():
    print(f"Budget: {BUDGET} designs per run (each averaged over {REPEATS} MPC runs), "
          f"seeds {SEEDS}\n")
    champion = (-1.0, None)
    finals = {"random": [], "evolution": []}

    for seed in SEEDS:
        for method, search in (("random", random_search), ("evolution", evolve)):
            start = time.time()
            scorer = Scorer(mpc_score)  # fresh cache: each run pays for its own evaluations
            score, tokens, history = search(scorer, random.Random(seed), BUDGET)
            finals[method].append(score)

            # Best score after 25%, 50%, 100% of the budget shows HOW FAST each improves.
            q = [history[min(len(history), n) - 1] for n in (BUDGET // 4, BUDGET // 2, BUDGET)]
            print(f"seed {seed} {method:9s}: best after 25/50/100 evals "
                  f"{q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f}   ({time.time() - start:.0f} s)  "
                  f"{describe(tokens)}", flush=True)
            if score > champion[0]:
                champion = (score, tokens)

    print()
    for method, scores in finals.items():
        print(f"{method:9s} average best: {sum(scores) / len(scores):.2f}  {[round(float(s), 2) for s in scores]}")

    # Save the overall champion. Its finished tokens are enough to rebuild it.
    out = Path("results/best_evolved.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"score": champion[0], "tokens": champion[1],
                               "summary": describe(champion[1])}, indent=2))
    print(f"\nChampion (score {champion[0]:.2f}, {describe(champion[1])}) saved to {out}")


if __name__ == "__main__":
    main()
