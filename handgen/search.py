"""Design search: random search and evolution over grammar designs.

A design is its list of grammar choices. Both searches get the same BUDGET of
scored designs, so we can compare them fairly.
"""

from handgen.grammar import (START, allowed_choices, apply_choice, first_nonterminal,
                             random_design, to_finger_specs)


def replay(choices, rng, mutate_step=None):
    """Re-run the grammar with a stored list of choices, REPAIRING where needed.

    - at step `mutate_step`, deliberately pick a different allowed option (the mutation)
    - if a stored choice isn't allowed where it lands, pick a random allowed one
    - if the stored list runs out before the design is finished, finish randomly
    Returns (tokens, choices) of a complete, valid design.
    """
    tokens, new_choices = list(START), []
    step = 0
    while (i := first_nonterminal(tokens)) is not None:
        allowed = allowed_choices(tokens, i)
        stored = choices[step] if step < len(choices) else None

        if step == mutate_step:
            others = [a for a in allowed if a != stored]
            c = rng.choice(others or allowed)
        elif stored in allowed:
            c = stored
        else:
            c = rng.choice(allowed)

        tokens = apply_choice(tokens, c)
        new_choices.append(c)
        step += 1
    return tokens, new_choices


def mutate(choices, rng):
    """Copy a design with ONE changed choice. Only steps that had 2+ options can change."""
    tokens, changeable = list(START), []
    for step, c in enumerate(choices):
        if len(allowed_choices(tokens, first_nonterminal(tokens))) > 1:
            changeable.append(step)
        tokens = apply_choice(tokens, c)
    return replay(choices, rng, mutate_step=rng.choice(changeable))


class Scorer:
    """Scores designs, remembering results so a repeated design costs nothing.

    Remembering past answers is called a CACHE (or memoization).
    `evaluated` counts only real simulations - that's the budget we compare.
    """

    def __init__(self, evaluate):
        self.evaluate = evaluate  # function: list of FingerSpec -> score
        self.cache = {}
        self.evaluated = 0

    def __call__(self, tokens):
        key = tuple(tokens)
        if key not in self.cache:
            self.cache[key] = self.evaluate(to_finger_specs(tokens))
            self.evaluated += 1
        return self.cache[key]


def random_search(scorer, rng, budget):
    """Guess `budget` random designs. Returns (best_score, best_tokens, history),
    where history[k] = best score found after k+1 evaluations."""
    best = (-1.0, None)
    history = []
    while scorer.evaluated < budget:
        tokens, _ = random_design(rng)
        best = max(best, (scorer(tokens), tokens))
        history.append(best[0])
    return best[0], best[1], history


def evolve(scorer, rng, budget, population=12):
    """Evolution: keep the best `population` designs; repeatedly mutate a good one.

    Parent choice = "tournament": pick two members at random, the better one wins.
    This mostly picks good parents but still lets weaker ones reproduce sometimes,
    which keeps variety in the population.
    """
    pop = []  # list of (score, tokens, choices)
    history = []
    while len(pop) < population and scorer.evaluated < budget:
        tokens, choices = random_design(rng)
        pop.append((scorer(tokens), tokens, choices))
        history.append(max(p[0] for p in pop))

    while scorer.evaluated < budget:
        a, b = rng.sample(pop, 2)
        parent = max(a, b, key=lambda p: p[0])
        tokens, choices = mutate(parent[2], rng)
        before = scorer.evaluated
        child = (scorer(tokens), tokens, choices)

        pop.append(child)
        pop.sort(key=lambda p: -p[0])
        pop = pop[:population]  # selection: only the best survive
        if scorer.evaluated > before:  # only log real evaluations
            history.append(pop[0][0])

    best = pop[0]
    return best[0], best[1], history
