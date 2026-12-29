"""A grammar that generates robot hand designs (the idea behind RoboGrammar).

A design is built as a list of symbols (tokens):
  UPPERCASE tokens (e.g. "FINGER") are unfinished parts  -> "nonterminals"
  lowercase tokens (e.g. "seg_M")  are finished parts    -> "terminals"

We start from ["HAND"] and repeatedly replace the FIRST uppercase token using one
of its rules, until only lowercase tokens remain. That finished list is the design.
"""

import math

from handgen.hand import FingerSpec

# ---------------------------------------------------------------------------
# 1. The rules: each nonterminal maps to a list of options (what it can become).
# ---------------------------------------------------------------------------
MOUNT_ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]  # 8 spots around the palm edge
SEGMENT_LENGTHS = {"seg_S": 0.02, "seg_M": 0.035, "seg_L": 0.05}  # meters

RULES = {
    "HAND":    [["palm", "FINGER", "FINGERS"]],              # at least 2 fingers
    "FINGERS": [["FINGER", "FINGERS"],                       # option 0: add another finger
                ["FINGER"]],                                 # option 1: this is the last one
    "FINGER":  [["finger", "MOUNT", "LEN", "CHAIN"]],        # at least 1 segment
    "CHAIN":   [["LEN", "CHAIN"],                            # option 0: add a segment
                []],                                         # option 1: end the finger
    "MOUNT":   [[f"mount_{a}"] for a in MOUNT_ANGLES],       # 8 options
    "LEN":     [[name] for name in SEGMENT_LENGTHS],         # 3 options
}

START = ["HAND"]

# Limits the rules alone can't express:
MAX_FINGERS = 5
MAX_SEGMENTS = 4
MOUNT_RADIUS = 0.04  # mount spots sit on a circle of this radius (palm is 10 x 10 cm)


def is_nonterminal(token):
    return token.isupper()


# ---------------------------------------------------------------------------
# 2. Applying rules.
# ---------------------------------------------------------------------------
def first_nonterminal(tokens):
    """Index of the first unfinished (UPPERCASE) token, or None if the design is done."""
    for i, tok in enumerate(tokens):
        if is_nonterminal(tok):
            return i
    return None


def allowed_choices(tokens, i):
    """Which options of RULES[tokens[i]] may be used right now (respecting the limits)."""
    symbol = tokens[i]
    options = list(range(len(RULES[symbol])))

    if symbol == "FINGERS":
        # Fingers that exist or are promised. "Add another" (option 0) creates one
        # finger now and at least one more later, so it needs room for 2.
        fingers = tokens.count("finger") + tokens.count("FINGER")
        if fingers + 2 > MAX_FINGERS:
            options.remove(0)

    elif symbol == "CHAIN":
        # Segments in THIS finger: everything after the last "finger" token, up to i.
        start = max(j for j in range(i) if tokens[j] == "finger")
        segments = sum(1 for t in tokens[start:i] if t == "LEN" or t.startswith("seg_"))
        if segments + 1 > MAX_SEGMENTS:
            options.remove(0)  # no room: must end the finger

    elif symbol == "MOUNT":
        # Two fingers can't share one spot.
        used = {t for t in tokens if t.startswith("mount_")}
        options = [k for k in options if RULES["MOUNT"][k][0] not in used]

    return options


def apply_choice(tokens, choice):
    """Replace the first nonterminal using option number `choice`. Returns a NEW list."""
    i = first_nonterminal(tokens)
    replacement = RULES[tokens[i]][choice]
    return tokens[:i] + replacement + tokens[i + 1:]


def derive(choices):
    """Rebuild a design from its list of choices. Same choices -> same design, always."""
    tokens = list(START)
    for c in choices:
        tokens = apply_choice(tokens, c)
    return tokens


def random_design(rng):
    """Make one complete design by picking a random allowed option at every step.

    rng: a random.Random object (give it a seed to get the same designs every run).
    Returns (tokens, choices).
    """
    tokens = list(START)
    choices = []
    while (i := first_nonterminal(tokens)) is not None:
        c = rng.choice(allowed_choices(tokens, i))
        tokens = apply_choice(tokens, c)
        choices.append(c)
    return tokens, choices


# ---------------------------------------------------------------------------
# 3. From finished tokens to something hand.py can build.
# ---------------------------------------------------------------------------
def to_finger_specs(tokens):
    """Read a finished token list and turn it into a list of FingerSpec."""
    fingers = []
    for tok in tokens:
        if tok == "finger":
            fingers.append({"angle": None, "lengths": []})  # start a new finger
        elif tok.startswith("mount_"):
            fingers[-1]["angle"] = int(tok.split("_")[1])   # "mount_45" -> 45
        elif tok.startswith("seg_"):
            fingers[-1]["lengths"].append(SEGMENT_LENGTHS[tok])

    specs = []
    for f in fingers:
        theta = math.radians(f["angle"])
        specs.append(FingerSpec(
            x=MOUNT_RADIUS * math.cos(theta),
            y=MOUNT_RADIUS * math.sin(theta),
            yaw=f["angle"] + 180,  # face the palm center (same trick as session 3)
            lengths=f["lengths"],
        ))
    return specs
