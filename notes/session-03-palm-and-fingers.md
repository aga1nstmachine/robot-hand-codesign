# Session 3 — From one finger to a hand (2026-12-29)

## The big idea
A hand = a palm + a **list of fingers**. Each finger's design is a `FingerSpec`:

| Field | Meaning |
|---|---|
| `x`, `y` | where it stands on the palm's top face (meters from center) |
| `yaw` | direction it curls, degrees around vertical (0 = toward +x, 180 = toward −x) |
| `lengths` | segment lengths, base to tip |

Fingers are only useful if they curl **toward each other** — `yaw` controls that.
A finger at angle θ around the center curls inward when `yaw = θ + 180`.

## What we built
| File | What it does |
|---|---|
| `handgen/mjcf.py` | **new** shared helpers: `new_scene()`, `add_finger()`, `to_text()` |
| `handgen/finger.py` | **refactored** to use `mjcf.py` (same output as before) |
| `handgen/hand.py` | `FingerSpec` + `make_hand_xml(fingers)`: palm, fingers, a free cube |
| `scripts/make_hands.py` | 3 example hands: `gripper_2`, `circle_3`, `human_like_5` |

## Key concepts
- **Refactoring**: reorganize code without changing behavior, then *check* it still behaves
  the same (we re-ran `make_fingers` and got identical output).
- **`@dataclass`**: a quick way to define a record with named fields.
- **Rotating a chain**: put `euler="0 0 yaw"` on the finger's *first* body only. Everything
  nested inside rotates with it — including the hinge axes, which changes curl direction.
- **`<freejoint>`**: gives a body 6 degrees of freedom (3 move + 3 rotate) with no motor.
  The cube can only be moved by the fingers touching it → that's manipulation.
- **Generating designs with a rule**: `fingers_in_a_circle(n, radius, lengths)` builds a design
  from a few numbers. The grammar (coming soon) is a richer version of this idea.

## Sanity check results
Cube rests at z ≈ 0.085 m (= 0.06 + 0.01 + 0.015, exactly on the palm). Closing all fingers to
50° keeps the cube in place with 9–22 contact points and no jitter.

## Commands
```bash
.venv/bin/python -m scripts.make_hands
.venv/bin/python scripts/view_model.py models/generated/circle_3.xml
```

## Can I explain it?
- Why does `yaw = theta + 180` make a finger curl toward the center?
- Why is `euler` set only on segment 0?
- `circle_3` has 10 joints but 9 motors. Where does the extra joint come from?

## Exercises
1. Add `"circle_4"` and `"circle_6"` to `designs` using `fingers_in_a_circle`. Which looks most useful?
2. Make a gripper whose two fingers have *different* lengths. How does it close on the cube?
3. In `human_like_5`, move the thumb to `y = -0.02`. What changes when it closes?

## Next session
Write the **grammar**: a set of rules that can produce many different `FingerSpec` lists
(how many fingers, where, how many segments, how long), plus random designs from it.
