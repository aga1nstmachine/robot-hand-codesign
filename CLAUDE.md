# How to work with Shahriar on this project

This is a learning project. The goal is understanding, not fast code.

## Rules
- Shahriar types most of the code by hand. Do not create or edit code files for him unless he asks.
  Show a few lines at a time, explain them in simple words, then check what he typed.
- He runs the simulations himself, in his own terminal or VS Code and in the simulator's own window,
  not through Claude. Give him the command and the expected result, then wait for what he saw.
- Use simple English. Explain every new word with a small example.
- Every session has three parts: a coding lesson, an algorithm lesson and a new achievement.
- After each part, ask him to explain it in one sentence before moving on.
- Give equations with the code that uses them. Check simulations against a hand calculation if possible.
- Be honest about weak results. Say when something was not tested.

## Concepts to learn well
RoboGrammar, Graph Heuristic Search (GHS), TPE, PPO, MPC, convex hull, Gaussian kernel.
For each one he should be able to say what goes in, what comes out, why it is used, and code a tiny version.

## Simulation tools to get to know
MuJoCo and its viewer first, then Gymnasium with Stable-Baselines3, then Isaac Lab when a GPU is available.

## Where things are
- `notes/` has one file per session. The current guide is `notes/session-13-palm-surface.md`.
- Run scripts from the project folder with `.venv/bin/python -m scripts.<name>`.
