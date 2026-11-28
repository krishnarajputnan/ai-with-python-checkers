# Checkers AI & Search Algorithm Benchmark

An interactive Checkers (Draughts) game and search algorithm benchmarking suite built in Python with Tkinter for the **AI with Python** course.

## Overview

This project implements standard 8x8 Checkers rules alongside four classical AI search algorithms. Users can play against any algorithm at four difficulty levels, inspect per-move search metrics in real time, or run an automated 12-game round-robin tournament comparing all four engines.

## Implemented Search Algorithms

| Algorithm | Category | Key Mechanism | Difficulty Scaling |
| :--- | :--- | :--- | :--- |
| **Minimax + Alpha-Beta Pruning** | Adversarial Search | Depth-limited minimax with capture-first move ordering and alpha-beta cutoffs | Depth 3 / 5 / 6 / 7 |
| **Iterative Deepening Search (IDS)** | Anytime Adversarial Search | Progressive depth-limited alpha-beta search constrained by a wall-clock time budget | 0.20s–1.40s (max depth 4–10) |
| **Greedy Best-First Search** | Informed Search (1-ply) | Uses a priority queue (`heapq`) to select the immediate move with the highest heuristic value | Single-ply evaluation |
| **Simulated Annealing** | Probabilistic Local Search | Samples candidate moves with Boltzmann acceptance $P = e^{\Delta / T}$ ($T_0 = 15.0$, cooling rate $0.88$) | 15 / 35 / 60 / 100 iterations |

## Heuristic Evaluation Function $h(s)$

Board states are scored from the active player's perspective (positive for friendly pieces, negative for opponent pieces):

- **Material:** Man = `3.0`, King = `5.0`
- **Advancement (Men only):** `+0.5` per row advanced toward promotion
- **Center Control:** `+0.5` for pieces occupying the central 4x4 region (rows 2–5, cols 2–5)
- **Back-Row Defense:** `+0.8` for men defending their starting home row

## Features

- **Play vs. Computer Tab:** Choose algorithm, difficulty (`Easy`, `Medium`, `Hard`, `Expert`), board color/perspective, first move, board theme, and toggle the mandatory capture rule.
- **Per-Stage Search Report:** Displays depth searched, nodes/steps evaluated, heuristic $h(s)$, and decision time (ms) for every computer move.
- **Algorithm Benchmark Tab:** Runs a 12-game round-robin tournament (every engine plays Red and Black against every other engine) and plots Win Rate (%) and Avg Decision Time (ms) alongside a full metrics table.
- **Official Checkers Rules:** Supports chained multi-jumps, king promotion, and a 40 half-move no-capture draw rule.

## Requirements & Running

Uses only the Python standard library (`tkinter`, `heapq`, `math`, `random`, `threading`, `time`) — no external packages required.

```bash
git clone [https://github.com/krishnarajputnan/ai-with-python-checkers.git](https://github.com/krishnarajputnan/ai-with-python-checkers.git)
cd ai-with-python-checkers
python checkers_game.py
