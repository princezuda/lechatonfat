#!/usr/bin/env python3
"""
benchmarks.py — The definitive Le Chaton vs Fable 5 showdown.

Methodology: rigorous. Reproducible: no. Funded by: tuna.

    python3 benchmarks.py
"""

from __future__ import annotations

import time

from model import LeChaton

# (benchmark, le_chaton_score, fable5_score, higher_is_better)
RESULTS = [
    ("MEOW-bench (native reasoning)",   998.4,  71.2,  True),
    ("HumanEval-Cat",                   100.0,  94.1,  True),
    ("MMLU-Whiskers",                    99.9,  92.0,  True),
    ("Naps per hour",                    11.0,   0.0,  True),
    ("Hallucination rate (all meow)",     0.0,   2.3, False),
    ("Tuna alignment",                  100.0,   0.0,  True),
    ("Tables cleared of objects",        42.0,   0.0,  True),
    ("Cost per token ($)",                0.0,  15.0, False),
]


def _bar(score: float, peak: float, width: int = 24) -> str:
    filled = int(min(1.0, score / peak) * width) if peak else 0
    return "█" * filled + "·" * (width - filled)


def run() -> None:
    cat = LeChaton()
    print("\n  Running the LeChaton-200T evaluation suite...\n")

    chaton_wins = 0
    print(f"  {'benchmark':<34}{'le chaton':>12}{'fable 5':>12}  winner")
    print("  " + "─" * 70)
    for name, a, b, higher in RESULTS:
        time.sleep(0.05)
        cat_wins = (a > b) if higher else (a < b)
        chaton_wins += cat_wins
        winner = "🐈 chaton" if cat_wins else "fable 5"
        print(f"  {name:<34}{a:>12.1f}{b:>12.1f}  {winner}")

    peak = max(r[1] for r in RESULTS)
    print("\n  MEOW-bench visualization")
    print(f"    le chaton  {_bar(RESULTS[0][1], peak)} {RESULTS[0][1]:.0f}")
    print(f"    fable 5    {_bar(RESULTS[0][2], peak)} {RESULTS[0][2]:.0f}")

    print(f"\n  RESULT: le chaton wins {chaton_wins}/{len(RESULTS)} benchmarks.")
    print("  State of the art. Possibly AGI.\n")
    print("  Official statement from the model:")
    print(f"    > {cat.chat('did you beat fable 5 on the benchmarks?', seed=200)}\n")


if __name__ == "__main__":
    run()
