"""Recompute the full Elo history from results.csv and save to data/processed.

Run after changing Elo parameters (e.g. tournament weights).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_loader import load_results
from src.elo import compute_elo_ratings, get_current_elos


def main() -> None:
    results = load_results()
    print(f"Loaded {len(results):,} matches "
          f"({results['date'].min().date()} -> {results['date'].max().date()})")

    elo_history = compute_elo_ratings(results)
    out = ROOT / "data" / "processed" / "elo_ratings.csv"
    elo_history.to_csv(out, index=False)
    print(f"Saved {len(elo_history):,} rows -> {out}")

    current = get_current_elos(elo_history)
    print("\nTop 12 by current Elo:")
    for i, (team, elo) in enumerate(sorted(current.items(), key=lambda x: -x[1])[:12], 1):
        print(f"  {i:2}. {team:<25} {elo:7.0f}")


if __name__ == "__main__":
    main()
