"""Run the production 2026 World Cup simulation and save predictions.

Outputs:
- data/processed/wc2026_predictions.csv  (per-team stage probabilities)
- data/processed/wc2026_finals.csv       (most likely final pairings)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from src.data_loader import load_rankings, load_wc2026_groups
from src.match_engine import MatchEngine
from src.simulation import run_simulation

N_SIMS = 20_000  # override with: python scripts/run_simulation.py <n_sims>
SEED = 42
PROCESSED = ROOT / "data" / "processed"


def main() -> None:
    n_sims = int(sys.argv[1]) if len(sys.argv) > 1 else N_SIMS
    bundle = joblib.load(PROCESSED / "engine_bundle.joblib")
    engine = MatchEngine(
        bundle["dc"], elos=bundle["elos"], elo_weight=bundle["elo_weight"]
    )
    print(f"Engine: xi={bundle['xi']}, elo_weight={bundle['elo_weight']}, "
          f"DC reference={bundle['reference_date']}")

    groups = load_wc2026_groups()
    rankings_df = load_rankings()
    latest = rankings_df["date"].max()
    rankings = (
        rankings_df[rankings_df["date"] == latest]
        .dropna(subset=["rank"])
        .set_index("team")["rank"].astype(int).to_dict()
    )
    print(f"Groups: {len(groups)} | rankings snapshot: {latest.date()} (tiebreaks only)")

    sim = run_simulation(
        groups, engine, n_sims=n_sims, rankings=rankings, seed=SEED
    )

    df = sim.to_dataframe()
    df.to_csv(PROCESSED / "wc2026_predictions.csv", index=False)
    finals = sim.finals_dataframe(top=30)
    finals.to_csv(PROCESSED / "wc2026_finals.csv", index=False)
    print(f"\nSaved -> {PROCESSED / 'wc2026_predictions.csv'}")
    print(f"Saved -> {PROCESSED / 'wc2026_finals.csv'}")

    sim.print_top(20)
    print("\nMost likely finals:")
    for _, row in finals.head(5).iterrows():
        print(f"  {row['team_a']} v {row['team_b']}: {row['probability']*100:.1f}%")


if __name__ == "__main__":
    main()
