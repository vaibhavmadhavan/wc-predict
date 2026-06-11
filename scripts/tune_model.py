"""Backtest the DC time decay (xi) and Elo blend weight on held-out tournaments.

Protocol (no leakage):
- Fit Dixon-Coles only on matches strictly before each tournament.
- Use Elo ratings as of the day before the tournament.
- Score blended outcome probabilities on the tournament's matches.

Holdouts: 2022 World Cup (64 matches), Euro 2024 + Copa America 2024.
Writes the full grid + best parameters to data/processed/backtest_results.json.
"""

import sys
import json
import bisect
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.data_loader import load_results
from src.dixon_coles import DixonColesModel
from src.match_engine import MatchEngine

XIS = [0.0005, 0.001, 0.0018, 0.003, 0.005]
WEIGHTS = [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]

HOLDOUTS = [
    {
        "name": "WC2022",
        "ref": pd.Timestamp("2022-11-19"),
        "mask": lambda df: (df["tournament"] == "FIFA World Cup")
        & (df["date"].dt.year == 2022),
    },
    {
        "name": "EuroCopa2024",
        "ref": pd.Timestamp("2024-06-13"),
        "mask": lambda df: df["tournament"].isin(
            ["UEFA Euro", "Copa América", "Copa America"]
        )
        & (df["date"] >= "2024-06-14")
        & (df["date"].dt.year == 2024),
    },
]


class EloAtDate:
    """O(log n) per-team Elo lookups from the saved Elo history."""

    def __init__(self, history: pd.DataFrame) -> None:
        self._hist: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for _, row in history.iterrows():
            d = row["date"].toordinal()
            self._hist[row["home_team"]].append((d, row["elo_home_after"]))
            self._hist[row["away_team"]].append((d, row["elo_away_after"]))
        for team in self._hist:
            self._hist[team].sort(key=lambda x: x[0])
        self._keys = {t: [d for d, _ in lst] for t, lst in self._hist.items()}

    def snapshot(self, date: pd.Timestamp) -> dict[str, float]:
        ordinal = date.toordinal()
        out = {}
        for team, keys in self._keys.items():
            pos = bisect.bisect_left(keys, ordinal) - 1
            if pos >= 0:
                out[team] = self._hist[team][pos][1]
        return out


def rps(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Ranked probability score for ordered (away, draw, home) outcomes."""
    scores = []
    for yt, yp in zip(y_true, proba):
        obs = np.zeros(3)
        obs[int(yt)] = 1
        scores.append(np.sum((np.cumsum(yp) - np.cumsum(obs)) ** 2) / 2)
    return float(np.mean(scores))


def main() -> None:
    results = load_results()
    elo_history = pd.read_csv(
        ROOT / "data" / "processed" / "elo_ratings.csv", parse_dates=["date"]
    )
    print("Building Elo index...")
    elo_index = EloAtDate(elo_history)

    evals = []
    for h in HOLDOUTS:
        rows = results[h["mask"](results)].dropna(subset=["home_score", "away_score"])
        y = np.where(
            rows["home_score"] > rows["away_score"], 2,
            np.where(rows["home_score"] < rows["away_score"], 0, 1),
        )
        evals.append({
            "name": h["name"],
            "ref": h["ref"],
            "rows": rows,
            "y": y,
            "elos": elo_index.snapshot(h["ref"]),
        })
        print(f"{h['name']}: {len(rows)} matches")

    grid = []
    for xi in XIS:
        fitted = {}
        for ev in evals:
            train = results[results["date"] < ev["ref"]]
            dc = DixonColesModel()
            dc.fit(train, reference_date=ev["ref"], xi=xi)
            fitted[ev["name"]] = dc

        for w in WEIGHTS:
            all_y, all_p = [], []
            per_holdout = {}
            for ev in evals:
                engine = MatchEngine(fitted[ev["name"]], elos=ev["elos"], elo_weight=w)
                proba = []
                for _, row in ev["rows"].iterrows():
                    ph, pdr, pa = engine.outcome_probs(
                        row["home_team"], row["away_team"],
                        neutral=bool(row["neutral"]),
                    )
                    proba.append([pa, pdr, ph])  # class order 0=away,1=draw,2=home
                proba = np.array(proba)
                ll = float(log_loss(ev["y"], proba, labels=[0, 1, 2]))
                per_holdout[ev["name"]] = ll
                all_y.append(ev["y"])
                all_p.append(proba)

            y_pool = np.concatenate(all_y)
            p_pool = np.vstack(all_p)
            entry = {
                "xi": xi,
                "elo_weight": w,
                "ll_pooled": float(log_loss(y_pool, p_pool, labels=[0, 1, 2])),
                "rps_pooled": rps(y_pool, p_pool),
                "acc_pooled": float((p_pool.argmax(1) == y_pool).mean()),
                **{f"ll_{k}": v for k, v in per_holdout.items()},
            }
            grid.append(entry)
            print(f"xi={xi:<7} w={w:<5} ll={entry['ll_pooled']:.4f} "
                  f"rps={entry['rps_pooled']:.4f} acc={entry['acc_pooled']:.3f}")

    best = min(grid, key=lambda g: g["ll_pooled"])
    n_pooled = int(sum(len(ev["rows"]) for ev in evals))
    out = {
        "n_matches_pooled": n_pooled,
        "holdouts": {ev["name"]: len(ev["rows"]) for ev in evals},
        "uniform_ll": float(np.log(3)),
        "grid": grid,
        "best": best,
    }
    out_path = ROOT / "data" / "processed" / "backtest_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nBest: xi={best['xi']}, elo_weight={best['elo_weight']}, "
          f"pooled ll={best['ll_pooled']:.4f} (uniform={np.log(3):.4f})")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
