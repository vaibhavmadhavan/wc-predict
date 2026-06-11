"""Fit the production prediction engine for the 2026 World Cup.

- Dixon-Coles refit on all played matches up to today, using the tuned xi.
- Current Elo ratings from the recomputed history.
- Bundle saved to data/processed/engine_bundle.joblib for the simulation
  and the dashboard.
- Also retrains an honestly-split XGBoost baseline (strictly pre-2022 train,
  stale squad features dropped) so the dashboard can report fair metrics.
"""

import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.data_loader import load_results
from src.dixon_coles import DixonColesModel
from src.elo import get_current_elos
from src.match_engine import MatchEngine

PROCESSED = ROOT / "data" / "processed"
SQUAD_COLS = ["home_squad23", "away_squad23", "squad_diff", "home_squad11", "away_squad11"]


def fit_engine(backtest: dict) -> None:
    xi = backtest["best"]["xi"]
    elo_weight = backtest["best"]["elo_weight"]

    results = load_results()
    played = results.dropna(subset=["home_score", "away_score"])
    ref = played["date"].max()
    print(f"Fitting production DC: xi={xi}, reference date={ref.date()}")

    dc = DixonColesModel()
    dc.fit(played, reference_date=ref, xi=xi)

    elo_history = pd.read_csv(PROCESSED / "elo_ratings.csv", parse_dates=["date"])
    elos = get_current_elos(elo_history)

    bundle = {
        "dc": dc,
        "elos": elos,
        "elo_weight": elo_weight,
        "xi": xi,
        "reference_date": str(ref.date()),
        "created_at": str(pd.Timestamp.now()),
    }
    joblib.dump(bundle, PROCESSED / "engine_bundle.joblib")
    print(f"Saved -> {PROCESSED / 'engine_bundle.joblib'}")

    engine = MatchEngine(dc, elos=elos, elo_weight=elo_weight)
    strength = sorted(
        ((t, dc.attack[t] - dc.defence[t]) for t in dc.attack),
        key=lambda x: -x[1],
    )[:10]
    print("\nDC top 10 strength (attack - defence):")
    for t, s in strength:
        print(f"  {t:<25} {s:6.2f}")
    ph, pdr, pa = engine.outcome_probs("Spain", "Argentina", neutral=True)
    print(f"\nSanity Spain v Argentina (blended): H {ph:.3f} / D {pdr:.3f} / A {pa:.3f}")


def fit_xgb_baseline(backtest: dict) -> dict:
    """Honest XGB baseline: train strictly before the 2022 WC, eval on it."""
    from xgboost import XGBClassifier
    from src.models import XGB_PARAMS
    from src.features import FEATURE_COLS

    cols = [c for c in FEATURE_COLS if c not in SQUAD_COLS]
    feats = pd.read_csv(PROCESSED / "model_dataset.csv", parse_dates=["date"])
    cutoff = pd.Timestamp("2022-11-19")
    train = feats[feats["date"] < cutoff]
    test = feats[(feats["tournament"] == "FIFA World Cup") & (feats["date"].dt.year == 2022)]
    print(f"\nXGB honest baseline: train={len(train):,} (< {cutoff.date()}), test={len(test)}")

    model = XGBClassifier(**XGB_PARAMS)
    model.fit(train[cols], train["result"])
    proba = model.predict_proba(test[cols])
    ll = float(log_loss(test["result"], proba, labels=[0, 1, 2]))
    acc = float((proba.argmax(1) == test["result"]).mean())
    print(f"XGB honest: ll={ll:.4f}, acc={acc:.3f}")
    return {
        "ll_WC2022": ll,
        "acc_WC2022": acc,
        "n_features": len(cols),
        "note": "trained strictly pre-2022-WC; stale squad features dropped",
    }


def main() -> None:
    bt_path = PROCESSED / "backtest_results.json"
    backtest = json.loads(bt_path.read_text())

    fit_engine(backtest)
    backtest["xgb_honest"] = fit_xgb_baseline(backtest)
    bt_path.write_text(json.dumps(backtest, indent=2))
    print(f"\nUpdated -> {bt_path}")


if __name__ == "__main__":
    main()
