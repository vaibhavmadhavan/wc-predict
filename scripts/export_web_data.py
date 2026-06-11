"""Build the dark-horse prediction and export all dashboard data for the
static JS frontend (docs/data.js).

Dark horse definition (FIFA-rank based): a team outside the FIFA top 15 in
the final pre-tournament release (June 11, 2026). Precedent, verified from
the ranking history: Morocco entered WC 2022 ranked #22 and reached the
semifinal; Croatia entered WC 2018 ranked #20 and reached the final.

Outputs:
- data/processed/wc2026_dark_horses.csv
- docs/data.js  (window.WC_DATA = {...})
"""

import sys
import json
from pathlib import Path
from itertools import combinations

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from src.match_engine import MatchEngine
from src.data_loader import load_rankings, load_wc2026_groups
from src.simulation import _play_group_match
from src.tournament import (
    compute_group_standings, get_third_place_qualifiers, build_r32_matchups,
)

PROCESSED = ROOT / "data" / "processed"
WEB = ROOT / "docs"
N_JOINT_SIMS = 4000
FIFA_CUTOFF = 15           # outside this FIFA rank = dark horse
FIFA_DEEP_CUTOFF = 30      # deep outsider tier

# Verified from data/raw/fifa_ranking-2024-06-20.csv history
PRECEDENT = {
    "morocco_2022_rank": 22,   # entered WC 2022 #22 -> semifinal
    "croatia_2018_rank": 20,   # entered WC 2018 #20 -> final
}


def joint_dark_horse_probs(engine, groups, rankings, tiers: dict[str, set[str]]) -> dict:
    """For each tier of outsiders, P(at least one reaches SF / final / wins)."""
    rng = np.random.default_rng(2026)
    at_least = {name: {"sf": 0, "final": 0, "champion": 0} for name in tiers}
    for _ in range(N_JOINT_SIMS):
        winners, runners, standings_all = {}, {}, {}
        for g, teams in groups.items():
            res = [_play_group_match(h, a, engine, rng) for h, a in combinations(teams, 2)]
            s = compute_group_standings(res, teams, rankings=rankings)
            standings_all[g] = s
            winners[g], runners[g] = s[0].team, s[1].team
        thirds = get_third_place_qualifiers(standings_all, 8, rankings)
        survivors = [t for p in build_r32_matchups(winners, runners, thirds) for t in p]
        for stage in ["r16", "qf", "sf", "final"]:
            pairs = list(zip(survivors[::2], survivors[1::2]))
            survivors = [engine.resolve_knockout(a, b, rng, neutral=True)[0] for a, b in pairs]
            # reach-key semantics: survivors after the "sf" round label are
            # the 4 semifinalists; after "final", the 2 finalists
            for name, outsiders in tiers.items():
                if stage == "sf" and outsiders & set(survivors):
                    at_least[name]["sf"] += 1
                if stage == "final" and outsiders & set(survivors):
                    at_least[name]["final"] += 1
        champ = engine.resolve_knockout(survivors[0], survivors[1], rng, neutral=True)[0]
        for name, outsiders in tiers.items():
            if champ in outsiders:
                at_least[name]["champion"] += 1
    return {name: {k: v / N_JOINT_SIMS for k, v in d.items()}
            for name, d in at_least.items()}


def main() -> None:
    bundle = joblib.load(PROCESSED / "engine_bundle.joblib")
    engine = MatchEngine(bundle["dc"], elos=bundle["elos"], elo_weight=bundle["elo_weight"])
    dc = bundle["dc"]
    groups = load_wc2026_groups()

    rk = load_rankings()
    latest = rk["date"].max()
    snapshot = rk[rk["date"] == latest].dropna(subset=["rank"])
    fifa_rank = snapshot.set_index("team")["rank"].astype(int).to_dict()
    rankings = fifa_rank  # also used for sim tiebreaks
    print(f"FIFA ranking snapshot: {latest.date()} ({len(fifa_rank)} teams)")

    df = pd.read_csv(PROCESSED / "wc2026_predictions.csv")
    finals = pd.read_csv(PROCESSED / "wc2026_finals.csv")
    backtest = json.loads((PROCESSED / "backtest_results.json").read_text())

    strength = {t: dc.attack[t] - dc.defence[t] for t in df["team"]}
    df["strength_rank"] = df["team"].map(strength).rank(ascending=False).astype(int)
    # unranked (outside top 50) -> sentinel 99
    df["fifa_rank"] = df["team"].map(fifa_rank).fillna(99).astype(int)
    df["is_dark_horse"] = df["fifa_rank"] > FIFA_CUTOFF

    horses = (df[df["is_dark_horse"]]
              .sort_values("sf", ascending=False)
              .reset_index(drop=True))
    horses_out = horses[["team", "group", "fifa_rank", "strength_rank", "exp_points",
                         "win_group", "r32", "r16", "qf", "sf", "final", "champion"]]
    horses_out.to_csv(PROCESSED / "wc2026_dark_horses.csv", index=False)
    print(f"Dark horses (FIFA rank > {FIFA_CUTOFF}): {len(horses)} of 48 teams")
    print(horses_out.head(8).to_string(index=False))

    tiers = {
        "outside_top15_fifa": set(df.loc[df["fifa_rank"] > FIFA_CUTOFF, "team"]),
        "outside_top30_fifa": set(df.loc[df["fifa_rank"] > FIFA_DEEP_CUTOFF, "team"]),
    }
    print(f"\nMeasuring joint dark-horse probabilities ({N_JOINT_SIMS} sims)...")
    joint = joint_dark_horse_probs(engine, groups, rankings, tiers)
    for name, d in joint.items():
        print(f"{name:>20}: SF {d['sf']:.1%} | final {d['final']:.1%} "
              f"| champion {d['champion']:.1%}")

    payload = {
        "meta": {
            "generated": str(pd.Timestamp.now().date()),
            "n_sims": 20000,
            "model_reference": bundle["reference_date"],
            "ranking_release": str(latest.date()),
            "xi": bundle["xi"],
            "elo_weight": bundle["elo_weight"],
            "half_life_days": int(np.log(2) / bundle["xi"]),
            "holdout_logloss": backtest["best"]["ll_pooled"],
            "uniform_logloss": backtest["uniform_ll"],
            "holdouts": backtest["holdouts"],
        },
        "teams": df[["team", "group", "fifa_rank", "strength_rank", "is_dark_horse",
                     "exp_points", "win_group", "third_qualified",
                     "r32", "r16", "qf", "sf", "final", "champion"]].to_dict(orient="records"),
        "finals": finals.head(10).to_dict(orient="records"),
        "dark_horses": {
            "cutoff": FIFA_CUTOFF,
            "deep_cutoff": FIFA_DEEP_CUTOFF,
            "precedent": PRECEDENT,
            "joint": joint,
            "teams": horses_out.head(12).to_dict(orient="records"),
        },
        "groups": {g: ts for g, ts in groups.items()},
    }

    WEB.mkdir(exist_ok=True)
    (WEB / "data.js").write_text(
        "window.WC_DATA = " + json.dumps(payload, indent=1) + ";\n",
        encoding="utf-8",
    )
    print(f"\nSaved -> {PROCESSED / 'wc2026_dark_horses.csv'}")
    print(f"Saved -> {WEB / 'data.js'}")


if __name__ == "__main__":
    main()
