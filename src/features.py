"""Build the feature matrix for model training and prediction.

Uses pre-indexed per-team match history for O(n log n) performance
instead of O(n²) naive filtering.
"""

from __future__ import annotations
import bisect
from collections import defaultdict

import pandas as pd
import numpy as np

from .elo import get_elo_at_date, STARTING_ELO
from .data_loader import get_ranking_at_date

TOURNAMENT_WEIGHT = {
    "FIFA World Cup": 4,
    "Confederations Cup": 3,
    "AFC Asian Cup": 3,
    "Africa Cup of Nations": 3,
    "Copa America": 3,
    "UEFA Euro": 3,
    "CONCACAF Gold Cup": 3,
    "FIFA World Cup qualification": 2,
    "AFC Asian Cup qualification": 2,
    "Africa Cup of Nations qualification": 2,
    "Copa America qualification": 2,
    "UEFA Euro qualification": 2,
    "CONCACAF Gold Cup qualification": 2,
    "Friendly": 1,
}

FEATURE_COLS = [
    "elo_home", "elo_away", "elo_diff",
    "rank_home", "rank_away", "rank_diff",
    "home_form10_wr", "away_form10_wr",
    "home_gd10", "away_gd10",
    "home_gf10", "home_ga10",
    "away_gf10", "away_ga10",
    "home_form5_wr", "away_form5_wr",
    "h2h_win_rate", "h2h_gd",
    "home_wc_apps", "away_wc_apps",
    "home_squad23", "away_squad23", "squad_diff",
    "home_squad11", "away_squad11",
    "is_neutral", "tournament_weight",
]


class _TeamIndex:
    """Per-team and per-pair match history for fast form and H2H lookups."""

    def __init__(self) -> None:
        # team -> sorted list of (date_ordinal, gf, ga)
        self._team: dict[str, list] = defaultdict(list)
        # frozenset(team_a, team_b) -> sorted list of (date_ordinal, gf_a, ga_a)
        # gf/ga always from the perspective of the canonically-first team alphabetically
        self._h2h: dict[frozenset, list] = defaultdict(list)

    def build(self, results: pd.DataFrame) -> "_TeamIndex":
        clean = results.dropna(subset=["home_score", "away_score"])
        for _, row in clean.iterrows():
            d = row["date"].toordinal()
            hg, ag = int(row["home_score"]), int(row["away_score"])
            h, a = row["home_team"], row["away_team"]
            # From each team's perspective: (date, gf, ga)
            self._team[h].append((d, hg, ag))
            self._team[a].append((d, ag, hg))
            # H2H: store from perspective of alphabetically-first team
            pair = frozenset([h, a])
            first = min(h, a)
            if first == h:
                self._h2h[pair].append((d, hg, ag))
            else:
                self._h2h[pair].append((d, ag, hg))
        # Sort each list by date
        for k in self._team:
            self._team[k].sort()
        for k in self._h2h:
            self._h2h[k].sort()
        return self

    def _last_n_before(self, lst: list, date_ord: int, n: int) -> list:
        keys = [x[0] for x in lst]
        pos = bisect.bisect_left(keys, date_ord)
        return lst[max(0, pos - n):pos]

    def form_stats(self, team: str, before_date: pd.Timestamp, n: int = 10) -> dict:
        matches = self._last_n_before(self._team.get(team, []), before_date.toordinal(), n)
        if not matches:
            return {"win_rate": 0.5, "goal_diff": 0.0, "goals_scored": 1.0, "goals_conceded": 1.0}
        wins = sum(1 for _, gf, ga in matches if gf > ga)
        draws = sum(1 for _, gf, ga in matches if gf == ga)
        gfs = [gf for _, gf, _ in matches]
        gas = [ga for _, _, ga in matches]
        return {
            "win_rate": (wins + 0.5 * draws) / len(matches),
            "goal_diff": float(np.mean([gf - ga for _, gf, ga in matches])),
            "goals_scored": float(np.mean(gfs)),
            "goals_conceded": float(np.mean(gas)),
        }

    def h2h_stats(
        self, home: str, away: str, before_date: pd.Timestamp, n: int = 10
    ) -> dict:
        pair = frozenset([home, away])
        raw = self._last_n_before(self._h2h.get(pair, []), before_date.toordinal(), n)
        if not raw:
            return {"h2h_win_rate": 0.5, "h2h_gd": 0.0}
        first = min(home, away)
        # Flip perspective to home if needed
        if first != home:
            raw = [(d, ga, gf) for d, gf, ga in raw]
        wins = sum(1 for _, gf, ga in raw if gf > ga)
        draws = sum(1 for _, gf, ga in raw if gf == ga)
        gds = [gf - ga for _, gf, ga in raw]
        return {
            "h2h_win_rate": (wins + 0.5 * draws) / len(raw),
            "h2h_gd": float(np.mean(gds)),
        }


class _WCIndex:
    """Pre-index of World Cup appearances by team and year."""

    def __init__(self, results: pd.DataFrame) -> None:
        wc = results[results["tournament"] == "FIFA World Cup"].copy()
        wc["year"] = wc["date"].dt.year
        self._apps: dict[str, list[int]] = defaultdict(set)
        for _, row in wc.iterrows():
            self._apps[row["home_team"]].add(row["year"])
            self._apps[row["away_team"]].add(row["year"])
        self._apps = {k: sorted(v) for k, v in self._apps.items()}

    def count(self, team: str, before_year: int) -> int:
        years = self._apps.get(team, [])
        return sum(1 for y in years if y < before_year)


class _EloIndex:
    """Pre-index Elo history for O(log n) lookups."""

    def __init__(self, elo_history: pd.DataFrame) -> None:
        self._home: dict[str, list] = defaultdict(list)
        self._away: dict[str, list] = defaultdict(list)
        for _, row in elo_history.iterrows():
            d = row["date"].toordinal()
            self._home[row["home_team"]].append((d, row["elo_home_after"]))
            self._away[row["away_team"]].append((d, row["elo_away_after"]))

    def get(self, team: str, before_date: pd.Timestamp) -> float:
        date_ord = before_date.toordinal()
        candidates = []
        for d, elo in self._home.get(team, []):
            if d < date_ord:
                candidates.append((d, elo))
        for d, elo in self._away.get(team, []):
            if d < date_ord:
                candidates.append((d, elo))
        if not candidates:
            return STARTING_ELO
        return max(candidates, key=lambda x: x[0])[1]


class _RankingIndex:
    """Pre-index rankings for O(log n) lookups."""

    def __init__(self, rankings: pd.DataFrame) -> None:
        self._data: dict[str, list] = defaultdict(list)
        clean = rankings.dropna(subset=["rank"])
        for _, row in clean.iterrows():
            self._data[row["team"]].append((row["date"].toordinal(), int(row["rank"])))
        for team in self._data:
            self._data[team].sort()

    def get(self, team: str, before_date: pd.Timestamp) -> int:
        date_ord = before_date.toordinal()
        entries = self._data.get(team, [])
        pos = bisect.bisect_right([e[0] for e in entries], date_ord) - 1
        if pos < 0:
            return 100
        return entries[pos][1]


def build_feature_matrix(
    results: pd.DataFrame,
    elo_history: pd.DataFrame,
    rankings: pd.DataFrame,
    player_ratings: pd.DataFrame,
    min_year: int = 1993,
) -> pd.DataFrame:
    """Build one feature row per match for all matches from min_year onward."""
    print("  Building indexes...")
    team_idx = _TeamIndex()
    team_idx.build(results)
    wc_idx = _WCIndex(results)
    elo_idx = _EloIndex(elo_history)
    rank_idx = _RankingIndex(rankings)

    squad_map = player_ratings.set_index("team").to_dict("index")
    global_avg = player_ratings["squad_avg_top23"].mean()
    global_top11 = player_ratings["squad_avg_top11"].mean()

    def _squad(team: str) -> tuple[float, float]:
        if team in squad_map:
            s = squad_map[team]
            return s["squad_avg_top23"], s["squad_avg_top11"]
        return global_avg, global_top11

    subset = results[results["date"].dt.year >= min_year].dropna(
        subset=["home_score", "away_score"]
    ).copy()

    print(f"  Computing features for {len(subset):,} matches...")
    rows = []
    for i, (_, match) in enumerate(subset.iterrows()):
        if i % 5000 == 0 and i > 0:
            print(f"    {i:,}/{len(subset):,}")

        home = match["home_team"]
        away = match["away_team"]
        date = match["date"]
        neutral = bool(match.get("neutral", False))

        elo_home = elo_idx.get(home, date)
        elo_away = elo_idx.get(away, date)
        rank_home = rank_idx.get(home, date)
        rank_away = rank_idx.get(away, date)

        fh10 = team_idx.form_stats(home, date, n=10)
        fa10 = team_idx.form_stats(away, date, n=10)
        fh5 = team_idx.form_stats(home, date, n=5)
        fa5 = team_idx.form_stats(away, date, n=5)
        h2h = team_idx.h2h_stats(home, away, date, n=10)
        wc_home = wc_idx.count(home, date.year)
        wc_away = wc_idx.count(away, date.year)
        sq_h23, sq_h11 = _squad(home)
        sq_a23, sq_a11 = _squad(away)

        hg = int(match["home_score"])
        ag = int(match["away_score"])
        result = 2 if hg > ag else (0 if hg < ag else 1)

        rows.append({
            "date": date,
            "home_team": home,
            "away_team": away,
            "tournament": match.get("tournament", "Friendly"),
            "elo_home": elo_home,
            "elo_away": elo_away,
            "elo_diff": elo_home - elo_away,
            "rank_home": rank_home,
            "rank_away": rank_away,
            "rank_diff": rank_home - rank_away,
            "home_form10_wr": fh10["win_rate"],
            "away_form10_wr": fa10["win_rate"],
            "home_gd10": fh10["goal_diff"],
            "away_gd10": fa10["goal_diff"],
            "home_gf10": fh10["goals_scored"],
            "home_ga10": fh10["goals_conceded"],
            "away_gf10": fa10["goals_scored"],
            "away_ga10": fa10["goals_conceded"],
            "home_form5_wr": fh5["win_rate"],
            "away_form5_wr": fa5["win_rate"],
            "h2h_win_rate": h2h["h2h_win_rate"],
            "h2h_gd": h2h["h2h_gd"],
            "home_wc_apps": wc_home,
            "away_wc_apps": wc_away,
            "home_squad23": sq_h23,
            "away_squad23": sq_a23,
            "squad_diff": sq_h23 - sq_a23,
            "home_squad11": sq_h11,
            "away_squad11": sq_a11,
            "is_neutral": int(neutral),
            "tournament_weight": TOURNAMENT_WEIGHT.get(match.get("tournament", "Friendly"), 1),
            "home_goals": hg,
            "away_goals": ag,
            "result": result,
        })

    return pd.DataFrame(rows)


def build_match_features(
    home_team: str,
    away_team: str,
    is_neutral: bool,
    results: pd.DataFrame,
    elo_history: pd.DataFrame,
    rankings: pd.DataFrame,
    player_ratings: pd.DataFrame,
    as_of_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build a single-row feature vector for a future match prediction."""
    if as_of_date is None:
        as_of_date = pd.Timestamp.now()

    team_idx = _TeamIndex()
    team_idx.build(results)
    elo_idx = _EloIndex(elo_history)
    rank_idx = _RankingIndex(rankings)

    squad_map = player_ratings.set_index("team").to_dict("index")
    global_avg = player_ratings["squad_avg_top23"].mean()
    global_top11 = player_ratings["squad_avg_top11"].mean()

    def _squad(t: str) -> tuple[float, float]:
        if t in squad_map:
            s = squad_map[t]
            return s["squad_avg_top23"], s["squad_avg_top11"]
        return global_avg, global_top11

    elo_home = elo_idx.get(home_team, as_of_date)
    elo_away = elo_idx.get(away_team, as_of_date)
    rank_home = rank_idx.get(home_team, as_of_date)
    rank_away = rank_idx.get(away_team, as_of_date)
    fh10 = team_idx.form_stats(home_team, as_of_date, n=10)
    fa10 = team_idx.form_stats(away_team, as_of_date, n=10)
    fh5 = team_idx.form_stats(home_team, as_of_date, n=5)
    fa5 = team_idx.form_stats(away_team, as_of_date, n=5)
    h2h = team_idx.h2h_stats(home_team, away_team, as_of_date, n=10)
    wc_idx = _WCIndex(results)
    wc_home = wc_idx.count(home_team, as_of_date.year)
    wc_away = wc_idx.count(away_team, as_of_date.year)
    sq_h23, sq_h11 = _squad(home_team)
    sq_a23, sq_a11 = _squad(away_team)

    row = {
        "elo_home": elo_home, "elo_away": elo_away, "elo_diff": elo_home - elo_away,
        "rank_home": rank_home, "rank_away": rank_away, "rank_diff": rank_home - rank_away,
        "home_form10_wr": fh10["win_rate"], "away_form10_wr": fa10["win_rate"],
        "home_gd10": fh10["goal_diff"], "away_gd10": fa10["goal_diff"],
        "home_gf10": fh10["goals_scored"], "home_ga10": fh10["goals_conceded"],
        "away_gf10": fa10["goals_scored"], "away_ga10": fa10["goals_conceded"],
        "home_form5_wr": fh5["win_rate"], "away_form5_wr": fa5["win_rate"],
        "h2h_win_rate": h2h["h2h_win_rate"], "h2h_gd": h2h["h2h_gd"],
        "home_wc_apps": wc_home, "away_wc_apps": wc_away,
        "home_squad23": sq_h23, "away_squad23": sq_a23, "squad_diff": sq_h23 - sq_a23,
        "home_squad11": sq_h11, "away_squad11": sq_a11,
        "is_neutral": int(is_neutral),
        "tournament_weight": 4,
    }
    return pd.DataFrame([row])[FEATURE_COLS]
