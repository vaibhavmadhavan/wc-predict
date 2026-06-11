"""Rolling Elo rating calculator for international football."""

import math
import pandas as pd

# Tournament type weights for K-factor scaling
TOURNAMENT_WEIGHTS = {
    "FIFA World Cup": 4,
    "Confederations Cup": 3,
    "AFC Asian Cup": 3,
    "Africa Cup of Nations": 3,
    "Copa America": 3,
    "UEFA Euro": 3,
    "CONCACAF Gold Cup": 3,
    "OFC Nations Cup": 3,
    "FIFA World Cup qualification": 2,
    "AFC Asian Cup qualification": 2,
    "Africa Cup of Nations qualification": 2,
    "Copa America qualification": 2,
    "UEFA Euro qualification": 2,
    "CONCACAF Gold Cup qualification": 2,
    "UEFA Nations League": 2,
    "CONCACAF Nations League": 2,
    "Friendly": 1,
}

BASE_K = 30
HOME_ADVANTAGE = 100
STARTING_ELO = 1500
# Annual regression factor: inactive teams regress 1/3 toward 1500 per year
REGRESSION_FACTOR = 0.33


def _tournament_k(tournament: str) -> float:
    weight = TOURNAMENT_WEIGHTS.get(tournament, 1)
    return BASE_K * weight


def _goal_diff_multiplier(gd: int) -> float:
    """Club World Cup-style multiplier for large margins."""
    gd = abs(gd)
    if gd <= 1:
        return 1.0
    elif gd == 2:
        return 1.5
    else:
        return 1.75 + (gd - 3) * 0.25


def _expected(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((elo_b - elo_a) / 400))


def compute_elo_ratings(results: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling Elo ratings for every team across all matches.

    Parameters
    ----------
    results : DataFrame with columns date, home_team, away_team,
              home_score, away_score, tournament, neutral (bool).

    Returns
    -------
    DataFrame with columns: date, home_team, away_team,
        elo_home_before, elo_away_before,
        elo_home_after, elo_away_after.
    """
    elos: dict[str, float] = {}
    last_match_date: dict[str, pd.Timestamp] = {}
    records = []

    results = results.dropna(subset=["home_score", "away_score"]).copy()

    for _, row in results.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        date = row["date"]
        neutral = bool(row.get("neutral", False))

        # Initialize new teams
        if home not in elos:
            elos[home] = STARTING_ELO
        if away not in elos:
            elos[away] = STARTING_ELO

        # Regress toward mean for long-inactive teams
        for team in (home, away):
            if team in last_match_date:
                years_inactive = (date - last_match_date[team]).days / 365.25
                if years_inactive >= 1:
                    elos[team] += (STARTING_ELO - elos[team]) * REGRESSION_FACTOR * min(years_inactive, 3) / 3

        elo_home_before = elos[home]
        elo_away_before = elos[away]

        # Apply home advantage to expected calculation (not to rating itself)
        home_adj = 0 if neutral else HOME_ADVANTAGE
        exp_home = _expected(elo_home_before + home_adj, elo_away_before)
        exp_away = 1 - exp_home

        home_goals = int(row["home_score"])
        away_goals = int(row["away_score"])
        gd = home_goals - away_goals

        if gd > 0:
            actual_home, actual_away = 1.0, 0.0
        elif gd < 0:
            actual_home, actual_away = 0.0, 1.0
        else:
            actual_home, actual_away = 0.5, 0.5

        K = _tournament_k(row.get("tournament", "Friendly"))
        gd_mult = _goal_diff_multiplier(gd)

        delta = K * gd_mult * (actual_home - exp_home)
        elos[home] = elo_home_before + delta
        elos[away] = elo_away_before - delta

        last_match_date[home] = date
        last_match_date[away] = date

        records.append({
            "date": date,
            "home_team": home,
            "away_team": away,
            "elo_home_before": elo_home_before,
            "elo_away_before": elo_away_before,
            "elo_home_after": elos[home],
            "elo_away_after": elos[away],
        })

    return pd.DataFrame(records)


def get_current_elos(elo_history: pd.DataFrame) -> dict[str, float]:
    """Return the most recent Elo for every team."""
    current: dict[str, float] = {}
    for _, row in elo_history.iterrows():
        current[row["home_team"]] = row["elo_home_after"]
        current[row["away_team"]] = row["elo_away_after"]
    return current


def get_elo_at_date(
    elo_history: pd.DataFrame, team: str, date: pd.Timestamp
) -> float:
    """Return a team's Elo immediately before `date` (last match before it)."""
    home_rows = elo_history[(elo_history["home_team"] == team) & (elo_history["date"] < date)]
    away_rows = elo_history[(elo_history["away_team"] == team) & (elo_history["date"] < date)]

    candidates = []
    if not home_rows.empty:
        last = home_rows.iloc[-1]
        candidates.append((last["date"], last["elo_home_after"]))
    if not away_rows.empty:
        last = away_rows.iloc[-1]
        candidates.append((last["date"], last["elo_away_after"]))

    if not candidates:
        return STARTING_ELO
    return max(candidates, key=lambda x: x[0])[1]


def win_probability_from_elo(elo_home: float, elo_away: float, neutral: bool = False) -> tuple[float, float, float]:
    """Estimate (p_home_win, p_draw, p_away_win) from Elo ratings.

    Uses a simple draw probability derived from Elo difference.
    """
    home_adj = 0 if neutral else HOME_ADVANTAGE
    elo_diff = (elo_home + home_adj) - elo_away
    # Base expected score (ignoring draw)
    p_home_raw = 1 / (1 + 10 ** (-elo_diff / 400))
    # Draw probability peaks near 0 elo diff; empirically ~25-30% in international football
    draw_base = 0.28
    draw_factor = draw_base * math.exp(-abs(elo_diff) / 800)
    p_home = p_home_raw * (1 - draw_factor)
    p_away = (1 - p_home_raw) * (1 - draw_factor)
    p_draw = 1 - p_home - p_away
    return p_home, p_draw, p_away
