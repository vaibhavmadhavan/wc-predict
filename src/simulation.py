"""Monte Carlo simulation of the 2026 FIFA World Cup."""

from __future__ import annotations
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from tqdm import tqdm

from .match_engine import MatchEngine
from .tournament import (
    MatchResult,
    TeamRecord,
    compute_group_standings,
    get_third_place_qualifiers,
    build_r32_matchups,
)

# Co-hosts get home advantage in their group matches (they play those at home
# venues). Knockout venues depend on the path, so knockouts stay neutral.
HOSTS = {"United States", "Mexico", "Canada"}

# Monotone "reached stage" keys, in order
REACH_KEYS = ["r32", "r16", "qf", "sf", "final", "champion"]


class SimulationResults:
    """Aggregated outcomes across n_sims tournament simulations."""

    def __init__(self, n_sims: int, groups: dict[str, list[str]]) -> None:
        self.n_sims = n_sims
        self.groups = groups
        self.team_group = {t: g for g, ts in groups.items() for t in ts}
        self.counts: dict[str, dict[str, int]] = {
            t: defaultdict(int) for t in self.team_group
        }
        self.points_sum: dict[str, int] = {t: 0 for t in self.team_group}
        self.final_pairs: Counter[tuple[str, str]] = Counter()

    def record(self, team: str, key: str) -> None:
        self.counts[team][key] += 1

    def probability(self, team: str, key: str) -> float:
        return self.counts[team].get(key, 0) / self.n_sims

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for team, group in self.team_group.items():
            row = {
                "team": team,
                "group": group,
                "exp_points": self.points_sum[team] / self.n_sims,
                "win_group": self.probability(team, "win_group"),
                "third_qualified": self.probability(team, "third_q"),
            }
            for key in REACH_KEYS:
                row[key] = self.probability(team, key)
            rows.append(row)
        df = pd.DataFrame(rows).sort_values(
            ["champion", "final", "sf"], ascending=False
        ).reset_index(drop=True)
        return df

    def finals_dataframe(self, top: int = 25) -> pd.DataFrame:
        rows = [
            {"team_a": a, "team_b": b, "probability": c / self.n_sims}
            for (a, b), c in self.final_pairs.most_common(top)
        ]
        return pd.DataFrame(rows)

    def print_top(self, n: int = 16) -> None:
        df = self.to_dataframe()
        print(f"\n{'Rank':<5} {'Team':<28} {'Win%':>7} {'Final%':>7} {'SF%':>7} {'QF%':>7}")
        print("-" * 65)
        for i, row in df.head(n).iterrows():
            print(f"{i+1:<5} {row['team']:<28} "
                  f"{row['champion']*100:>6.1f}% "
                  f"{row['final']*100:>6.1f}% "
                  f"{row['sf']*100:>6.1f}% "
                  f"{row['qf']*100:>6.1f}%")


def _play_group_match(
    home: str, away: str, engine: MatchEngine, rng: np.random.Generator
) -> MatchResult:
    """Sample one group match; co-hosts get home advantage."""
    if away in HOSTS and home not in HOSTS:
        home, away = away, home
    neutral = home not in HOSTS
    hg, ag = engine.sample_score(home, away, rng, neutral=neutral)
    return MatchResult(home=home, away=away, home_goals=hg, away_goals=ag)


def run_simulation(
    groups: dict[str, list[str]],
    engine: MatchEngine,
    n_sims: int = 10_000,
    rankings: dict[str, int] | None = None,
    seed: int | None = None,
    progress: bool = True,
) -> SimulationResults:
    """Simulate the full 2026 World Cup n_sims times.

    Parameters
    ----------
    groups : dict mapping group label ('A'..'L') to list of 4 team names
    engine : MatchEngine (blended DC + Elo)
    rankings : team -> FIFA rank, used only for deep tiebreaks
    """
    sim = SimulationResults(n_sims=n_sims, groups=groups)
    rng = np.random.default_rng(seed)

    iterator = range(n_sims)
    if progress:
        iterator = tqdm(iterator, desc="Simulating tournaments")

    for _ in iterator:
        group_winners: dict[str, str] = {}
        group_runners_up: dict[str, str] = {}
        all_standings: dict[str, list[TeamRecord]] = {}

        # --- Group stage ---
        for label, teams in groups.items():
            results = [
                _play_group_match(h, a, engine, rng)
                for h, a in combinations(teams, 2)
            ]
            standings = compute_group_standings(results, teams, rankings=rankings)
            all_standings[label] = standings
            group_winners[label] = standings[0].team
            group_runners_up[label] = standings[1].team
            for rec in standings:
                sim.points_sum[rec.team] += rec.points
            sim.record(standings[0].team, "win_group")

        # --- Third-place qualification ---
        thirds = get_third_place_qualifiers(all_standings, n=8, rankings=rankings)
        for _, team in thirds:
            sim.record(team, "third_q")

        # --- Knockout bracket (official template, bracket order) ---
        matchups = build_r32_matchups(group_winners, group_runners_up, thirds)
        survivors = [t for pair in matchups for t in pair]
        for t in survivors:
            sim.record(t, "r32")

        for reach_key in ["r16", "qf", "sf", "final"]:
            pairs = list(zip(survivors[::2], survivors[1::2]))
            survivors = [
                engine.resolve_knockout(a, b, rng, neutral=True)[0]
                for a, b in pairs
            ]
            for t in survivors:
                sim.record(t, reach_key)

        # --- Final ---
        finalist_a, finalist_b = survivors
        champion = engine.resolve_knockout(finalist_a, finalist_b, rng, neutral=True)[0]
        sim.record(champion, "champion")
        sim.final_pairs[tuple(sorted((finalist_a, finalist_b)))] += 1

    return sim
