"""Shared match-prediction engine: Dixon-Coles goal rates blended with Elo.

Both the tournament simulation and the dashboard go through this class, so a
single-match prediction can never contradict the tournament probabilities.

Blending: total expected goals come from Dixon-Coles; the share of those goals
between the two teams is a weighted mix of the DC share and the Elo expected
score. `elo_weight` is tuned by scripts/tune_model.py on held-out tournaments.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import poisson

GRID_GOALS = 10  # scoreline grid covers 0..GRID_GOALS goals per side
ELO_HOME_ADVANTAGE = 100.0
ET_FRACTION = 1.0 / 3.0  # extra time = 30 min at the regulation scoring rate
_SHARE_CLIP = (0.03, 0.97)


class MatchEngine:
    """Predict and sample match outcomes from a fitted DC model + Elo ratings."""

    def __init__(
        self,
        dc,
        elos: dict[str, float] | None = None,
        elo_weight: float = 0.0,
    ) -> None:
        self.dc = dc
        self.elos = elos or {}
        self.elo_weight = float(elo_weight)
        self._grid_cache: dict[tuple, np.ndarray] = {}
        self._cum_cache: dict[tuple, np.ndarray] = {}

    # ── expected goals ───────────────────────────────────────────────────

    def lambdas(self, home: str, away: str, neutral: bool = True) -> tuple[float, float]:
        """Blended expected goals for each side."""
        lam_h, lam_a = self.dc.expected_goals(home, away, neutral=neutral)
        total = lam_h + lam_a
        if self.elos and self.elo_weight > 0 and total > 0:
            elo_h = self.elos.get(home, 1500.0)
            elo_a = self.elos.get(away, 1500.0)
            if not neutral:
                elo_h += ELO_HOME_ADVANTAGE
            elo_expected_h = 1.0 / (1.0 + 10.0 ** ((elo_a - elo_h) / 400.0))
            share_h = (
                self.elo_weight * elo_expected_h
                + (1.0 - self.elo_weight) * (lam_h / total)
            )
            share_h = min(max(share_h, _SHARE_CLIP[0]), _SHARE_CLIP[1])
            lam_h, lam_a = total * share_h, total * (1.0 - share_h)
        return lam_h, lam_a

    # ── probability grids ────────────────────────────────────────────────

    def scoreline_grid(self, home: str, away: str, neutral: bool = True) -> np.ndarray:
        """(G+1, G+1) matrix of P(home=i, away=j), rho-corrected and normalized."""
        key = (home, away, neutral)
        if key in self._grid_cache:
            return self._grid_cache[key]

        lam_h, lam_a = self.lambdas(home, away, neutral)
        goals = np.arange(GRID_GOALS + 1)
        ph = poisson.pmf(goals, lam_h)
        pa = poisson.pmf(goals, lam_a)
        grid = np.outer(ph, pa)

        # Dixon-Coles low-score correction
        rho = self.dc.rho
        grid[0, 0] *= 1 - lam_h * lam_a * rho
        grid[1, 0] *= 1 + lam_a * rho
        grid[0, 1] *= 1 + lam_h * rho
        grid[1, 1] *= 1 - rho
        grid = np.clip(grid, 0.0, None)
        grid /= grid.sum()

        self._grid_cache[key] = grid
        return grid

    def outcome_probs(self, home: str, away: str, neutral: bool = True) -> tuple[float, float, float]:
        """(p_home_win, p_draw, p_away_win) over 90 minutes."""
        grid = self.scoreline_grid(home, away, neutral)
        p_home = float(np.tril(grid, -1).sum())  # home goals (rows) > away goals (cols)
        p_draw = float(np.trace(grid))
        p_away = float(np.triu(grid, 1).sum())
        return p_home, p_draw, p_away

    def top_scorelines(
        self, home: str, away: str, neutral: bool = True, n: int = 5
    ) -> list[tuple[tuple[int, int], float]]:
        grid = self.scoreline_grid(home, away, neutral)
        flat = [((hg, ag), float(grid[hg, ag]))
                for hg in range(GRID_GOALS + 1) for ag in range(GRID_GOALS + 1)]
        flat.sort(key=lambda x: -x[1])
        return flat[:n]

    # ── sampling ─────────────────────────────────────────────────────────

    def sample_score(
        self, home: str, away: str, rng: np.random.Generator, neutral: bool = True
    ) -> tuple[int, int]:
        """Sample a 90-minute scoreline from the rho-corrected grid."""
        key = (home, away, neutral)
        cum = self._cum_cache.get(key)
        if cum is None:
            cum = np.cumsum(self.scoreline_grid(home, away, neutral).ravel())
            self._cum_cache[key] = cum
        idx = int(np.searchsorted(cum, rng.random()))
        hg, ag = divmod(idx, GRID_GOALS + 1)
        return hg, ag

    def resolve_knockout(
        self, home: str, away: str, rng: np.random.Generator, neutral: bool = True
    ) -> tuple[str, tuple[int, int], str]:
        """Play a knockout tie: 90 minutes, then extra time, then penalties.

        Returns (winner, (home_goals, away_goals) after 90', decided_by) where
        decided_by is one of 'FT', 'AET', 'PEN'.
        """
        hg, ag = self.sample_score(home, away, rng, neutral)
        if hg != ag:
            return (home if hg > ag else away), (hg, ag), "FT"

        lam_h, lam_a = self.lambdas(home, away, neutral)
        et_h = int(rng.poisson(lam_h * ET_FRACTION))
        et_a = int(rng.poisson(lam_a * ET_FRACTION))
        if et_h != et_a:
            return (home if et_h > et_a else away), (hg, ag), "AET"

        return (home if rng.random() < 0.5 else away), (hg, ag), "PEN"

    # ── analytic knockout probability (for the dashboard) ────────────────

    def knockout_win_prob(self, home: str, away: str, neutral: bool = True) -> tuple[float, float]:
        """P(home advances), P(away advances) including extra time + penalties."""
        p_h, p_d, p_a = self.outcome_probs(home, away, neutral)

        lam_h, lam_a = self.lambdas(home, away, neutral)
        goals = np.arange(GRID_GOALS + 1)
        et_grid = np.outer(poisson.pmf(goals, lam_h * ET_FRACTION),
                           poisson.pmf(goals, lam_a * ET_FRACTION))
        et_grid /= et_grid.sum()
        p_h_et = float(np.tril(et_grid, -1).sum())
        p_d_et = float(np.trace(et_grid))
        p_a_et = float(np.triu(et_grid, 1).sum())

        win_h = p_h + p_d * (p_h_et + 0.5 * p_d_et)
        win_a = p_a + p_d * (p_a_et + 0.5 * p_d_et)
        return win_h, win_a
