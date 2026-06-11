"""Dixon-Coles Poisson model for predicting football match scores.

Vectorized implementation for fast MLE fitting.
"""

import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

MAX_GOALS = 7
XI = 0.005  # default time-decay rate (per day); fit() accepts an override
MAX_DAYS = 2000  # default window; fit() derives one from xi when not given


def _time_weight(days_ago: np.ndarray, xi: float = XI) -> np.ndarray:
    return np.exp(-xi * days_ago)


def _rho_correction_vec(
    hg: np.ndarray, ag: np.ndarray, lam_h: np.ndarray, lam_a: np.ndarray, rho: float
) -> np.ndarray:
    """Vectorized Dixon-Coles rho correction."""
    corr = np.ones(len(hg))
    m00 = (hg == 0) & (ag == 0)
    m10 = (hg == 1) & (ag == 0)
    m01 = (hg == 0) & (ag == 1)
    m11 = (hg == 1) & (ag == 1)
    corr[m00] = 1 - lam_h[m00] * lam_a[m00] * rho
    corr[m10] = 1 + lam_a[m10] * rho
    corr[m01] = 1 + lam_h[m01] * rho
    corr[m11] = 1 - rho
    return np.clip(corr, 1e-10, None)


class DixonColesModel:
    """Fit and predict using the Dixon-Coles (1997) method.

    Vectorized MLE for fast fitting on large match datasets.
    """

    def __init__(self) -> None:
        self.attack: dict[str, float] = {}
        self.defence: dict[str, float] = {}
        self.home_advantage: float = 0.3
        self.rho: float = -0.1
        self.xi: float = XI
        self._teams: list[str] = []
        self._fitted = False

    def fit(
        self,
        matches: pd.DataFrame,
        reference_date: pd.Timestamp | None = None,
        max_days: int | None = None,
        xi: float = XI,
    ) -> "DixonColesModel":
        """Fit on matches DataFrame. Automatically filters to recent matches.

        xi : exponential time-decay per day. When max_days is not given, the
        window is derived so dropped matches have weight < ~0.1% (capped 10y).
        """
        if reference_date is None:
            reference_date = matches["date"].max()
        if max_days is None:
            max_days = min(int(6.9 / xi), 3650)
        self.xi = xi

        matches = matches.dropna(subset=["home_score", "away_score"]).copy()
        matches["days_ago"] = (reference_date - matches["date"]).dt.days.clip(lower=0)
        # Drop near-zero-weight matches for speed
        matches = matches[matches["days_ago"] <= max_days].copy()
        matches["weight"] = _time_weight(matches["days_ago"].values, xi)

        print(f"  Fitting on {len(matches):,} matches (last {max_days} days)...")
        teams = sorted(set(matches["home_team"]) | set(matches["away_team"]))
        self._teams = teams
        n = len(teams)
        idx = {t: i for i, t in enumerate(teams)}

        # Pre-extract arrays for vectorized likelihood
        h_idx = np.array([idx[t] for t in matches["home_team"]], dtype=np.int32)
        a_idx = np.array([idx[t] for t in matches["away_team"]], dtype=np.int32)
        hg = matches["home_score"].values.astype(np.int32)
        ag = matches["away_score"].values.astype(np.int32)
        w = matches["weight"].values

        # Pre-compute Poisson log-PMFs for goals 0..MAX_GOALS+3
        # pmf_table[k] = log(k!) used in Poisson log-PMF = k*log(lam) - lam - log(k!)
        log_factorials = np.array([math.lgamma(k + 1) for k in range(MAX_GOALS + 10)])

        def _neg_ll(params: np.ndarray) -> float:
            atk = params[:n]
            dfn = params[n:2*n]
            home_adv = params[-2]
            rho = params[-1]

            lam_h = np.exp(atk[h_idx] + dfn[a_idx] + home_adv)
            lam_a = np.exp(atk[a_idx] + dfn[h_idx])

            # Poisson log-PMF: hg*log(lam_h) - lam_h - log(hg!)
            log_ph = hg * np.log(np.clip(lam_h, 1e-10, None)) - lam_h - log_factorials[np.clip(hg, 0, MAX_GOALS + 9)]
            log_pa = ag * np.log(np.clip(lam_a, 1e-10, None)) - lam_a - log_factorials[np.clip(ag, 0, MAX_GOALS + 9)]

            rho_corr = _rho_correction_vec(hg, ag, lam_h, lam_a, rho)
            log_rho = np.log(rho_corr)

            ll = w * (log_ph + log_pa + log_rho)
            return -ll.sum()

        # Init: attack from avg goals scored, defence from avg goals conceded
        goals_scored = np.zeros(n)
        goals_conceded = np.zeros(n)
        match_count = np.zeros(n)
        for i, (hi, ai, hgs, ags) in enumerate(zip(h_idx, a_idx, hg, ag)):
            goals_scored[hi] += hgs
            goals_conceded[hi] += ags
            goals_scored[ai] += ags
            goals_conceded[ai] += hgs
            match_count[hi] += 1
            match_count[ai] += 1
        match_count = np.maximum(match_count, 1)
        avg_scored = goals_scored / match_count
        avg_conceded = goals_conceded / match_count
        global_avg = avg_scored.mean()
        x0 = np.concatenate([
            np.log(np.clip(avg_scored / global_avg, 0.1, 3)),  # attack
            np.log(np.clip(avg_conceded / global_avg, 0.1, 3)),  # defence
            [0.3, -0.1],  # home_adv, rho
        ])
        # Fix first team attack at 0 for identifiability
        x0[0] = 0.0

        bounds = (
            [(0.0, 0.0)] +            # attack[0] fixed
            [(None, None)] * (n - 1) + # attack[1:]
            [(None, None)] * n +       # defence
            [(0.0, 1.0)] +             # home_adv
            [(-0.99, 0.99)]            # rho
        )

        res = minimize(
            _neg_ll,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2000, "ftol": 1e-9, "maxfun": 1_000_000},
        )
        print(f"  Optimization: success={res.success}, iters={res.nit}")

        params = res.x
        self.attack = {t: float(params[idx[t]]) for t in teams}
        self.defence = {t: float(params[n + idx[t]]) for t in teams}
        self.home_advantage = float(params[-2])
        self.rho = float(params[-1])
        self._fitted = True
        return self

    def _lambdas(self, home: str, away: str, neutral: bool = False) -> tuple[float, float]:
        cache_key = (home, away, neutral)
        if hasattr(self, "_lambda_cache") and cache_key in self._lambda_cache:
            return self._lambda_cache[cache_key]
        global_atk = float(np.mean(list(self.attack.values()))) if self.attack else 0.0
        global_def = float(np.mean(list(self.defence.values()))) if self.defence else 0.0
        atk_h = self.attack.get(home, global_atk)
        def_h = self.defence.get(home, global_def)
        atk_a = self.attack.get(away, global_atk)
        def_a = self.defence.get(away, global_def)
        home_adv = 0.0 if neutral else self.home_advantage
        lam_h = math.exp(atk_h + def_a + home_adv)
        lam_a = math.exp(atk_a + def_h)
        result = (lam_h, lam_a)
        if not hasattr(self, "_lambda_cache"):
            self._lambda_cache: dict = {}
        self._lambda_cache[cache_key] = result
        return result

    def predict_scoreline_probs(
        self, home: str, away: str, neutral: bool = False
    ) -> dict[tuple[int, int], float]:
        lam_h, lam_a = self._lambdas(home, away, neutral)
        probs: dict[tuple[int, int], float] = {}
        for hg in range(MAX_GOALS + 1):
            for ag in range(MAX_GOALS + 1):
                rc = 1.0
                if hg == 0 and ag == 0:
                    rc = 1 - lam_h * lam_a * self.rho
                elif hg == 1 and ag == 0:
                    rc = 1 + lam_a * self.rho
                elif hg == 0 and ag == 1:
                    rc = 1 + lam_h * self.rho
                elif hg == 1 and ag == 1:
                    rc = 1 - self.rho
                p = poisson.pmf(hg, lam_h) * poisson.pmf(ag, lam_a) * max(rc, 0)
                probs[(hg, ag)] = max(p, 0.0)
        total = sum(probs.values())
        return {k: v / total for k, v in probs.items()}

    def predict_outcome_probs(
        self, home: str, away: str, neutral: bool = False
    ) -> tuple[float, float, float]:
        grid = self.predict_scoreline_probs(home, away, neutral)
        p_home = sum(p for (hg, ag), p in grid.items() if hg > ag)
        p_draw = sum(p for (hg, ag), p in grid.items() if hg == ag)
        p_away = sum(p for (hg, ag), p in grid.items() if ag > hg)
        return p_home, p_draw, p_away

    def sample_score(
        self, home: str, away: str, neutral: bool = False, rng: np.random.Generator | None = None
    ) -> tuple[int, int]:
        """Fast direct Poisson sampling (skips full grid construction)."""
        if rng is None:
            rng = np.random.default_rng()
        lam_h, lam_a = self._lambdas(home, away, neutral)
        return int(rng.poisson(lam_h)), int(rng.poisson(lam_a))

    def expected_goals(self, home: str, away: str, neutral: bool = False) -> tuple[float, float]:
        return self._lambdas(home, away, neutral)
