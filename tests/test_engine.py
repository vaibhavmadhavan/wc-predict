"""Tests for the blended match engine."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.match_engine import MatchEngine


class StubDC:
    """Minimal Dixon-Coles stand-in with two teams of known strength."""

    def __init__(self):
        self.rho = -0.12
        self.attack = {"Strong": 0.4, "Weak": -0.4}
        self.defence = {"Strong": -0.4, "Weak": 0.4}
        self.home_advantage = 0.2

    def expected_goals(self, home, away, neutral=False):
        ha = 0.0 if neutral else self.home_advantage
        lam_h = math.exp(self.attack.get(home, 0) + self.defence.get(away, 0) + ha)
        lam_a = math.exp(self.attack.get(away, 0) + self.defence.get(home, 0))
        return lam_h, lam_a


def test_grid_is_normalized():
    engine = MatchEngine(StubDC())
    grid = engine.scoreline_grid("Strong", "Weak")
    assert abs(grid.sum() - 1.0) < 1e-9
    ph, pd_, pa = engine.outcome_probs("Strong", "Weak")
    assert abs(ph + pd_ + pa - 1.0) < 1e-9


def test_stronger_team_favored():
    engine = MatchEngine(StubDC())
    ph, _, pa = engine.outcome_probs("Strong", "Weak")
    assert ph > pa


def test_elo_blend_can_flip_favorite():
    # DC says Strong wins, but Elo massively favors Weak; full Elo weight
    # must flip the favorite.
    engine = MatchEngine(StubDC(), elos={"Strong": 1500, "Weak": 2100}, elo_weight=1.0)
    ph, _, pa = engine.outcome_probs("Strong", "Weak")
    assert pa > ph


def test_sampling_matches_grid():
    engine = MatchEngine(StubDC())
    grid = engine.scoreline_grid("Strong", "Weak")
    p_draw_grid = float(np.trace(grid))
    rng = np.random.default_rng(7)
    draws = sum(
        1 for _ in range(20_000)
        if (lambda s: s[0] == s[1])(engine.sample_score("Strong", "Weak", rng))
    )
    assert abs(draws / 20_000 - p_draw_grid) < 0.015


def test_sampling_reproducible():
    engine = MatchEngine(StubDC())
    a = [engine.sample_score("Strong", "Weak", np.random.default_rng(3)) for _ in range(5)]
    b = [engine.sample_score("Strong", "Weak", np.random.default_rng(3)) for _ in range(5)]
    assert a == b


def test_knockout_resolution():
    engine = MatchEngine(StubDC())
    rng = np.random.default_rng(11)
    for _ in range(200):
        winner, score, method = engine.resolve_knockout("Strong", "Weak", rng)
        assert winner in ("Strong", "Weak")
        assert method in ("FT", "AET", "PEN")
        if method == "FT":
            assert score[0] != score[1]


def test_knockout_win_prob_sums_to_one():
    engine = MatchEngine(StubDC())
    wh, wa = engine.knockout_win_prob("Strong", "Weak")
    assert abs(wh + wa - 1.0) < 1e-9
    assert wh > wa
