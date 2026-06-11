"""Smoke test: full tournament simulation with a uniform-strength engine."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.match_engine import MatchEngine
from src.simulation import run_simulation


class FlatDC:
    """All teams equal: every match is ~1.3 goals each way."""

    rho = -0.1
    home_advantage = 0.2

    def expected_goals(self, home, away, neutral=False):
        return (1.3 + (0.0 if neutral else 0.25)), 1.3


def _fake_groups():
    labels = "ABCDEFGHIJKL"
    teams = [f"Team{idx:02d}" for idx in range(48)]
    return {g: teams[i * 4:(i + 1) * 4] for i, g in enumerate(labels)}


def test_simulation_bookkeeping():
    groups = _fake_groups()
    engine = MatchEngine(FlatDC())
    n = 40
    sim = run_simulation(groups, engine, n_sims=n, seed=1, progress=False)
    df = sim.to_dataframe()

    assert len(df) == 48
    # exactly one champion and 12 group winners per simulation
    assert abs(df["champion"].sum() - 1.0) < 1e-9
    assert abs(df["win_group"].sum() - 12.0) < 1e-9
    # 32 teams reach the R32, 2 the final, 8 qualify as thirds
    assert abs(df["r32"].sum() - 32.0) < 1e-9
    assert abs(df["final"].sum() - 2.0) < 1e-9
    assert abs(df["third_qualified"].sum() - 8.0) < 1e-9
    # reach probabilities are monotone non-increasing through the bracket
    for _, row in df.iterrows():
        seq = [row["r32"], row["r16"], row["qf"], row["sf"], row["final"], row["champion"]]
        assert all(a >= b - 1e-12 for a, b in zip(seq, seq[1:]))
    # group points within [0, 9]
    assert df["exp_points"].between(0, 9).all()
    # finals tally matches sim count
    assert sum(sim.final_pairs.values()) == n
