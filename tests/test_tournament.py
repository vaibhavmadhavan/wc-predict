"""Tests for 2026 tournament rules: tiebreakers, thirds, official bracket."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tournament import (
    MatchResult,
    TeamRecord,
    compute_group_standings,
    get_third_place_qualifiers,
    build_r32_matchups,
    R32_TEMPLATE,
)


def _mr(h, a, hg, ag):
    return MatchResult(home=h, away=a, home_goals=hg, away_goals=ag)


class TestGroupTiebreakers:
    def test_clean_points_order(self):
        teams = ["A", "B", "C", "D"]
        results = [
            _mr("A", "B", 1, 0), _mr("A", "C", 1, 0), _mr("A", "D", 1, 0),
            _mr("B", "C", 1, 0), _mr("B", "D", 1, 0), _mr("C", "D", 1, 0),
        ]
        standings = compute_group_standings(results, teams)
        assert [r.team for r in standings] == ["A", "B", "C", "D"]

    def test_gd_decides_before_h2h(self):
        # X wins the head-to-head, but Y has far better overall GD on equal
        # points. FIFA applies overall GD before head-to-head: Y must rank
        # above X.
        teams = ["X", "Y", "Z", "W"]
        results = [
            _mr("X", "Y", 1, 0),
            _mr("Y", "Z", 5, 0), _mr("Y", "W", 5, 0),
            _mr("X", "Z", 1, 0), _mr("X", "W", 0, 1),
            _mr("Z", "W", 1, 1),
        ]
        standings = compute_group_standings(results, teams)
        names = [r.team for r in standings]
        assert names.index("Y") < names.index("X")

    def test_h2h_when_points_gd_gf_equal(self):
        # A and B identical on points/GD/GF; A won the head-to-head.
        teams = ["A", "B", "C", "D"]
        results = [
            _mr("A", "B", 2, 1),
            _mr("A", "D", 1, 0), _mr("A", "C", 0, 1),
            _mr("B", "C", 1, 0), _mr("B", "D", 1, 0),
            _mr("C", "D", 0, 0),
        ]
        # A: 6 pts, gf 3, ga 2 | B: 6 pts, gf 3, ga 2 -> h2h: A above B
        standings = compute_group_standings(results, teams)
        assert [r.team for r in standings][:2] == ["A", "B"]

    def test_rank_fallback_when_fully_tied(self):
        # A and B fully tied including a drawn head-to-head; better FIFA rank
        # (B) goes through first.
        teams = ["A", "B", "C", "D"]
        results = [
            _mr("A", "B", 1, 1),
            _mr("A", "C", 1, 0), _mr("A", "D", 0, 1),
            _mr("B", "C", 1, 0), _mr("B", "D", 0, 1),
            _mr("C", "D", 0, 0),
        ]
        standings = compute_group_standings(results, teams, rankings={"B": 1, "A": 20})
        names = [r.team for r in standings]
        assert names.index("B") < names.index("A")


class TestThirdPlaceQualifiers:
    def test_best_eight_by_points(self):
        all_standings = {}
        for i, g in enumerate("ABCDEFGHIJKL"):
            third = TeamRecord(team=f"T{g}", played=3, won=i % 4, drawn=0,
                               lost=3 - (i % 4), gf=i, ga=2)
            all_standings[g] = [
                TeamRecord(team=f"W{g}", played=3, won=3, gf=9, ga=0),
                TeamRecord(team=f"R{g}", played=3, won=2, lost=1, gf=6, ga=3),
                third,
                TeamRecord(team=f"L{g}", played=3, lost=3, gf=0, ga=9),
            ]
        qualifiers = get_third_place_qualifiers(all_standings, n=8)
        assert len(qualifiers) == 8
        # all are (group, team) tuples for the third-placed sides
        assert all(team == f"T{group}" for group, team in qualifiers)
        # sorted best-first by points
        points = [next(r for r in all_standings[g] if r.team == t).points
                  for g, t in qualifiers]
        assert points == sorted(points, reverse=True)


class TestBracket:
    winners = {g: f"W{g}" for g in "ABCDEFGHIJKL"}
    runners = {g: f"R{g}" for g in "ABCDEFGHIJKL"}

    def _check(self, thirds):
        matchups = build_r32_matchups(self.winners, self.runners, thirds)
        assert len(matchups) == 16
        flat = [t for pair in matchups for t in pair]
        assert len(set(flat)) == 32
        # every winner and runner-up plays
        for g in "ABCDEFGHIJKL":
            assert f"W{g}" in flat and f"R{g}" in flat
        # thirds land only in pool-compatible slots, never vs same group
        for i, (slot_a, team_b_pair) in enumerate(zip(R32_TEMPLATE, matchups)):
            _, sa, sb = R32_TEMPLATE[i]
            a, b = matchups[i]
            if sb.startswith("3"):
                third_group = next(g for g, t in thirds if t == b)
                assert third_group in sb[1:], (
                    f"slot {sb} got third from group {third_group}"
                )
            # no same-group rematch in the R32
            ga = sa[1] if not sa.startswith("3") else None
            if ga and not sb.startswith("3"):
                assert sa[1] != sb[1]
        return matchups

    def test_simple_thirds_combo(self):
        thirds = [(g, f"T{g}") for g in "ABCDEFGH"]
        self._check(thirds)

    def test_constrained_thirds_combo(self):
        # E/F/G/H/I/J/K/L forces slot 74 to take F, slot 80 to take K,
        # slot 87 to take L -- requires real constraint solving.
        thirds = [(g, f"T{g}") for g in "EFGHIJKL"]
        matchups = self._check(thirds)
        flat = [t for pair in matchups for t in pair]
        for g in "EFGHIJKL":
            assert f"T{g}" in flat

    def test_no_thirds_vs_thirds(self):
        thirds = [(g, f"T{g}") for g in "ABCDEFGH"]
        matchups = build_r32_matchups(self.winners, self.runners, thirds)
        third_teams = {t for _, t in thirds}
        for a, b in matchups:
            assert not (a in third_teams and b in third_teams), (
                "thirds must face group winners, not each other"
            )
