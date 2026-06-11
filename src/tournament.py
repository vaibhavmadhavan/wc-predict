"""2026 FIFA World Cup tournament structure and rules.

Format:
- 48 teams, 12 groups of 4 (full round-robin: 6 matches per group)
- Top 2 from each group (24) + best 8 third-place teams = 32 advance
- Knockout: R32 -> R16 -> QF -> SF -> Final

The Round-of-32 template below is FIFA's published bracket (matches 73-88),
ordered so that zipping consecutive winners reproduces the official
R16 -> QF -> SF routing exactly.
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from itertools import combinations


class Stage(Enum):
    GROUP = "Group Stage"
    R32 = "Round of 32"
    R16 = "Round of 16"
    QF = "Quarter-final"
    SF = "Semi-final"
    THIRD_PLACE = "Third Place"
    FINAL = "Final"


@dataclass
class MatchResult:
    home: str
    away: str
    home_goals: int
    away_goals: int

    @property
    def winner(self) -> str | None:
        if self.home_goals > self.away_goals:
            return self.home
        elif self.away_goals > self.home_goals:
            return self.away
        return None


@dataclass
class TeamRecord:
    team: str
    played: int = 0
    won: int = 0
    drawn: int = 0
    lost: int = 0
    gf: int = 0
    ga: int = 0

    @property
    def points(self) -> int:
        return self.won * 3 + self.drawn

    @property
    def gd(self) -> int:
        return self.gf - self.ga

    def update(self, gf: int, ga: int) -> None:
        self.played += 1
        self.gf += gf
        self.ga += ga
        if gf > ga:
            self.won += 1
        elif gf == ga:
            self.drawn += 1
        else:
            self.lost += 1


def _h2h_mini_table(
    tied: list[str], match_index: dict[frozenset, MatchResult]
) -> dict[str, tuple[int, int, int]]:
    """Points/GD/GF restricted to matches among the tied teams."""
    table = {t: [0, 0, 0] for t in tied}  # pts, gd, gf
    for a, b in combinations(tied, 2):
        r = match_index.get(frozenset((a, b)))
        if r is None:
            continue
        ga_ = r.home_goals if r.home == a else r.away_goals
        gb_ = r.away_goals if r.home == a else r.home_goals
        if ga_ > gb_:
            table[a][0] += 3
        elif gb_ > ga_:
            table[b][0] += 3
        else:
            table[a][0] += 1
            table[b][0] += 1
        table[a][1] += ga_ - gb_
        table[b][1] += gb_ - ga_
        table[a][2] += ga_
        table[b][2] += gb_
    return {t: tuple(v) for t, v in table.items()}


def compute_group_standings(
    results: list[MatchResult],
    teams: list[str],
    rankings: dict[str, int] | None = None,
) -> list[TeamRecord]:
    """FIFA group tiebreakers: points -> GD -> GF -> head-to-head points/GD/GF
    among still-tied teams -> FIFA rank (proxy for fair play / lots)."""
    records = {t: TeamRecord(t) for t in teams}
    match_index: dict[frozenset, MatchResult] = {}

    for r in results:
        records[r.home].update(r.home_goals, r.away_goals)
        records[r.away].update(r.away_goals, r.home_goals)
        match_index[frozenset((r.home, r.away))] = r

    def _rank(team: str) -> int:
        return rankings.get(team, 999) if rankings else 999

    primary = sorted(
        records.values(), key=lambda r: (r.points, r.gd, r.gf), reverse=True
    )

    ordered: list[TeamRecord] = []
    i = 0
    while i < len(primary):
        j = i + 1
        while j < len(primary) and (
            primary[j].points, primary[j].gd, primary[j].gf
        ) == (primary[i].points, primary[i].gd, primary[i].gf):
            j += 1
        block = primary[i:j]
        if len(block) > 1:
            h2h = _h2h_mini_table([b.team for b in block], match_index)
            block.sort(
                key=lambda r: (*h2h[r.team], -_rank(r.team), r.team),
                reverse=True,
            )
        ordered.extend(block)
        i = j

    return ordered


def get_third_place_qualifiers(
    all_standings: dict[str, list[TeamRecord]],
    n: int = 8,
    rankings: dict[str, int] | None = None,
) -> list[tuple[str, str]]:
    """Best n third-place teams as (group, team), best first.

    FIFA criteria: points -> GD -> GF -> (fair play unavailable) -> FIFA rank.
    """
    thirds = [
        (group, standings[2])
        for group, standings in all_standings.items()
        if len(standings) >= 3
    ]

    def _key(item: tuple[str, TeamRecord]) -> tuple:
        rec = item[1]
        rank = rankings.get(rec.team, 999) if rankings else 999
        return (rec.points, rec.gd, rec.gf, -rank)

    thirds.sort(key=_key, reverse=True)
    return [(g, rec.team) for g, rec in thirds[:n]]


# Official R32 bracket (FIFA matches 73-88), in bracket order: zipping
# consecutive winners gives R16 matches 89-96 in the order
# [89, 90, 93, 94, 91, 92, 95, 96], whose consecutive winners give
# QF [97, 98, 99, 100], then SF [101, 102], then the final.
# Slot syntax: '1X' group X winner, '2X' runner-up, '3ABCDF' = third-place
# team from one of those groups.
R32_TEMPLATE: list[tuple[int, str, str]] = [
    (74, "1E", "3ABCDF"),
    (77, "1I", "3CDFGH"),
    (73, "2A", "2B"),
    (75, "1F", "2C"),
    (83, "2K", "2L"),
    (84, "1H", "2J"),
    (81, "1D", "3BEFIJ"),
    (82, "1G", "3AEHIJ"),
    (76, "1C", "2F"),
    (78, "2E", "2I"),
    (79, "1A", "3CEFHI"),
    (80, "1L", "3EHIJK"),
    (86, "1J", "2H"),
    (88, "2D", "2G"),
    (85, "1B", "3EFGIJ"),
    (87, "1K", "3DEIJL"),
]


def _assign_thirds(
    qualified: list[tuple[str, str]],
    slots: list[tuple[int, set[str]]],
) -> dict[int, str] | None:
    """Assign qualified third-place teams (group, team) to bracket slots.

    Each slot accepts thirds only from its allowed group pool. FIFA resolves
    the exact assignment via Annex C; any pool-respecting perfect matching is
    equivalent in structure. Deterministic backtracking, best thirds placed
    first.
    """
    group_to_team = dict(qualified)
    order = [g for g, _ in qualified]

    def backtrack(slot_idx: int, used: set[str], acc: dict[int, str]):
        if slot_idx == len(slots):
            return acc
        slot_id, pool = slots[slot_idx]
        for g in order:
            if g in used or g not in pool:
                continue
            acc[slot_id] = group_to_team[g]
            result = backtrack(slot_idx + 1, used | {g}, acc)
            if result is not None:
                return result
            del acc[slot_id]
        return None

    return backtrack(0, set(), {})


def build_r32_matchups(
    group_winners: dict[str, str],
    group_runners_up: dict[str, str],
    third_qualifiers: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Resolve the official R32 template into 16 (team_a, team_b) pairings,
    in bracket order (consecutive winners meet in the R16, and so on)."""
    assert len(third_qualifiers) == 8, (
        f"Expected 8 third-place qualifiers, got {len(third_qualifiers)}"
    )

    third_slots = [
        (i, set(slot_b[1:]))
        for i, (_, _, slot_b) in enumerate(R32_TEMPLATE)
        if slot_b.startswith("3")
    ]
    assignment = _assign_thirds(third_qualifiers, third_slots)
    if assignment is None:
        # FIFA designed the pools so a perfect matching always exists; if the
        # solver ever fails, fall back to pool-agnostic order so the
        # simulation can continue.
        assignment = {
            slot_id: team
            for (slot_id, _), (_, team) in zip(third_slots, third_qualifiers)
        }

    def resolve(slot: str, idx: int) -> str:
        if slot.startswith("1"):
            return group_winners[slot[1]]
        if slot.startswith("2"):
            return group_runners_up[slot[1]]
        return assignment[idx]

    matchups = [
        (resolve(slot_a, i), resolve(slot_b, i))
        for i, (_, slot_a, slot_b) in enumerate(R32_TEMPLATE)
    ]

    flat = [t for pair in matchups for t in pair]
    assert len(set(flat)) == 32, "R32 bracket must contain 32 distinct teams"
    return matchups
