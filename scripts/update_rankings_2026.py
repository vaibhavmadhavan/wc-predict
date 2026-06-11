"""Write the June 11, 2026 FIFA ranking (final pre-World Cup release) to
data/raw/fifa_ranking-2026-06-11.csv.

Source: FIFA June 2026 release as published by ESPN
(espn.com/soccer/story/_/id/46664763) — top 50. FIFA's own API requires
signed browser sessions, so the list is pinned here verbatim. Teams outside
the top 50 (11 of the 48 WC qualifiers) carry no rank in this snapshot.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.data_loader import normalize_team, load_wc2026_groups

RELEASE_DATE = "2026-06-11"

TOP50 = [
    "Argentina", "Spain", "France", "England", "Portugal", "Brazil",
    "Morocco", "Netherlands", "Belgium", "Germany", "Croatia", "Italy",
    "Colombia", "Mexico", "Senegal", "Uruguay", "USA", "Japan",
    "Switzerland", "Iran", "Denmark", "Türkiye", "Ecuador", "Austria",
    "South Korea", "Nigeria", "Australia", "Algeria", "Egypt", "Canada",
    "Norway", "Ukraine", "Ivory Coast", "Panama", "Russia", "Poland",
    "Wales", "Sweden", "Hungary", "Czechia", "Paraguay", "Scotland",
    "Serbia", "Cameroon", "Tunisia", "Congo DR", "Slovakia", "Greece",
    "Venezuela", "Uzbekistan",
]

# Aliases ESPN uses that the project's normalizer doesn't know
EXTRA_ALIASES = {
    "Czechia": "Czech Republic",
    "Congo DR": "DR Congo",
    "USA": "United States",
}


def main() -> None:
    rows = []
    for i, raw in enumerate(TOP50, 1):
        team = EXTRA_ALIASES.get(raw, raw)
        team = normalize_team(team)
        rows.append({
            "rank": i,
            "country_full": team,
            "country_abrv": "",
            "total_points": "",
            "previous_points": "",
            "rank_change": "",
            "confederation": "",
            "rank_date": RELEASE_DATE,
        })
    df = pd.DataFrame(rows)
    out = ROOT / "data" / "raw" / f"fifa_ranking-{RELEASE_DATE}.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows -> {out}")

    groups = load_wc2026_groups()
    wc_teams = {t for ts in groups.values() for t in ts}
    ranked = set(df["country_full"])
    covered = wc_teams & ranked
    missing = sorted(wc_teams - ranked)
    print(f"WC teams in top 50: {len(covered)}/48")
    print(f"WC teams outside top 50 (auto dark horses): {missing}")

    top15 = df.head(15)["country_full"].tolist()
    print(f"\nFIFA top 15 (NOT dark horses): {top15}")
    wc_top15 = [t for t in top15 if t in wc_teams]
    print(f"of which at the WC: {len(wc_top15)} "
          f"(Italy {'not ' if 'Italy' not in wc_teams else ''}qualified)")


if __name__ == "__main__":
    main()
