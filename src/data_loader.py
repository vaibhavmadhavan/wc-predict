"""Load and normalize raw data from Kaggle datasets."""

import pandas as pd
from pathlib import Path

DATA_RAW = Path(__file__).parent.parent / "data" / "raw"

# Canonical name → various aliases found across datasets
TEAM_NAME_MAP = {
    # Africa
    "Algeria": ["Algeria"],
    "Angola": ["Angola"],
    "Benin": ["Benin"],
    "Burkina Faso": ["Burkina Faso"],
    "Cameroon": ["Cameroon"],
    "Cape Verde": ["Cape Verde", "Cabo Verde"],
    "Central African Republic": ["Central African Republic", "Central Africa"],
    "Comoros": ["Comoros"],
    "Congo": ["Congo"],
    "DR Congo": ["DR Congo", "Democratic Republic of the Congo", "Zaire"],
    "Egypt": ["Egypt"],
    "Equatorial Guinea": ["Equatorial Guinea"],
    "Ethiopia": ["Ethiopia"],
    "Gabon": ["Gabon"],
    "Gambia": ["Gambia", "The Gambia"],
    "Ghana": ["Ghana"],
    "Guinea": ["Guinea"],
    "Guinea-Bissau": ["Guinea-Bissau"],
    "Ivory Coast": ["Ivory Coast", "Cote d'Ivoire", "Côte d'Ivoire"],
    "Kenya": ["Kenya"],
    "Lesotho": ["Lesotho"],
    "Libya": ["Libya"],
    "Madagascar": ["Madagascar"],
    "Malawi": ["Malawi"],
    "Mali": ["Mali"],
    "Mauritania": ["Mauritania"],
    "Mauritius": ["Mauritius"],
    "Morocco": ["Morocco"],
    "Mozambique": ["Mozambique"],
    "Namibia": ["Namibia"],
    "Niger": ["Niger"],
    "Nigeria": ["Nigeria"],
    "Rwanda": ["Rwanda"],
    "Senegal": ["Senegal"],
    "Sierra Leone": ["Sierra Leone"],
    "Somalia": ["Somalia"],
    "South Africa": ["South Africa"],
    "South Sudan": ["South Sudan"],
    "Sudan": ["Sudan"],
    "Tanzania": ["Tanzania", "Tanganyika"],
    "Togo": ["Togo"],
    "Tunisia": ["Tunisia"],
    "Uganda": ["Uganda"],
    "Zambia": ["Zambia"],
    "Zimbabwe": ["Zimbabwe"],
    # Asia
    "Afghanistan": ["Afghanistan"],
    "Australia": ["Australia"],
    "Bahrain": ["Bahrain"],
    "Bangladesh": ["Bangladesh"],
    "Cambodia": ["Cambodia"],
    "China": ["China", "China PR"],
    "Chinese Taipei": ["Chinese Taipei", "Taiwan"],
    "Guam": ["Guam"],
    "Hong Kong": ["Hong Kong"],
    "India": ["India"],
    "Indonesia": ["Indonesia"],
    "Iran": ["Iran", "IR Iran"],
    "Iraq": ["Iraq"],
    "Japan": ["Japan"],
    "Jordan": ["Jordan"],
    "Kazakhstan": ["Kazakhstan"],
    "Kuwait": ["Kuwait"],
    "Kyrgyzstan": ["Kyrgyzstan"],
    "Laos": ["Laos"],
    "Lebanon": ["Lebanon"],
    "Macau": ["Macau"],
    "Malaysia": ["Malaysia"],
    "Maldives": ["Maldives"],
    "Mongolia": ["Mongolia"],
    "Myanmar": ["Myanmar", "Burma"],
    "Nepal": ["Nepal"],
    "North Korea": ["North Korea", "Korea DPR"],
    "Oman": ["Oman"],
    "Pakistan": ["Pakistan"],
    "Palestine": ["Palestine", "Palestinian Territory"],
    "Philippines": ["Philippines"],
    "Qatar": ["Qatar"],
    "Saudi Arabia": ["Saudi Arabia"],
    "Singapore": ["Singapore"],
    "South Korea": ["South Korea", "Korea Republic", "Korea"],
    "Sri Lanka": ["Sri Lanka"],
    "Syria": ["Syria"],
    "Tajikistan": ["Tajikistan"],
    "Thailand": ["Thailand"],
    "Timor-Leste": ["Timor-Leste", "East Timor"],
    "Turkmenistan": ["Turkmenistan"],
    "United Arab Emirates": ["United Arab Emirates", "UAE"],
    "Uzbekistan": ["Uzbekistan"],
    "Vietnam": ["Vietnam"],
    "Yemen": ["Yemen"],
    # Europe
    "Albania": ["Albania"],
    "Andorra": ["Andorra"],
    "Armenia": ["Armenia"],
    "Austria": ["Austria"],
    "Azerbaijan": ["Azerbaijan"],
    "Belarus": ["Belarus"],
    "Belgium": ["Belgium"],
    "Bosnia and Herzegovina": ["Bosnia and Herzegovina", "Bosnia-Herzegovina"],
    "Bulgaria": ["Bulgaria"],
    "Croatia": ["Croatia"],
    "Cyprus": ["Cyprus"],
    "Czech Republic": ["Czech Republic", "Czechoslovakia"],
    "Denmark": ["Denmark"],
    "England": ["England"],
    "Estonia": ["Estonia"],
    "Faroe Islands": ["Faroe Islands"],
    "Finland": ["Finland"],
    "France": ["France"],
    "Georgia": ["Georgia"],
    "Germany": ["Germany", "West Germany"],
    "Gibraltar": ["Gibraltar"],
    "Greece": ["Greece"],
    "Hungary": ["Hungary"],
    "Iceland": ["Iceland"],
    "Republic of Ireland": ["Republic of Ireland", "Ireland"],
    "Israel": ["Israel"],
    "Italy": ["Italy"],
    "Kosovo": ["Kosovo"],
    "Latvia": ["Latvia"],
    "Liechtenstein": ["Liechtenstein"],
    "Lithuania": ["Lithuania"],
    "Luxembourg": ["Luxembourg"],
    "Malta": ["Malta"],
    "Moldova": ["Moldova"],
    "Montenegro": ["Montenegro"],
    "Netherlands": ["Netherlands", "Holland"],
    "North Macedonia": ["North Macedonia", "Macedonia", "Republic of Macedonia"],
    "Northern Ireland": ["Northern Ireland"],
    "Norway": ["Norway"],
    "Poland": ["Poland"],
    "Portugal": ["Portugal"],
    "Romania": ["Romania"],
    "Russia": ["Russia", "Soviet Union"],
    "San Marino": ["San Marino"],
    "Scotland": ["Scotland"],
    "Serbia": ["Serbia", "Yugoslavia", "Serbia and Montenegro", "FR Yugoslavia"],
    "Slovakia": ["Slovakia"],
    "Slovenia": ["Slovenia"],
    "Spain": ["Spain"],
    "Sweden": ["Sweden"],
    "Switzerland": ["Switzerland"],
    "Turkey": ["Turkey", "Türkiye"],
    "Ukraine": ["Ukraine"],
    "Wales": ["Wales"],
    # North & Central America / Caribbean
    "Antigua and Barbuda": ["Antigua and Barbuda"],
    "Aruba": ["Aruba"],
    "Bahamas": ["Bahamas"],
    "Barbados": ["Barbados"],
    "Belize": ["Belize"],
    "Bermuda": ["Bermuda"],
    "Canada": ["Canada"],
    "Cayman Islands": ["Cayman Islands"],
    "Costa Rica": ["Costa Rica"],
    "Cuba": ["Cuba"],
    "Curacao": ["Curacao", "Curaçao"],
    "Dominican Republic": ["Dominican Republic"],
    "El Salvador": ["El Salvador"],
    "Grenada": ["Grenada"],
    "Guatemala": ["Guatemala"],
    "Haiti": ["Haiti"],
    "Honduras": ["Honduras"],
    "Jamaica": ["Jamaica"],
    "Mexico": ["Mexico"],
    "Nicaragua": ["Nicaragua"],
    "Panama": ["Panama"],
    "Puerto Rico": ["Puerto Rico"],
    "Saint Kitts and Nevis": ["Saint Kitts and Nevis", "St. Kitts and Nevis"],
    "Saint Lucia": ["Saint Lucia", "St. Lucia"],
    "Saint Vincent and the Grenadines": ["Saint Vincent and the Grenadines", "St. Vincent and the Grenadines"],
    "Trinidad and Tobago": ["Trinidad and Tobago", "Trinidad & Tobago"],
    "United States": ["United States", "USA", "United States of America"],
    # South America
    "Argentina": ["Argentina"],
    "Bolivia": ["Bolivia"],
    "Brazil": ["Brazil"],
    "Chile": ["Chile"],
    "Colombia": ["Colombia"],
    "Ecuador": ["Ecuador"],
    "Paraguay": ["Paraguay"],
    "Peru": ["Peru"],
    "Uruguay": ["Uruguay"],
    "Venezuela": ["Venezuela"],
    # Oceania
    "Fiji": ["Fiji"],
    "New Caledonia": ["New Caledonia"],
    "New Zealand": ["New Zealand"],
    "Papua New Guinea": ["Papua New Guinea"],
    "Solomon Islands": ["Solomon Islands"],
    "Tahiti": ["Tahiti"],
    "Vanuatu": ["Vanuatu"],
}

# Build reverse map: alias → canonical
_ALIAS_TO_CANONICAL: dict[str, str] = {}
for canonical, aliases in TEAM_NAME_MAP.items():
    for alias in aliases:
        _ALIAS_TO_CANONICAL[alias] = canonical
    _ALIAS_TO_CANONICAL[canonical] = canonical


def normalize_team(name: str) -> str:
    """Return canonical team name; fall back to input if unknown."""
    return _ALIAS_TO_CANONICAL.get(name, name)


def _normalize_col(df: pd.DataFrame, col: str) -> pd.DataFrame:
    df[col] = df[col].map(normalize_team)
    return df


def load_results(path: str | Path | None = None) -> pd.DataFrame:
    """Load international match results.

    Expects CSV with columns: date, home_team, away_team, home_score,
    away_score, tournament, city, country, neutral.
    Source: Kaggle martj42/international-football-results-from-1872-to-2017
    """
    path = path or DATA_RAW / "results.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    df = _normalize_col(df, "home_team")
    df = _normalize_col(df, "away_team")
    df["neutral"] = df["neutral"].astype(bool)
    df = df.sort_values("date").reset_index(drop=True)
    return df


def load_rankings(path: str | Path | None = None) -> pd.DataFrame:
    """Load FIFA world rankings history.

    Expects CSV with columns: rank_date, country_full, rank, total_points.
    Source: Kaggle cashncarry/fifaworldranking (files: fifa_ranking-*.csv)
    """
    if path is None:
        # Use the most recent ranking snapshot file
        import glob as _glob
        candidates = sorted(_glob.glob(str(DATA_RAW / "fifa_ranking-*.csv")))
        if not candidates:
            raise FileNotFoundError("No fifa_ranking-*.csv found in data/raw/")
        path = candidates[-1]
    df = pd.read_csv(path, parse_dates=["rank_date"])
    df = df.rename(columns={"country_full": "team", "rank_date": "date"})
    df = _normalize_col(df, "team")
    df = df.sort_values("date").reset_index(drop=True)
    return df


def get_ranking_at_date(
    rankings_df: pd.DataFrame, team: str, date: pd.Timestamp
) -> int | None:
    """Return a team's FIFA rank at the nearest date on or before `date`."""
    team_df = rankings_df[rankings_df["team"] == team]
    past = team_df[team_df["date"] <= date]
    if past.empty:
        return None
    return int(past.iloc[-1]["rank"])


def load_wc_matches(path: str | Path | None = None) -> pd.DataFrame:
    """Load historical World Cup match data.

    Source: Kaggle abecklas/fifa-world-cup (WorldCupMatches.csv)
    """
    path = path or DATA_RAW / "WorldCupMatches.csv"
    df = pd.read_csv(path)
    df = df.rename(columns={
        "Datetime": "date",
        "Home Team Name": "home_team",
        "Away Team Name": "away_team",
        "Home Team Goals": "home_score",
        "Away Team Goals": "away_score",
        "Stage": "stage",
        "Year": "year",
    })
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    df = df.dropna(subset=["date", "home_score", "away_score"])
    df = _normalize_col(df, "home_team")
    df = _normalize_col(df, "away_team")
    df = df.sort_values("date").reset_index(drop=True)
    return df


def load_player_ratings(path: str | Path | None = None) -> pd.DataFrame:
    """Load FIFA player ratings and aggregate to team (nationality) level.

    Returns one row per nationality with columns:
        team, squad_avg_top23, squad_avg_top11, squad_depth
    Source: Kaggle stefanoleone992/fifa-22-complete-player-dataset (players_22.csv)
    """
    path = path or DATA_RAW / "players_22.csv"
    cols = ["short_name", "nationality_name", "overall", "potential"]
    df = pd.read_csv(path, usecols=cols, low_memory=False)
    df = df.rename(columns={"nationality_name": "team"})
    df = _normalize_col(df, "team")
    df = df.sort_values(["team", "overall"], ascending=[True, False])

    def _agg(group: pd.DataFrame) -> pd.Series:
        top23 = group.head(23)["overall"]
        top11 = group.head(11)["overall"]
        depth = group.iloc[11:23]["overall"] if len(group) > 11 else pd.Series(dtype=float)
        return pd.Series({
            "squad_avg_top23": top23.mean(),
            "squad_avg_top11": top11.mean(),
            "squad_depth": depth.mean() if not depth.empty else top23.mean(),
        })

    ratings = df.groupby("team").apply(_agg, include_groups=False).reset_index()
    return ratings


def load_wc2026_groups(path: str | Path | None = None) -> dict[str, list[str]]:
    """Load 2026 World Cup group assignments.

    Expects CSV with columns: group, team
    Returns dict mapping group label (e.g. 'A') to list of team names.
    """
    path = path or DATA_RAW / "wc2026_groups.csv"
    df = pd.read_csv(path)
    df = _normalize_col(df, "team")
    groups: dict[str, list[str]] = {}
    for _, row in df.iterrows():
        groups.setdefault(row["group"], []).append(row["team"])
    return groups
