"""Load NFL and college games into ONE shared table, so ratings/simulation only get written once.

Each row is a game. Key columns: home, away, neutral, home_points, away_points,
line (points the HOME team is favored by; negative = home underdog), total_line, and each
offense's efficiency in that game: h_epa/a_epa (expected points added per play) and
h_sr/a_sr (share of plays that were "successful").

Unplayed games have blank points. Finished seasons are cached in data/raw/games/; the current
season is always downloaded again.
"""

from pathlib import Path

import nflreadpy as nfl
import numpy as np
import pandas as pd
import requests

CACHE_DIR = Path("data/raw/games")
CFB_SCHEDULE_URL = (
    "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main/"
    "schedules/parquet/cfb_schedules_{season}.parquet"
)
CFB_PBP_URL = (
    "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
    "cfbfastR_cfb_pbp/play_by_play_{season}.parquet"
)


def _offense_efficiency(plays: pd.DataFrame) -> pd.DataFrame:
    """Average EPA and success per offense per game, skipping 4th-quarter blowout time."""
    garbage_time = (plays["period"] == 4) & (plays["score_diff"].abs() > 24)
    return (
        plays[~garbage_time & plays["epa"].notna()]
        .groupby(["game_id", "team"])
        .agg(epa=("epa", "mean"), sr=("success", "mean"))
        .reset_index()
    )


def _attach_efficiency(games: pd.DataFrame, efficiency: pd.DataFrame) -> pd.DataFrame:
    for side, prefix in (("home", "h"), ("away", "a")):
        renamed = efficiency.rename(columns={"team": side, "epa": f"{prefix}_epa", "sr": f"{prefix}_sr"})
        games = games.merge(renamed, on=["game_id", side], how="left")
    return games


def _load_nfl_season(season: int) -> pd.DataFrame:
    schedule = nfl.load_schedules([season]).to_pandas()
    pbp = nfl.load_pbp([season]).select(
        ["game_id", "posteam", "qtr", "score_differential", "epa", "success", "rush", "pass"]
    ).to_pandas()
    pbp = pbp[(pbp["rush"] == 1) | (pbp["pass"] == 1)]
    plays = pbp.rename(columns={"posteam": "team", "qtr": "period", "score_differential": "score_diff"})
    eastern = pd.to_datetime(schedule["gameday"] + " " + schedule["gametime"].fillna("13:00"))
    games = pd.DataFrame({
        "game_id": schedule["game_id"],
        "season": season,
        "kickoff": eastern.dt.tz_localize("America/New_York").dt.tz_convert("UTC"),
        "neutral": schedule["location"].eq("Neutral"),
        "home": schedule["home_team"],
        "away": schedule["away_team"],
        "home_points": schedule["home_score"],
        "away_points": schedule["away_score"],
        "line": schedule["spread_line"],  # nflverse already uses positive = home favored
        "total_line": schedule["total_line"],
    })
    return _attach_efficiency(games, _offense_efficiency(plays))


def _load_cfb_season(season: int) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    frames = {}
    for name, url in (("schedule", CFB_SCHEDULE_URL), ("pbp", CFB_PBP_URL)):
        path = CACHE_DIR / f"tmp_{name}_{season}.parquet"
        response = requests.get(url.format(season=season), timeout=300)
        response.raise_for_status()
        path.write_bytes(response.content)
        columns = None
        if name == "pbp":
            columns = ["game_id", "pos_team", "period", "pos_score_diff_start", "EPA", "success",
                       "rush", "pass", "spread", "over_under"]
        frames[name] = pd.read_parquet(path, columns=columns)
        path.unlink()

    schedule, pbp = frames["schedule"], frames["pbp"]
    for column in pbp.columns.drop("pos_team"):
        pbp[column] = pd.to_numeric(pbp[column], errors="coerce")
    lines = pbp.groupby("game_id")[["spread", "over_under"]].first().reset_index()
    lines["game_id"] = lines["game_id"].astype("int64")
    pbp = pbp[(pbp["rush"] == 1) | (pbp["pass"] == 1)]
    plays = pbp.rename(columns={"pos_team": "team", "pos_score_diff_start": "score_diff", "EPA": "epa"})
    plays["game_id"] = plays["game_id"].astype("int64")

    games = pd.DataFrame({
        "game_id": schedule["game_id"].astype("int64"),
        "season": season,
        "kickoff": pd.to_datetime(schedule["start_date"], utc=True),
        "neutral": schedule["neutral_site"].astype(bool),
        "home": schedule["home_team"],
        "away": schedule["away_team"],
        "home_points": schedule["home_points"],
        "away_points": schedule["away_points"],
    }).merge(lines, on="game_id", how="left")
    # The source writes a home favorite as a NEGATIVE spread; flip it to match the NFL table.
    games["line"] = -games["spread"]
    games["total_line"] = games["over_under"].where(games["over_under"] > 20)
    games = _attach_efficiency(games.drop(columns=["spread", "over_under"]), _offense_efficiency(plays))
    # Lower-division teams play too few tracked games to rate one by one, so pool them.
    for side in ("home", "away"):
        games.loc[schedule[f"{side}_division"].ne("fbs").to_numpy(), side] = "FCS"
    return games


def load_games(league: str, seasons: list[int]) -> pd.DataFrame:
    """Shared game table for league 'nfl' or 'cfb'. The LAST season given is always re-downloaded."""
    loader = {"nfl": _load_nfl_season, "cfb": _load_cfb_season}[league]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tables = []
    for season in seasons:
        path = CACHE_DIR / f"{league}_{season}.parquet"
        if season == max(seasons) or not path.exists():
            loader(season).to_parquet(path)
        tables.append(pd.read_parquet(path))
    games = pd.concat(tables, ignore_index=True)
    return games.replace([np.inf, -np.inf], np.nan)
