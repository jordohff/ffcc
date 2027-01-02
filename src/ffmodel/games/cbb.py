"""Men's college basketball: opponent-adjusted offense, defense and pace.

Seasons are named by the year they END (2027 = the 2026-27 season), like ESPN does.

Tested on 2025-26 and 2026-27 (6,835 games, settings chosen on 2019-23): our side won 49.9% against the
spread, and 49.3% on totals (2026-27 only). It does NOT beat the line, so simulations are centered
on the line and our own projection is only shown next to it.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import requests

RELEASES = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
BOX_URL = RELEASES + "/espn_mens_college_basketball_team_boxscores/team_box_{season}.parquet"
SCHEDULE_URL = RELEASES + "/espn_mens_college_basketball_schedules/mbb_schedule_{season}.parquet"
CACHE_DIR = Path("data/raw/games")

LAST_SEASON_WEIGHT = 0.25  # a game from last season counts a quarter as much as one from this season
RIDGE = 1.0
NOT_D1 = -1  # every non-Division I opponent is treated as one team

# Learned on 2019-23 games: how to combine the two ratings (points, and points per possession x pace).
MARGIN_WEIGHTS = {"points": 0.0859, "pace": 0.8872, "constant": -0.0856}
TOTAL_WEIGHTS = {"points": -0.0533, "pace": 0.8900, "constant": 22.9028}
# How far games typically land from the line (one standard deviation), measured on 2025-27.
MARGIN_SPREAD, TOTAL_SPREAD = 11.3, 16.7


def _download(url: str, season: int, current: bool) -> pd.DataFrame:
    path = CACHE_DIR / url.format(season=season).rsplit("/", 1)[1]
    if current or not path.exists():
        response = requests.get(url.format(season=season), timeout=120)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    return pd.read_parquet(path)


def load_season(season: int, current: bool = False) -> pd.DataFrame:
    """One row per finished game. `current=True` downloads the season again for the newest results."""
    box = _download(BOX_URL, season, current)
    schedule = _download(SCHEDULE_URL, season, current).drop_duplicates("game_id")
    stats = ["team_score", "field_goals_attempted", "offensive_rebounds", "free_throws_attempted",
             "total_turnovers", "turnovers"]
    box[stats] = box[stats].apply(pd.to_numeric, errors="coerce")
    turnovers = box["total_turnovers"].where(box["total_turnovers"] > 0, box["turnovers"])
    box["poss"] = (box["field_goals_attempted"] - box["offensive_rebounds"] + turnovers
                   + 0.44 * box["free_throws_attempted"])
    keep = ["game_id", "team_id", "team_score", "poss"]
    home = box.loc[box["team_home_away"] == "home", [*keep, "game_date"]]
    away = box.loc[box["team_home_away"] == "away", keep]
    games = home.merge(away, on="game_id", suffixes=("_home", "_away")).merge(
        schedule[["game_id", "neutral_site", "home_conference_id", "away_conference_id"]], on="game_id")
    games = games.drop_duplicates("game_id")
    games = games[(games["team_score_home"] > 0) & (games["team_score_away"] > 0)].copy()
    poss = (games["poss_home"] + games["poss_away"]) / 2
    for side in ("home", "away"):
        in_d1 = games[f"{side}_conference_id"].notna()
        games[side] = games[f"team_id_{side}"].astype(int).where(in_d1, NOT_D1)
    return pd.DataFrame({
        "game_id": games["game_id"].astype(int), "season": season, "date": pd.to_datetime(games["game_date"]),
        "neutral": games["neutral_site"].fillna(False).astype(bool), "home": games["home"], "away": games["away"],
        "home_points": games["team_score_home"], "away_points": games["team_score_away"],
        "poss": poss.where(poss.between(45, 110)),  # blank out games with broken box scores
    })


def _ridge(X: np.ndarray, y: np.ndarray, weight: np.ndarray, free: int) -> np.ndarray:
    """Weighted ridge regression. The last `free` columns (home court, average) are not shrunk."""
    penalty = np.full(X.shape[1], RIDGE)
    penalty[-free:] = 1e-4
    return np.linalg.solve(X.T @ (X * weight[:, None]) + np.diag(penalty), X.T @ (y * weight[:, None]))


def project(past: pd.DataFrame, upcoming: pd.DataFrame) -> pd.DataFrame:
    """Add model_margin and model_total to `upcoming` (columns home, away, neutral) using `past` games."""
    past = past[past["poss"].notna()]
    weight = np.where(past["season"] == past["season"].max(), 1.0, LAST_SEASON_WEIGHT)
    teams = pd.unique(pd.concat([past["home"], past["away"], upcoming["home"], upcoming["away"]]))
    index, n, m = {team: i for i, team in enumerate(teams)}, len(teams), len(past)
    home, away = past["home"].map(index).to_numpy(), past["away"].map(index).to_numpy()
    court = np.where(past["neutral"], 0.0, 1.0)

    # Offense + defense + home court + average, one row per team per game.
    X, rows = np.zeros((2 * m, 2 * n + 2)), np.arange(2 * m)
    X[rows, np.r_[home, away]] = 1
    X[rows, n + np.r_[away, home]] = 1
    X[:, -2], X[:, -1] = np.r_[court, -court], 1
    points = np.r_[past["home_points"], past["away_points"]].astype(float)
    per_100 = points / np.r_[past["poss"], past["poss"]] * 100
    score = _ridge(X, np.c_[points, per_100], np.r_[weight, weight], free=2)

    # Pace: each team adds or removes possessions.
    X, rows = np.zeros((m, n + 1)), np.arange(m)
    X[rows, home] += 1
    X[rows, away] += 1
    X[:, -1] = 1
    pace = _ridge(X, past["poss"].to_numpy(float)[:, None], weight, free=1)[:, 0]

    h, a = upcoming["home"].map(index).to_numpy(), upcoming["away"].map(index).to_numpy()
    court = np.where(upcoming["neutral"], 0.0, 1.0)[:, None]
    home_side = score[h] + score[n + a] + court * score[-2] + score[-1]
    away_side = score[a] + score[n + h] - court * score[-2] + score[-1]
    poss = (pace[h] + pace[a] + pace[-1]) / 100
    out = upcoming.copy()
    for name, combined, w in (("model_margin", home_side - away_side, MARGIN_WEIGHTS),
                              ("model_total", home_side + away_side, TOTAL_WEIGHTS)):
        out[name] = w["points"] * combined[:, 0] + w["pace"] * combined[:, 1] * poss + w["constant"]
    return out


def simulate(line: float, total_line: float, n_sims: int, seed: int = 2027) -> tuple[np.ndarray, np.ndarray]:
    """Simulated (home, away) points, centered on the betting line."""
    rng = np.random.default_rng(seed)
    margin = np.round(rng.normal(line, MARGIN_SPREAD, n_sims))
    tied = margin == 0  # no ties: overtime decides it
    margin[tied] = rng.choice([-3, 3], tied.sum())
    total = np.round(rng.normal(total_line, TOTAL_SPREAD, n_sims))
    return (total + margin) / 2, (total - margin) / 2
