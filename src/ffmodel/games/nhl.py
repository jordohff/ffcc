"""NHL: opponent-adjusted expected goals, starting goalies, rest and home ice.

Tested on 2025-26 and 2026-27 (1,585 games, learned on 2021-24): moneylines our model liked lost
0.7% per $1 and a slightly different version lost 7.7%; total picks lost 4.6%. It does NOT beat the
line, so win chances lean mostly on the market and totals never get a pick. That test rated goalies
from game logs; this version uses season totals, which is close but has not been tested itself.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import poisson

# MoneyPuck asks automated tools not to download its data without a license, so a person saves these
# files from moneypuck.com/data.htm in a browser. They are gitignored: don't commit or automate them.
#   all_teams.csv  (game-by-game team data, all seasons)
#   goalies*.csv   (season goalie totals; any number of seasons, the file name doesn't matter)
DATA_DIR = Path("data/raw/moneypuck")
# Every source spells a few teams differently. Arizona became Utah, so they share ratings.
TEAM_FIXES = {"L.A": "LAK", "N.J": "NJD", "S.J": "SJS", "T.B": "TBL", "LA": "LAK", "NJ": "NJD", "SJ": "SJS",
              "TB": "TBL", "ARI": "UTA", "UTAH": "UTA"}

RATING_HALF_LIFE = 60  # days until a game counts half as much
RATING_WINDOW = 480  # ignore games older than this many days
RIDGE = 4.0
GOALIE_SEASON_WEIGHTS = [0.9, 0.5, 0.25]  # this season, last season, the one before
GOALIE_SHRINK = 25  # a goalie needs about this many games before we believe half his record

# Learned on past seasons. Win chance uses home minus away; the total uses home plus away.
WIN_WEIGHTS = {"xg": 0.8148, "goals": 0.0324, "goalie": 0.3584, "tired": -0.3294, "constant": 0.0421}
TOTAL_WEIGHTS = {"xg": 0.8754, "goals": -0.0791, "goalie": -1.1274, "tired": -0.1662, "constant": 1.6910}
MARKET_WEIGHT = 0.87  # the rest goes to our own win chance


def load_team_games() -> pd.DataFrame:
    """One row per team per regular-season game since 2020."""
    path = DATA_DIR / "all_teams.csv"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Download it from moneypuck.com/data.htm in your browser first.")
    columns = ["season", "gameId", "playerTeam", "opposingTeam", "home_or_away", "gameDate", "situation",
               "flurryScoreVenueAdjustedxGoalsFor", "goalsFor", "playoffGame"]
    games = pd.read_csv(path, usecols=columns)
    games = games[(games["situation"] == "all") & (games["playoffGame"] == 0) & (games["season"] >= 2020)]
    return pd.DataFrame({
        "game_id": games["gameId"], "date": pd.to_datetime(games["gameDate"].astype(str)),
        "team": games["playerTeam"].replace(TEAM_FIXES), "opponent": games["opposingTeam"].replace(TEAM_FIXES),
        "ice": np.where(games["home_or_away"] == "HOME", 1.0, -1.0),
        "xg": games["flurryScoreVenueAdjustedxGoalsFor"], "goals": games["goalsFor"],
    }).drop_duplicates(["game_id", "team"])


def load_goalies(season: int) -> pd.Series:
    """Goals saved per game compared with the average goalie, pulled toward zero for small samples.

    `season` is the start year, like MoneyPuck's. Older seasons count less.
    """
    paths = sorted(DATA_DIR.glob("goalies*.csv"))
    goalies = pd.concat([pd.read_csv(path) for path in paths]) if paths else pd.DataFrame({"season": []})
    if not (goalies["season"] == season).any():
        raise SystemExit(f"No {season} goalies file in {DATA_DIR}. Download it from moneypuck.com/data.htm first.")
    goalies = goalies[goalies["situation"] == "all"].sort_values("icetime")
    goalies = goalies.drop_duplicates(["playerId", "season"], keep="last")  # keep the newest download
    weight = (season - goalies["season"]).map(dict(enumerate(GOALIE_SEASON_WEIGHTS))).fillna(0.0)
    totals = pd.DataFrame({"games": goalies["icetime"] / 3600 * weight,
                           "saved": (goalies["xGoals"] - goalies["goals"]) * weight}).groupby(goalies["name"]).sum()
    average = totals["saved"].sum() / totals["games"].sum()
    return (totals["saved"] - average * totals["games"]) / (totals["games"] + GOALIE_SHRINK)


def _team_ratings(games: pd.DataFrame, day: pd.Timestamp):
    """Ridge regression for expected goals and goals: offense + defense + home ice + average."""
    past = games[(games["date"] < day) & (games["date"] > day - pd.Timedelta(days=RATING_WINDOW))]
    weight = 0.5 ** ((day - past["date"]).dt.days.to_numpy() / RATING_HALF_LIFE)
    teams = sorted(set(games["team"]))
    index, n, rows = {team: i for i, team in enumerate(teams)}, len(teams), np.arange(len(past))
    X = np.zeros((len(past), 2 * n + 2))
    X[rows, past["team"].map(index)] = 1
    X[rows, n + past["opponent"].map(index)] = 1
    X[:, -2], X[:, -1] = past["ice"], 1
    penalty = np.full(2 * n + 2, RIDGE)
    penalty[-2:] = 1e-4
    y = past[["xg", "goals"]].to_numpy(float)
    coef = np.linalg.solve(X.T @ (X * weight[:, None]) + np.diag(penalty), X.T @ (y * weight[:, None]))
    return lambda team, opponent, ice: coef[index[team]] + coef[n + index[opponent]] + ice * coef[-2] + coef[-1]


def project(games: pd.DataFrame, goalie: pd.Series, upcoming: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Add model_home_win and model_total. `upcoming` needs home, away, home_goalie, away_goalie."""
    rate = _team_ratings(games, day)
    played_yesterday = set(games.loc[games["date"] == day - pd.Timedelta(days=1), "team"])
    rows = []
    for game in upcoming.itertuples():
        (h_xg, h_goals), (a_xg, a_goals) = rate(game.home, game.away, 1), rate(game.away, game.home, -1)
        h_goalie, a_goalie = goalie.get(game.home_goalie, 0.0), goalie.get(game.away_goalie, 0.0)
        h_tired, a_tired = game.home in played_yesterday, game.away in played_yesterday
        w, t = WIN_WEIGHTS, TOTAL_WEIGHTS
        logit = (w["xg"] * (h_xg - a_xg) + w["goals"] * (h_goals - a_goals) + w["goalie"] * (h_goalie - a_goalie)
                 + w["tired"] * (int(h_tired) - int(a_tired)) + w["constant"])
        rows.append({"model_home_win": 1 / (1 + np.exp(-logit)),
                     "model_total": t["xg"] * (h_xg + a_xg) + t["goals"] * (h_goals + a_goals)
                     + t["goalie"] * (h_goalie + a_goalie) + t["tired"] * (h_tired + a_tired) + t["constant"]})
    return pd.concat([upcoming.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def _implied(odds: float) -> float:
    return 100 / (odds + 100) if odds > 0 else -odds / (-odds + 100)


def market_home_win(home_ml: float, away_ml: float) -> float:
    """The book's home win chance with its cut removed."""
    return _implied(home_ml) / (_implied(home_ml) + _implied(away_ml))


def blended_home_win(model: float, market: float) -> float:
    logit = lambda p: np.log(p / (1 - p))
    return 1 / (1 + np.exp(-(MARKET_WEIGHT * logit(market) + (1 - MARKET_WEIGHT) * logit(model))))


def market_total(total_line: float, over_odds: float, under_odds: float) -> float:
    """The average goals the book expects, given its total and the price on each side."""
    over = _implied(over_odds) / (_implied(over_odds) + _implied(under_odds))
    return brentq(lambda mean: poisson.sf(int(total_line), mean) - over, 2, 12)


def simulate(home_win: float, total: float, n_sims: int, seed: int = 2027) -> tuple[np.ndarray, np.ndarray]:
    """Simulated (home, away) goals that match the given win chance and total. Ties go to overtime."""
    regulation = total - 0.22  # about 22% of games add an overtime or shootout goal
    overtime = 0.5 + (home_win - 0.5) * 0.4  # overtime is closer to a coin flip
    goals = np.arange(20)

    def win_chance(lead: float) -> float:
        grid = np.outer(poisson.pmf(goals, (regulation + lead) / 2), poisson.pmf(goals, (regulation - lead) / 2))
        return np.tril(grid, -1).sum() + np.trace(grid) * overtime

    lead = brentq(lambda x: win_chance(x) - home_win, -4, 4)
    rng = np.random.default_rng(seed)
    home = rng.poisson((regulation + lead) / 2, n_sims)
    away = rng.poisson((regulation - lead) / 2, n_sims)
    tied, home_scores = home == away, rng.random(n_sims) < overtime
    return home + (tied & home_scores), away + (tied & ~home_scores)
