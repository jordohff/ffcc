"""Opponent-adjusted team ratings, tested on games the model had not seen yet.

Every team gets an offense and a defense rating, solved for all teams at once, so 30 points
against a great defense counts for more than 30 against a poor one. We rate three things
(points, EPA per play, success rate), then learn from past seasons how to turn them into a
projected margin and total.
"""

import numpy as np
import pandas as pd

METRICS = ["points", "epa", "sr"]
RIDGE = 3.0  # pulls ratings toward average; matters most when a team has played few games
MIN_TEAM_GAMES = {"nfl": 170, "cfb": 1000}  # about 5-6 weeks of results before we trust ratings


def _one_row_per_offense(games: pd.DataFrame) -> pd.DataFrame:
    sides = []
    for off, dfn, prefix, sign in (("home", "away", "h", 1), ("away", "home", "a", -1)):
        sides.append(pd.DataFrame({
            "off": games[off], "def": games[dfn],
            "field": np.where(games["neutral"], 0, sign),
            "points": games[f"{off}_points"],
            "epa": games[f"{prefix}_epa"], "sr": games[f"{prefix}_sr"],
        }))
    return pd.concat(sides, ignore_index=True)


def _fit_ratings(rows: pd.DataFrame, metric: str):
    """Ridge regression: metric = average + offense + defense + home field. Returns a predictor."""
    rows = rows[rows[metric].notna()]
    teams = sorted(set(rows["off"]) | set(rows["def"]))
    index = {team: i for i, team in enumerate(teams)}
    n = len(teams)
    X = np.zeros((len(rows), 2 * n + 2))
    r = np.arange(len(rows))
    X[r, rows["off"].map(index)] = 1
    X[r, n + rows["def"].map(index)] = 1
    X[:, 2 * n] = rows["field"]
    X[:, 2 * n + 1] = 1
    penalty = np.eye(2 * n + 2) * RIDGE
    penalty[2 * n, 2 * n] = penalty[2 * n + 1, 2 * n + 1] = 1e-6
    coef = np.linalg.solve(X.T @ X + penalty, X.T @ rows[metric].to_numpy(float))

    def predict(off, dfn, field):
        offense = coef[index[off]] if off in index else 0.0
        defense = coef[n + index[dfn]] if dfn in index else 0.0
        return offense + defense + field * coef[2 * n] + coef[2 * n + 1]

    return predict


def rate_matchups(past: pd.DataFrame, upcoming: pd.DataFrame) -> pd.DataFrame:
    """Rate teams using `past` games only, then compare the two teams in each upcoming game."""
    rows = _one_row_per_offense(past)
    out = upcoming.copy()
    for metric in METRICS:
        predict = _fit_ratings(rows, metric)
        home = np.array([predict(g.home, g.away, 0 if g.neutral else 1) for g in upcoming.itertuples()])
        away = np.array([predict(g.away, g.home, 0 if g.neutral else -1) for g in upcoming.itertuples()])
        out[f"diff_{metric}"] = home - away
        out[f"sum_{metric}"] = home + away
    return out


def walk_forward(games: pd.DataFrame, league: str) -> pd.DataFrame:
    """For every past week, rate teams from EARLIER games that season and predict that week."""
    played = games[games["home_points"].notna() & games["away_points"].notna()]
    target = played[(played["home"] != "FCS") & (played["away"] != "FCS")]
    week = target["kickoff"].dt.strftime("%G-%V")
    results = []
    for (season, _), block in target.groupby([target["season"], week]):
        past = played[(played["season"] == season) & (played["kickoff"] < block["kickoff"].min())]
        if 2 * len(past) >= MIN_TEAM_GAMES[league]:
            results.append(rate_matchups(past, block))
    table = pd.concat(results, ignore_index=True)
    table["margin"] = table["home_points"] - table["away_points"]
    table["total"] = table["home_points"] + table["away_points"]
    return table


def _design(table: pd.DataFrame, kind: str) -> np.ndarray:
    columns = [f"{kind}_{m}" for m in METRICS]
    return np.column_stack([table[columns].to_numpy(float), np.ones(len(table))])


def add_projections(train: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Learn margin and total from `train`, then project them for `rows`."""
    rows = rows.copy()
    for kind, target, name in (("diff", "margin", "model_margin"), ("sum", "total", "model_total")):
        coef = np.linalg.lstsq(_design(train, kind), train[target].to_numpy(float), rcond=None)[0]
        rows[name] = _design(rows, kind) @ coef
    return rows


def backtest(history: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Project each season using the OTHER seasons, and compare with the betting line.

    The `weight` values say how far to move from the line toward our number (0 = ignore our model).
    """
    parts = [add_projections(history[history["season"] != s], history[history["season"] == s])
             for s in history["season"].unique()]
    tested = pd.concat(parts, ignore_index=True).dropna(subset=["line", "total_line"])
    summary = {"games": len(tested)}
    for name, actual, model, market in (
        ("margin", "margin", "model_margin", "line"), ("total", "total", "model_total", "total_line")
    ):
        gap = tested[model] - tested[market]
        miss = tested[actual] - tested[market]
        weight = float((gap * miss).sum() / (gap ** 2).sum())
        decided = miss != 0
        summary[name] = {
            "model_miss": (tested[actual] - tested[model]).abs().mean(),
            "line_miss": miss.abs().mean(),
            "weight": float(np.clip(weight, 0, 1)),
            "weight_se": float(np.sqrt(((miss - weight * gap) ** 2).mean() / (gap ** 2).sum())),
            "win_rate": float((np.sign(gap) == np.sign(miss))[decided].mean()),
        }
    return tested, summary
