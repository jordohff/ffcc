"""Turn simulated scores into a table of bets, and save them for grading later."""

from pathlib import Path

import numpy as np
import pandas as pd

from ffmodel.games.simulate import payout


def bet_table(game, home_pts: np.ndarray, away_pts: np.ndarray, picks: set[str]) -> pd.DataFrame:
    """Win chance and expected profit per $1 for each bet. `picks` holds the sides our model prefers
    ("home spread", "under", "away moneyline"...). A pick is a preference, NOT a claim of value."""
    diff, total = home_pts - away_pts, home_pts + away_pts
    bets = [
        ("spread", "home spread", f"{game.home} {-game.line:+g}", diff - game.line, game.home_spread_odds),
        ("spread", "away spread", f"{game.away} {game.line:+g}", game.line - diff, game.away_spread_odds),
        ("total", "over", f"Over {game.total_line:g}", total - game.total_line, game.over_odds),
        ("total", "under", f"Under {game.total_line:g}", game.total_line - total, game.under_odds),
        ("moneyline", "home moneyline", f"{game.home} to win", diff, game.home_ml),
        ("moneyline", "away moneyline", f"{game.away} to win", -diff, game.away_ml),
    ]
    rows = []
    for market, side, bet, result, odds in bets:
        win, push = (result > 0).mean(), (result == 0).mean()
        rows.append({"market": market, "bet": bet, "odds": odds, "win_pct": win, "push_pct": push,
                     "edge": win * payout(odds) - (1 - win - push), "call": "pick" if side in picks else ""})
    return pd.DataFrame(rows)


def show(bets: pd.DataFrame) -> str:
    return bets.assign(win_pct=bets["win_pct"].map("{:.1%}".format), push_pct=bets["push_pct"].map("{:.1%}".format),
                       edge=bets["edge"].map("{:+.1%}".format)).to_string(index=False)


def save(tables: list[pd.DataFrame], path: Path) -> None:
    if not tables:
        print("\nNothing to log (no unstarted games with prices).")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).round(4).to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"\nSaved {sum(len(table) for table in tables)} rows to {path}")
