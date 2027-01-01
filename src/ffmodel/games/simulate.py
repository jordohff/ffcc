"""Simulate a game 10,000 times and price the bets.

The simulation starts at our projection and adds misses from real past games with a similar
spread and total, so the spread of outcomes is as wide as real football.
"""

import numpy as np
import pandas as pd

SIMILAR_GAMES = 400
WINDY_MPH = 10  # NFL unders in this much wind won 56% in 2010-22 and 55% in 2023-26


def _margin_weights(past_margins: pd.Series, simulated: np.ndarray) -> np.ndarray:
    """Make common final margins (3, 7, 10...) as common as they really are, and ties rare."""
    size = np.minimum(past_margins.abs().astype(int), 40)
    actual = np.bincount(size, minlength=41) / len(size)
    kernel = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2)
    mirrored = np.concatenate([actual[1:][::-1] / 2, [actual[0]], actual[1:] / 2])
    smooth = np.convolve(np.pad(mirrored, 6, mode="edge"), kernel / kernel.sum(), mode="valid")
    smooth_size = np.concatenate([[smooth[40]], 2 * smooth[41:]])
    ratio = np.where(np.arange(41) < 25, actual / smooth_size, 1.0)
    return ratio[np.minimum(np.abs(simulated), 40).astype(int)]


def simulate_game(margin: float, total: float, tested: pd.DataFrame, n_sims: int = 10_000,
                  seed: int = 2027) -> tuple[np.ndarray, np.ndarray]:
    """Return simulated (home points, away points)."""
    rng = np.random.default_rng(seed)
    distance = ((tested["line"].abs() - abs(margin)) / 7) ** 2 + ((tested["total_line"] - total) / 7) ** 2
    similar = tested.loc[distance.nsmallest(SIMILAR_GAMES).index]
    margin_miss = (similar["margin"] - similar["line"]).to_numpy()
    total_miss = (similar["total"] - similar["total_line"]).to_numpy()
    total_miss = total_miss - np.median(total_miss)

    pick = rng.integers(0, len(similar), n_sims * 8)
    flip = rng.choice([-1, 1], len(pick))  # a miss is equally likely in either direction
    sim_margin = margin + flip * margin_miss[pick] + rng.uniform(-0.5, 0.5, len(pick))
    sim_total = total + total_miss[pick] + rng.uniform(-0.5, 0.5, len(pick))
    home = np.clip(np.round((sim_total + sim_margin) / 2), 0, None)
    away = np.clip(np.round((sim_total - sim_margin) / 2), 0, None)
    weights = _margin_weights(tested["margin"], home - away)
    keep = rng.choice(len(pick), n_sims, p=weights / weights.sum())
    return home[keep], away[keep]


def payout(american_odds: float) -> float:
    """Profit on a $1 winning bet: -110 pays 0.91, +350 pays 3.50."""
    return american_odds / 100 if american_odds > 0 else 100 / -american_odds


def price_bets(home_pts, away_pts, game) -> pd.DataFrame:
    """Win chance and expected profit per $1 for each available bet on one game.

    "pick" marks the spread and total side our own ratings prefer. It is NOT a claim of value:
    when tested on 900 past games per league, bets this simulator priced as profitable lost money
    (NFL moneylines -8% per $1, NFL spreads -3%, college spreads -5%), and it overrates big
    underdogs. That is also why moneylines never get a pick.
    """
    home_side = game.model_margin > game.line
    # The wind rule is the one total pick that held up in testing, so it overrides our ratings.
    over_side = game.model_total > game.total_line and not game.wind >= WINDY_MPH
    diff, total = home_pts - away_pts, home_pts + away_pts
    bets = [
        ("spread", f"{game.home} {-game.line:+g}", diff - game.line, game.home_spread_odds, home_side),
        ("spread", f"{game.away} {game.line:+g}", game.line - diff, game.away_spread_odds, not home_side),
        ("total", f"Over {game.total_line:g}", total - game.total_line, game.over_odds, over_side),
        ("total", f"Under {game.total_line:g}", game.total_line - total, game.under_odds, not over_side),
        ("moneyline", f"{game.home} to win", diff, game.home_ml, False),
        ("moneyline", f"{game.away} to win", -diff, game.away_ml, False),
    ]
    rows = []
    for market, bet, result, odds, preferred in bets:
        if pd.isna(odds):
            continue
        win, push = (result > 0).mean(), (result == 0).mean()
        edge = win * payout(odds) - (1 - win - push)
        rows.append({"market": market, "bet": bet, "odds": odds, "win_pct": win, "push_pct": push,
                     "edge": edge, "call": "pick" if preferred else ""})
    return pd.DataFrame(rows)
