"""Today's games, prices and final scores from ESPN's public scoreboard (prices are DraftKings)."""

import pandas as pd
import requests

BASE = "https://site.api.espn.com/apis/site/v2/sports"
PATHS = {"nfl": "football/nfl", "cfb": "football/college-football",
         "cbb": "basketball/mens-college-basketball", "nhl": "hockey/nhl"}
GROUPS = {"cfb": "80", "cbb": "50"}  # without these ESPN only returns ranked teams


def get(sport: str, page: str, **params) -> dict:
    response = requests.get(f"{BASE}/{PATHS[sport]}/{page}", params=params, timeout=30)
    if response.status_code == 403:
        raise SystemExit("ESPN refused the request, usually from too many at once. Wait a few minutes and try again.")
    response.raise_for_status()
    return response.json()


def scoreboard(sport: str, date: pd.Timestamp) -> list[dict]:
    params = {"dates": date.strftime("%Y%m%d"), "limit": 400}
    if sport in GROUPS:
        params["groups"] = GROUPS[sport]
    return get(sport, "scoreboard", **params)["events"]


def sides(event: dict) -> dict:
    """{"home": ..., "away": ...} with each team's ESPN record for the game."""
    return {team["homeAway"]: team for team in event["competitions"][0]["competitors"]}


def _american(text: str) -> float:
    return 100.0 if text == "EVEN" else float(text)


def prices(event: dict) -> dict | None:
    """Current line, total and odds, or None if any are missing. `line` = points HOME is favored by."""
    try:
        odds = event["competitions"][0]["odds"][0]
        now = lambda market, side, field: odds[market][side]["close"][field]
        return {
            "line": -float(now("pointSpread", "home", "line")),
            "total_line": float(now("total", "over", "line").lstrip("ou")),
            "home_ml": _american(now("moneyline", "home", "odds")),
            "away_ml": _american(now("moneyline", "away", "odds")),
            "home_spread_odds": _american(now("pointSpread", "home", "odds")),
            "away_spread_odds": _american(now("pointSpread", "away", "odds")),
            "over_odds": _american(now("total", "over", "odds")),
            "under_odds": _american(now("total", "under", "odds")),
        }
    except (KeyError, IndexError, TypeError, ValueError):
        return None
