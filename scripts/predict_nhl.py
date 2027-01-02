"""Projected scores and win chances for a day of NHL games, with current DraftKings prices from ESPN.

    uv run scripts/predict_nhl.py                     # today
    uv run scripts/predict_nhl.py --date 2027-01-02

First save fresh all_teams.csv and goalies.csv files from moneypuck.com/data.htm into
data/raw/moneypuck/ (by hand: MoneyPuck asks scripts not to download them).

Run it close to game time: the starting goalies matter, and early on they are only "Expected".
"pick" = the moneyline side our model
likes more than the book does, which has NOT made money in testing (see ffmodel/games/nhl.py).
Games that have not started are added to data/bet_log/.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ffmodel.games import espn, nhl, picks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", type=pd.Timestamp, default=pd.Timestamp.now("America/New_York").strftime("%Y-%m-%d"))
    parser.add_argument("--n-sims", type=int, default=10_000)
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    season = args.date.year + (args.date.month >= 8)

    rows = []
    for event in espn.scoreboard("nhl", args.date):
        price, teams = espn.prices(event), espn.sides(event)
        goalies = {side: (teams[side].get("probables") or [None])[0] for side in teams}
        if price is None or None in goalies.values():
            print(f"Skipped (no full price or no listed goalie): {event['name']}")
            continue
        row = {**price, "kickoff": pd.Timestamp(event["date"])}
        for side, goalie in goalies.items():
            abbreviation = teams[side]["team"]["abbreviation"]
            row[side] = nhl.TEAM_FIXES.get(abbreviation, abbreviation)
            row[f"{side}_goalie"] = goalie["athlete"]["displayName"]
            row[f"{side}_goalie_status"] = (goalie.get("status") or {}).get("name", "Unknown")
        rows.append(row)
    if not rows:
        raise SystemExit("No games with prices.")
    team_games = nhl.load_team_games()
    newest = team_games.loc[team_games["date"] < args.date, "date"].max()
    if newest < args.date - pd.Timedelta(days=1):
        print(f"WARNING: your MoneyPuck files stop at {newest:%b %d}. Download new ones for current ratings and rest.")
    slate = nhl.project(team_games, nhl.load_goalies(season - 1), pd.DataFrame(rows), args.date)

    log = []
    for game in slate.sort_values("kickoff").itertuples():
        market = nhl.market_home_win(game.home_ml, game.away_ml)
        home_win = nhl.blended_home_win(game.model_home_win, market)
        total = (game.model_total + nhl.market_total(game.total_line, game.over_odds, game.under_odds)) / 2
        home, away = nhl.simulate(home_win, total, args.n_sims)
        bets = picks.bet_table(game, home, away, {"home moneyline" if game.model_home_win > market else "away moneyline"})
        when = game.kickoff.tz_convert("America/New_York").strftime("%a %b %d %I:%M %p ET")
        print(f"\n{game.away} at {game.home}, {when}{'  ** already started **' if game.kickoff <= now else ''}")
        print(f"  Goalies: {game.away_goalie} ({game.away_goalie_status}) vs {game.home_goalie} ({game.home_goalie_status})")
        print(f"  Average score: {game.home} {home.mean():.1f}, {game.away} {away.mean():.1f}   {game.home} wins: "
              f"{home_win:.0%} (our model alone {game.model_home_win:.0%}, the book {market:.0%})")
        print(picks.show(bets))
        if game.kickoff > now:
            log.append(bets.assign(logged_at=now.isoformat(timespec="seconds"), kickoff=game.kickoff.isoformat(),
                                   home=game.home, away=game.away, home_goalie=game.home_goalie,
                                   away_goalie=game.away_goalie, model_home_win=round(game.model_home_win, 3),
                                   model_total=round(game.model_total, 1)))
    picks.save(log, Path(f"data/bet_log/nhl_{season}.csv"))


if __name__ == "__main__":
    main()
