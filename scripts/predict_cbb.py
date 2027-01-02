"""Projected scores for a day of men's college basketball, with current DraftKings prices from ESPN.

    uv run scripts/predict_cbb.py                     # today
    uv run scripts/predict_cbb.py --date 2027-01-02

Win chances come from simulations centered on the betting line. "pick" = the side our own projection
prefers, which has NOT beaten the line in testing (see ffmodel/games/cbb.py). Games that have not
started are added to data/bet_log/.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ffmodel.games import cbb, espn, picks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", type=pd.Timestamp, default=pd.Timestamp.now("America/New_York").strftime("%Y-%m-%d"))
    parser.add_argument("--n-sims", type=int, default=10_000)
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    season = args.date.year + (args.date.month >= 8)

    games = pd.concat([cbb.load_season(season - 1), cbb.load_season(season, current=True)])
    past = games[games["date"] < args.date]
    division_1 = set(past["home"]) | set(past["away"])

    rows = []
    for event in espn.scoreboard("cbb", args.date):
        price, teams = espn.prices(event), espn.sides(event)
        ids = {side: int(teams[side]["team"]["id"]) for side in teams}
        if price is None or not set(ids.values()) <= division_1:
            print(f"Skipped (no full price, or not two Division I teams): {event['name']}")
            continue
        rows.append({**price, **ids, "kickoff": pd.Timestamp(event["date"]),
                     "neutral": bool(event["competitions"][0].get("neutralSite")),
                     "home_name": teams["home"]["team"]["displayName"], "away_name": teams["away"]["team"]["displayName"]})
    if not rows:
        raise SystemExit("No games with prices.")
    slate = cbb.project(past, pd.DataFrame(rows))
    slate = slate.drop(columns=["home", "away"]).rename(columns={"home_name": "home", "away_name": "away"})

    log = []
    for game in slate.sort_values("kickoff").itertuples():
        home, away = cbb.simulate(game.line, game.total_line, args.n_sims)
        preferred = set()
        margin_gap, total_gap = round(game.model_margin - game.line, 1), round(game.model_total - game.total_line, 1)
        if margin_gap:  # no pick when we match the line
            preferred.add("home spread" if margin_gap > 0 else "away spread")
        if total_gap:
            preferred.add("over" if total_gap > 0 else "under")
        bets = picks.bet_table(game, home, away, preferred)
        ours = (game.model_total + game.model_margin) / 2
        when = game.kickoff.tz_convert("America/New_York").strftime("%a %b %d %I:%M %p ET")
        print(f"\n{game.away} at {game.home}, {when}{'  ** already started **' if game.kickoff <= now else ''}")
        print(f"  Our projection: {game.home} {ours:.0f}, {game.away} {game.model_total - ours:.0f}"
              f"   Gap from the line: spread {margin_gap:+.1f}, total {total_gap:+.1f}"
              f"   {game.home} wins {(home > away).mean():.0%}")
        print(picks.show(bets))
        if game.kickoff > now:
            log.append(bets.assign(logged_at=now.isoformat(timespec="seconds"), kickoff=game.kickoff.isoformat(),
                                   home=game.home, away=game.away, model_margin=round(game.model_margin, 1),
                                   model_total=round(game.model_total, 1)))
    picks.save(log, Path(f"data/bet_log/cbb_{season}.csv"))


if __name__ == "__main__":
    main()
