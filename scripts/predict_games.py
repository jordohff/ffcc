"""Projected scores and betting picks for a list of games.

    uv run scripts/predict_games.py --league cfb --slate data/slates/2027-01-01_cfb.csv
    uv run scripts/predict_games.py --league nfl          # uses nflverse's own lines for the next 7 days

A slate CSV needs: home, away, line (points HOME is favored by, negative if underdog), total_line.
Optional odds: home_ml, away_ml, home_spread_odds, away_spread_odds, over_odds, under_odds
(spread/total odds default to -110). Retype the line you are actually offered: the picks depend on it.

Picks are added to data/bet_log/ so they can be graded later. Games already started are not logged.
"""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import nflreadpy as nfl
import pandas as pd

from ffmodel.games.data import load_games
from ffmodel.games.ratings import add_projections, backtest, rate_matchups, walk_forward
from ffmodel.games.simulate import WINDY_MPH, price_bets, simulate_game
from ffmodel.games.weather import kickoff_wind

SEASONS_OF_HISTORY = {"nfl": 7, "cfb": 4}
ODDS_COLUMNS = ["home_spread_odds", "away_spread_odds", "over_odds", "under_odds"]


def nfl_slate(season: int) -> pd.DataFrame:
    schedule = nfl.load_schedules([season]).to_pandas()
    today = datetime.now().date()
    days = pd.to_datetime(schedule["gameday"]).dt.date
    schedule = schedule[schedule["home_score"].isna() & (days >= today) & (days < today + timedelta(days=7))]
    schedule = schedule.rename(columns={"home_team": "home", "away_team": "away", "spread_line": "line",
                                        "home_moneyline": "home_ml", "away_moneyline": "away_ml"})
    columns = ["home", "away", "line", "total_line", "home_ml", "away_ml", *ODDS_COLUMNS]
    return schedule[columns].dropna(subset=["line", "total_line"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--league", choices=["nfl", "cfb"], required=True)
    parser.add_argument("--slate", help="CSV of games and lines (optional for the NFL)")
    parser.add_argument("--season", type=int, default=2026, help="season start year")
    parser.add_argument("--n-sims", type=int, default=10_000)
    args = parser.parse_args()
    if args.league == "cfb" and not args.slate:
        parser.error("college needs --slate")

    slate = pd.read_csv(args.slate) if args.slate else nfl_slate(args.season)
    for column in ["home_ml", "away_ml", *ODDS_COLUMNS]:
        if column not in slate:
            slate[column] = float("nan")
    slate[ODDS_COLUMNS] = slate[ODDS_COLUMNS].fillna(-110)

    games = load_games(args.league, list(range(args.season - SEASONS_OF_HISTORY[args.league] + 1, args.season + 1)))
    history = walk_forward(games, args.league)
    tested, report = backtest(history)
    print(f"Tested on {report['games']} past games:")
    for name in ("margin", "total"):
        r = report[name]
        print(f"  {name}: our average miss {r['model_miss']:.1f}, the line's {r['line_miss']:.1f}. Our side won "
              f"{r['win_rate']:.1%}. Weight on our number: {r['weight']:.2f} (+/- {r['weight_se']:.2f})")

    now = datetime.now(timezone.utc)
    season_games = games[games["season"] == args.season]
    upcoming = slate.merge(
        season_games[season_games["home_points"].isna()][["home", "away", "kickoff", "neutral"]],
        on=["home", "away"], how="left")
    if upcoming["kickoff"].isna().any():
        missing = upcoming[upcoming["kickoff"].isna()]
        raise SystemExit(f"Not found as an upcoming game (check team names and home/away):\n{missing[['home', 'away']]}")
    upcoming["neutral"] = upcoming["neutral"].astype(bool)
    upcoming = add_projections(history, rate_matchups(season_games[season_games["home_points"].notna()], upcoming))

    print("\n'pick' = the side our ratings prefer, not proven value (see price_bets).")
    # The wind rule was only tested on NFL games, so college games get no wind reading.
    upcoming["wind"] = [kickoff_wind(g.home, g.kickoff) if args.league == "nfl" and not g.neutral else float("nan")
                        for g in upcoming.itertuples()]
    log, summary = [], []
    for game in upcoming.sort_values("kickoff").itertuples():
        margin = game.line + report["margin"]["weight"] * (game.model_margin - game.line)
        total = game.total_line + report["total"]["weight"] * (game.model_total - game.total_line)
        home, away = simulate_game(margin, total, tested, args.n_sims)
        bets = price_bets(home, away, game)
        kickoff = game.kickoff.tz_convert("America/New_York").strftime("%a %b %d %I:%M %p ET")
        model_home = (game.model_total + game.model_margin) / 2
        print(f"\n{game.away} at {game.home}, {kickoff}{'  ** already started **' if game.kickoff <= now else ''}")
        print(f"  Our model alone: {game.home} {model_home:.0f}, {game.away} {game.model_total - model_home:.0f}"
              f"   Final projection: {game.home} {(total + margin) / 2:.0f}, {game.away} {(total - margin) / 2:.0f}"
              f"   {game.home} wins {(home > away).mean():.0%}")
        shown = bets.assign(win_pct=bets["win_pct"].map("{:.1%}".format), push_pct=bets["push_pct"].map("{:.1%}".format),
                            edge=bets["edge"].map("{:+.1%}".format))
        print(shown.to_string(index=False))
        picks = bets.loc[bets["call"] == "pick", "bet"].tolist()
        summary.append({"game": f"{game.away} at {game.home}", "projected": f"{game.home} {(total + margin) / 2:.0f}, "
                        f"{game.away} {(total - margin) / 2:.0f}", "spread pick": picks[0],
                        "spread gap": abs(game.model_margin - game.line), "total pick": picks[1],
                        "wind": game.wind, "wind rule": "UNDER" if game.wind >= WINDY_MPH else "",
                        "total gap": abs(game.model_total - game.total_line)})
        if game.kickoff > now:
            log.append(bets.assign(
                logged_at=now.isoformat(timespec="seconds"), kickoff=game.kickoff.isoformat(), home=game.home,
                away=game.away, model_margin=round(game.model_margin, 1), model_total=round(game.model_total, 1),
                wind=game.wind, final_margin=round(margin, 1), final_total=round(total, 1)).round(4))

    print("\nSUMMARY (gap = points between our number and the line)")
    print(pd.DataFrame(summary).sort_values("spread gap", ascending=False).round(1).to_string(index=False))
    if log:
        path = Path(f"data/bet_log/{args.league}_{args.season}.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(log).to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"\nSaved {sum(len(x) for x in log)} rows to {path}")


if __name__ == "__main__":
    main()
