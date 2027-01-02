"""Grade every saved pick against the final score and print the record.

    uv run scripts/grade_picks.py

Reads the logs in data/bet_log/ plus main_leans.csv (the bets actually recommended, kept by hand) and
writes data/bet_log/graded.csv. If a game was logged more than once, the last run before it started counts.
"""

from pathlib import Path

import pandas as pd

from ffmodel.games import espn
from ffmodel.games.simulate import payout

LOG_DIR = Path("data/bet_log")
ESPN_TO_LOG = {"nfl": {"LAR": "LA", "WSH": "WAS"}, "nhl": {"LA": "LAK", "NJ": "NJD", "SJ": "SJS", "TB": "TBL", "UTAH": "UTA"}}
TEAM_FIELD = {"nfl": "abbreviation", "nhl": "abbreviation", "cfb": "location", "cbb": "displayName"}


def load_picks() -> pd.DataFrame:
    logs = []
    for sport in espn.PATHS:
        for path in sorted(LOG_DIR.glob(f"{sport}_*.csv")):
            logs.append(pd.read_csv(path).assign(sport=sport, list="all picks"))
    picks = pd.concat(logs, ignore_index=True)
    last_run = picks.groupby(["sport", "home", "away", "kickoff"])["logged_at"].transform("max")
    picks = picks[(picks["logged_at"] == last_run) & (picks["call"] == "pick")]
    leans = pd.read_csv(LOG_DIR / "main_leans.csv").assign(list="main leans")
    picks = pd.concat([picks, leans], ignore_index=True)
    columns = ["list", "sport", "kickoff", "home", "away", "market", "bet", "odds"]
    return picks[columns].assign(kickoff=pd.to_datetime(picks["kickoff"], utc=True))


def final_scores(picks: pd.DataFrame) -> dict:
    """{(sport, home, away, game date): (home score, away score)} for finished games."""
    local = picks["kickoff"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    wanted = set()
    for sport, day in zip(picks["sport"], local):
        wanted |= {(sport, day), (sport, day + pd.Timedelta(days=1))}  # a postponed game may be a day later
    scores = {}
    for sport, day in sorted(wanted):
        if day > pd.Timestamp.now():
            continue
        for event in espn.scoreboard(sport, day):
            if not event["status"]["type"]["completed"]:
                continue
            teams = espn.sides(event)
            names = [teams[side]["team"][TEAM_FIELD[sport]] for side in ("home", "away")]
            names = [ESPN_TO_LOG.get(sport, {}).get(name, name) for name in names]
            scores[(sport, *names, day)] = tuple(int(teams[side]["score"]) for side in ("home", "away"))
    return scores


def grade(pick, scores: dict) -> tuple[str, float]:
    day = pick.kickoff.tz_convert("America/New_York").tz_localize(None).normalize()
    score = None
    for days_later in (0, 1):
        score = score or scores.get((pick.sport, pick.home, pick.away, day + pd.Timedelta(days=days_later)))
    if score is None:
        return "pending", 0.0
    home, away = score
    if pick.market == "total":
        side, number = pick.bet.split()
        result = (home + away - float(number)) * (1 if side == "Over" else -1)
    else:
        result = home - away if pick.bet.startswith(pick.home) else away - home
        if pick.market == "spread":
            result += float(pick.bet.split()[-1])
    if result == 0:
        return "push", 0.0
    return ("win", payout(pick.odds)) if result > 0 else ("loss", -1.0)


def main() -> None:
    picks = load_picks()
    scores = final_scores(picks)
    picks[["result", "profit"]] = [grade(pick, scores) for pick in picks.itertuples()]
    picks["profit"] = picks["profit"].round(3)
    picks.sort_values(["list", "kickoff", "sport", "home"]).to_csv(LOG_DIR / "graded.csv", index=False)

    for name, group in picks.groupby("list"):
        print(f"\n{name.upper()} (profit is per $1 bet on each)")
        table = group.groupby(["sport", "market"]).agg(
            wins=("result", lambda r: (r == "win").sum()), losses=("result", lambda r: (r == "loss").sum()),
            pushes=("result", lambda r: (r == "push").sum()), pending=("result", lambda r: (r == "pending").sum()),
            profit=("profit", "sum"))
        table.loc[("TOTAL", ""), :] = table.sum()
        counts = ["wins", "losses", "pushes", "pending"]
        print(table.astype({column: int for column in counts}).round(2).to_string())


if __name__ == "__main__":
    main()
