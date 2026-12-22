"""Grade the locked weekly projections against what actually happened.

Each file in data/weekly_locks/ was saved before that week's games, so this is an
honest test. It also replays the season week by week with the current method, where each
week's scoring rate is updated using only results from the weeks before it.

Compared on the same players:
    locked   the projection we saved before that week (Weeks 1-15 never updated for 2026 results)
    updated  the replay: preseason rate averaged with 2026 results through the prior week
    average  each player's 2026 points per game before that week (a simple baseline)
    experts  FantasyPros weekly consensus ranks, collected each Friday. That gives them about
             three more days of news than our Tuesday locks, and Thursday's game is over.

Run: uv run scripts/backtest_weekly.py [--scoring ppr] [--refresh]
"""

import argparse
import re
from pathlib import Path

import nflreadpy as nfl
import numpy as np
import pandas as pd
import requests

from ffmodel.season import MATCHUP_STRENGTH, update_rate

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "raw" / "analysis"
SEASON = 2026
EXPERTS_URL = "https://raw.githubusercontent.com/dynastyprocess/data/master/files/db_fpecr.parquet"
STARTERS = {"QB": 12, "RB": 24, "WR": 24, "TE": 12}  # how many start each week in a 12-team league


def simple_name(name):
    return re.sub(r"[^a-z]", "", re.sub(r" (jr|sr|ii|iii|iv|v)\.?$", "", str(name).lower()))


def cached(name, pull, refresh):
    path = CACHE / f"{name}.parquet"
    if refresh or not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        pull(path)
    return pd.read_parquet(path)


def pull_experts(path):
    raw = path.with_suffix(".download")
    response = requests.get(EXPERTS_URL, timeout=120)
    response.raise_for_status()
    raw.write_bytes(response.content)
    ranks = pd.read_parquet(raw, columns=["page_type", "player", "ecr", "scrape_date"])
    raw.unlink()
    pages = ["weekly-" + position.lower() for position in STARTERS]
    ranks = ranks[ranks["page_type"].isin(pages) & (ranks["scrape_date"] >= f"{SEASON}-09-01")]
    ranks.to_parquet(path)


def build_table(scoring, refresh=False):
    """One row per locked player-week, with actual points and the two comparisons."""
    stats = cached("weekly_stats_2026", lambda p: nfl.load_player_stats([SEASON]).write_parquet(p), refresh)
    snaps = cached("snaps_2026", lambda p: nfl.load_snap_counts([SEASON]).write_parquet(p), refresh)
    players = cached("udfa_players", lambda p: nfl.load_players().write_parquet(p), refresh)
    schedule = cached("schedule_2026", lambda p: nfl.load_schedules([SEASON]).write_parquet(p), refresh)
    experts = cached("experts_2026", pull_experts, refresh)
    schedule = schedule[schedule["game_type"] == "REG"]

    files = sorted((ROOT / "data" / "weekly_locks").glob(f"week*_{SEASON}_{scoring}.csv"))
    locks = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    locks = locks[~locks["is_bye"] & locks["player_id"].notna()]

    # Keep only teams whose game is final and whose stats have been published
    stats = stats[stats["season_type"] == "REG"].copy()
    games = pd.concat([schedule[["week", f"{side}_team", "home_score"]].rename(columns={f"{side}_team": "team"})
                       for side in ("home", "away")])
    final = games[games["home_score"].notna()][["week", "team"]].merge(stats[["week", "team"]].drop_duplicates())
    table = locks.merge(final, on=["week", "team"])

    stats["actual"] = stats["fantasy_points_ppr"]
    if scoring == "half_ppr":
        stats["actual"] = (stats["fantasy_points"] + stats["fantasy_points_ppr"]) / 2
    table = table.merge(stats[["player_id", "week", "actual"]], on=["player_id", "week"], how="left")

    # Played = has a stat line or took an offensive snap (a receiver with no targets still played)
    ids = players[["gsis_id", "pfr_id"]].dropna()
    snaps = snaps[snaps["offense_snaps"] > 0].merge(ids, left_on="pfr_player_id", right_on="pfr_id")
    on_field = set(zip(snaps["gsis_id"], snaps["week"]))
    snapped = [key in on_field for key in zip(table["player_id"], table["week"])]
    table["played"] = table["actual"].notna() | pd.Series(snapped, index=table.index)
    table["actual"] = table["actual"].fillna(0)

    # Each player's points per game before that week
    history = stats[["player_id", "week", "actual"]]
    for week in table["week"].unique():
        before = history[history["week"] < week].groupby("player_id")["actual"].agg(["mean", "size"])
        rows = table["week"] == week
        table.loc[rows, "average"] = table.loc[rows, "player_id"].map(before["mean"])
        table.loc[rows, "games_before"] = table.loc[rows, "player_id"].map(before["size"]).fillna(0)

    # The replay. Locks before Week 16 don't store the preseason rate, so undo their matchup adjustment.
    # Players locked at 0 (out) stay at 0.
    preseason = table["weekly_points_pred"] / table["matchup_factor"]
    if "preseason_ppg" in table:
        preseason = table["preseason_ppg"].fillna(preseason)
    points_before = (table["average"] * table["games_before"]).fillna(0)
    rate = update_rate(preseason, points_before, table["games_before"])
    table["updated"] = (rate * (1 + MATCHUP_STRENGTH * (table["matchup_factor"] - 1))).where(
        table["weekly_points_pred"] != 0, 0)

    # Expert ranks: the scrape that falls inside each week's game dates
    dates = schedule.groupby("week")["gameday"].agg(["min", "max"])
    experts = experts.assign(position=experts["page_type"].str[-2:].str.upper(), key=experts["player"].map(simple_name))
    experts["week"] = [next((w for w, d in dates.iterrows() if d["min"] <= day <= d["max"]), None)
                       for day in experts["scrape_date"].astype(str)]
    experts = experts.dropna(subset=["week"]).drop_duplicates(["week", "position", "key"])
    table["key"] = table["player_display_name"].map(simple_name)
    return table.merge(experts[["week", "position", "key", "ecr"]], on=["week", "position", "key"], how="left")


def rank_scores(table, scores):
    """Average over weeks: rank correlation, and share of the real top starters we also ranked there."""
    rows = []
    for (week, position), group in table.groupby(["week", "position"]):
        n = STARTERS[position]
        top = set(group.nlargest(n, "actual").index)
        for name, column in scores.items():
            rows.append((week, position, name, group[column].corr(group["actual"], method="spearman"),
                         len(top & set(group.nlargest(n, column).index)) / n))
    return pd.DataFrame(rows, columns=["week", "position", "source", "rank_corr", "hit_rate"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scoring", choices=["half_ppr", "ppr"], default="half_ppr")
    parser.add_argument("--refresh", action="store_true", help="re-download stats, schedule, and expert ranks")
    args = parser.parse_args()
    table = build_table(args.scoring, args.refresh)
    table["pred"] = table["weekly_points_pred"]
    played = table[table["played"] & (table["pred"] > 0)].copy()
    played["error"] = played["pred"] - played["actual"]
    print(f"{args.scoring}: weeks {table['week'].min()}-{table['week'].max()}, {len(played)} projections for "
          f"players who played\n")

    print("POINTS (error = projected minus actual; 'starters' = projected in the weekly starter range)")
    played["pred_rank"] = played.groupby(["week", "position"])["pred"].rank(ascending=False)
    starters = played[played["pred_rank"] <= played["position"].map(STARTERS)]
    for label, group in (("everyone", played), ("starters", starters)):
        out = group.groupby("position").agg(n=("error", "size"), projected=("pred", "mean"), actual=("actual", "mean"),
                                            bias=("error", "mean"), typical_miss=("error", lambda e: e.abs().mean()))
        print(label, out.round(2).to_string(), sep="\n")
    inside = played["actual"].between(played["sim_p10"], played["sim_p90"])
    print("\nActual landed inside the simulated 10-90% range (should be about 80%):")
    print(pd.DataFrame({"all": inside.groupby(played["position"]).mean(),
                        "starters": inside[starters.index].groupby(starters["position"]).mean()}).round(3).to_string())

    # Same players for every source, from Week 2 on (the average needs a prior game)
    shared = played.dropna(subset=["average", "ecr"]).copy()
    shared["experts"] = -shared["ecr"]
    result = rank_scores(shared, {"locked": "pred", "updated": "updated", "average": "average", "experts": "experts"})
    print(f"\nRANKINGS, same {len(shared)} player-weeks for every source")
    print(result.pivot_table(index="position", columns="source", values=["rank_corr", "hit_rate"], margins=True)
          .round(3).to_string())
    result["stretch"] = pd.cut(result["week"], [0, 5, 10, 18], labels=["weeks 2-5", "weeks 6-10", "weeks 11+"])
    print(result.pivot_table(index="stretch", columns="source", values=["rank_corr", "hit_rate"], observed=True)
          .round(3).to_string())

    # Week by week: how far off were the locks, and the replay that learns from the prior weeks?
    miss = pd.DataFrame({name: (played[column] - played["actual"]).abs()
                         for name, column in (("locked_miss", "pred"), ("updated_miss", "updated"))})
    by_week = miss.groupby(played["week"]).mean()
    starter_miss = miss.loc[starters.index].groupby(starters["week"]).mean().add_prefix("starter_")
    ranks = result[result["source"] != "average"].groupby(["week", "source"])["rank_corr"].mean().unstack()
    print("\nBY WEEK (typical miss in points, then rank correlation)")
    print(by_week.join(starter_miss).join(ranks.add_suffix("_rank")).round(2).to_string())
    print("\nTYPICAL MISS, all weeks:", miss.mean().round(2).to_dict(),
          "| starters:", miss.loc[starters.index].mean().round(2).to_dict())
    print(miss.groupby(played["position"]).mean().round(2).to_string())

    missed = table[~table["played"] & (table["pred"] >= 8)]
    zeroed = table[table["played"] & (table["pred"] <= 0) & (table["actual"] >= 8)]
    print(f"\nProjected 8+ but did not play: {len(missed)} "
          f"({len(missed) / (table['pred'] >= 8).sum():.0%} of all 8+ projections)")
    print(missed.groupby("week").size().to_dict())
    print(f"Projected 0 but scored 8+: {len(zeroed)}")
    print(zeroed.groupby("player_display_name")["week"].apply(list).to_string())

    steady = played[played["games_before"].notna()].groupby(["player_display_name", "position"]).agg(
        n=("error", "size"), projected=("pred", "mean"), actual=("actual", "mean"), bias=("error", "mean"))
    steady = steady[steady["n"] >= 6].sort_values("bias").round(1)
    print("\nMOST UNDERRATED\n", steady.head(12).to_string(), "\n\nMOST OVERRATED\n", steady.tail(12).to_string())
    return table


if __name__ == "__main__":
    main()
