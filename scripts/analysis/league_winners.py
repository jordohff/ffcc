"""Find cheap players who won fantasy leagues: under 10 PPR points per game in
Weeks 1-14, then a big Weeks 15-17. Draws the @Jordodata scatterplot.

Run with: uv run --with matplotlib python scripts/analysis/league_winners.py

Each dot is one player-season. A "game" is any week with an offensive snap or a stat
line. Counting snaps matters: a player who played and did nothing has no stat line, so
stats alone would skip his zeros and make his average look better than it was.

The headline and label positions are written by hand for 2016-2025; re-check them if
SEASONS changes.
"""

import argparse
import sys
from pathlib import Path

import nflreadpy as nfl
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))  # so we can import the shared chart style
import chart_style as cs

CACHE = ROOT / "data" / "raw" / "analysis"
OUT = ROOT / "output" / "charts"
SEASONS = list(range(2016, 2026))  # the last ten finished seasons
MAX_EARLY = 10  # Weeks 1-14 average must be below this
WINNER = 20     # Weeks 15-17 average that counts as a league winner
KEYS = ["player_id", "season", "week"]


def load_games(force=False):
    """One row per player per regular-season game played, with PPR points."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "ppr_games.parquet"
    if path.exists() and not force:
        return pl.read_parquet(path)

    stats = (
        nfl.load_player_stats(SEASONS, summary_level="week")
        .filter((pl.col("season_type") == "REG") & pl.col("position").is_in(["QB", "RB", "WR", "TE"]))
        .select(*KEYS, "player_display_name", "position", "fantasy_points_ppr")
    )
    # Snap counts use a different player ID, so translate it first
    ids = nfl.load_players().select(pl.col("gsis_id").alias("player_id"), "pfr_id").drop_nulls()
    snaps = (
        nfl.load_snap_counts(SEASONS)
        .filter((pl.col("game_type") == "REG") & (pl.col("offense_snaps") > 0))
        .join(ids, left_on="pfr_player_id", right_on="pfr_id")
    )
    who = stats.group_by("player_id", "season").agg(
        pl.col("player_display_name").last().alias("name"), pl.col("position").last())
    games = (
        pl.concat([stats.select(KEYS), snaps.select(KEYS)]).unique()
        .join(stats.select(*KEYS, "fantasy_points_ppr"), on=KEYS, how="left")
        .with_columns(pl.col("fantasy_points_ppr").fill_null(0).alias("points"))
        .join(who, on=["player_id", "season"])
        .drop("fantasy_points_ppr")
    )
    games.write_parquet(path)
    return games


def early_vs_late(games):
    """Average points before and during the fantasy playoffs, one row per player-season."""
    def average(first, last, name):
        return (games.filter(pl.col("week").is_between(first, last))
                .group_by("player_id", "name", "position", "season")
                .agg(pl.col("points").mean().alias(name), pl.len().alias(f"{name}_games")))

    late = average(15, 17, "late").select("player_id", "season", "late", "late_games")
    return (average(1, 14, "early").join(late, on=["player_id", "season"])
            .filter((pl.col("early") < MAX_EARLY) & (pl.col("late_games") == 3))
            .with_columns((pl.col("late") - pl.col("early")).alias("jump"))
            .sort("late", descending=True))


def draw(table, path):
    winners = table.filter(pl.col("late") >= WINNER)
    rest = table.filter(pl.col("late") < WINNER)

    fig, ax = cs.new_figure(
        f"The {winners.height} league winners nobody saw coming",
        f"PPR points per game for players averaging under {MAX_EARLY} through Week 14, 2016–2025. "
        f"Only {winners.height} of {table.height:,} hit {WINNER}+ in Weeks 15–17.")
    ax.set_position([0.065, 0.205, 0.91, 0.62])  # one panel with no title, so use the extra room
    ax.scatter(rest["early"], rest["late"], s=30, color=cs.MUTED, alpha=0.4, lw=0)
    ax.scatter(winners["early"], winners["late"], s=150, color=cs.SUNSET, ec=cs.PANEL, lw=1.5, zorder=3)

    ax.plot([0, MAX_EARLY], [0, MAX_EARLY], color=cs.GOLD, lw=2.5, ls=(0, (4, 2)))
    ax.text(10.1, 10, "Same as before", fontproperties=cs.bold(12.5), color=cs.GOLD, va="center")
    ax.axhline(WINNER, color=cs.SAGE, lw=1)
    ax.text(0.08, WINNER + 0.3, f"League winner: {WINNER}+", fontproperties=cs.bold(12.5), color=cs.SAGE)

    # Labels sit right of the dot, except these, which would run into a neighbor
    left_side = {"Tyjae Spears", "Jerick McKinnon", "Tyler Higbee", "Xavier Worthy"}
    for row in winners.iter_rows(named=True):
        left = row["name"] in left_side
        ax.annotate(f"{row['name']} ’{row['season'] % 100}", (row["early"], row["late"]),
                    xytext=(-10 if left else 10, 0), textcoords="offset points",
                    ha="right" if left else "left", va="center", fontproperties=cs.bold(14), color=cs.CREAM)

    ax.set(xlim=(-0.2, 11.1), ylim=(-1, 30.5), xticks=range(0, 11, 2))
    ax.set_xlabel("Points per game, Weeks 1–14", fontproperties=cs.bold(14), labelpad=8)
    ax.set_ylabel("Points per game, Weeks 15–17", fontproperties=cs.bold(14), labelpad=8)
    cs.finish(fig, path, notes="Each dot is one player-season (QB, RB, WR, TE). Must have played at least once in "
              "Weeks 1–14 and in all three of Weeks 15–17. Averages are per game played, zeros included.",
              source="nflverse")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="download fresh data first")
    table = early_vs_late(load_games(parser.parse_args().force))
    OUT.mkdir(parents=True, exist_ok=True)
    draw(table, OUT / "league_winners.png")
    with pl.Config(tbl_rows=25, tbl_cols=12, tbl_hide_dataframe_shape=True, float_precision=1):
        print(table.head(25).select("name", "position", "season", "early", "early_games", "late", "jump"))
