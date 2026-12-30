"""Draw the @Jordodata team pressure-rate chart into output/charts/.

Run with: uv run --with matplotlib python scripts/analysis/pressure_rates.py

Pressure rate = dropbacks where the QB was pressured / all dropbacks. Pressures come from
Pro Football Reference (PFR) charting of the QB, so a play with two rushers in the
backfield counts once. A defense's rate is simply what the QBs it faced went through.

The headline is written by hand for 2026 through Week 16, so re-check it after a fresh pull.
"""

import sys
from pathlib import Path

import nflreadpy as nfl
import polars as pl
from line_data import TEAM_FIXES

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))  # so we can import the shared chart style
import chart_style as cs

SEASON = 2026
HIGHLIGHT = 5  # how many teams to color at each end


def game_rows():
    """One row per offense per game: dropbacks and pressures. Returns (rows, skipped game ids)."""
    dropbacks = (
        nfl.load_pbp(SEASON)
        .filter((pl.col("season_type") == "REG") & (pl.col("qb_dropback") == 1) & (pl.col("two_point_attempt") == 0))
        .group_by("game_id", "week", "posteam", "defteam").agg(pl.len().alias("dropbacks"))
    )
    charting = (
        nfl.load_pfr_advstats(SEASON, stat_type="pass", summary_level="week")
        .with_columns(pl.col("team").replace(TEAM_FIXES).alias("posteam"))
        .group_by("game_id", "posteam")
        .agg(pl.col("times_pressured").sum().alias("pressures"),
             (pl.col("times_hurried") + pl.col("times_hit")).sum().alias("hurries_and_hits"))
    )
    games = dropbacks.join(charting, on=["game_id", "posteam"], how="left")
    # Some games have no charting yet, or only the sacks filled in (no hurry or hit by either
    # team). Counting those would make both teams' rates look far too low, so skip them.
    charted = pl.col("hurries_and_hits").sum().over("game_id") > 0
    skipped = games.filter(~charted)["game_id"].unique().sort().to_list()
    return games.filter(charted), skipped


def rates(games, side):
    """Season pressure rate per team. side is 'posteam' (offense) or 'defteam' (defense)."""
    return (
        games.group_by(pl.col(side).alias("team"))
        .agg(pl.len().alias("games"), pl.col("dropbacks", "pressures").sum())
        .with_columns((100 * pl.col("pressures") / pl.col("dropbacks")).alias("rate"))
        .sort("rate", "team")
    )


def ranked_bars(ax, table, title, average, x_max):
    """Best team on top. Blue = the best teams, orange = the worst."""
    names, values = table["team"].to_list(), table["rate"].to_list()
    middle = len(names) - 2 * HIGHLIGHT
    colors = [cs.SKY] * HIGHLIGHT + [cs.MUTED] * middle + [cs.SUNSET] * HIGHLIGHT
    rows = range(len(names))
    ax.barh(rows, values, height=0.74, color=colors, lw=0)
    for row, value in zip(rows, values):  # at the base of the bar, clear of the average line
        ax.text(0.35, row + 0.04, f"{value:.1f}%", va="center", fontproperties=cs.bold(11.5), color=cs.PINE)
    ax.axvline(average, color=cs.GOLD, lw=2, ls=(0, (4, 2)))
    ax.text(average, len(names) + 0.2, f"NFL average {average:.1f}%", color=cs.GOLD, fontsize=11.5,
            ha="center", va="top")
    ax.set_yticks(rows, [f"{row + 1}  {name}" for row, name in enumerate(names)])
    ax.tick_params(axis="y", labelsize=11.5, labelcolor=cs.CREAM, pad=5)
    ax.set_xticks([])
    ax.grid(False)
    ax.set(xlim=(0, x_max), ylim=(len(names) + 0.1, -0.7))
    cs.panel_title(ax, title)


def main():
    games, skipped = game_rows()
    offense = rates(games, "posteam")
    defense = rates(games, "defteam").sort(["rate", "team"], descending=[True, False])
    average = 100 * games["pressures"].sum() / games["dropbacks"].sum()
    print(f"Skipped (not fully charted): {skipped}")
    with pl.Config(tbl_rows=40):
        print(offense, defense)

    fig, (left, right) = cs.new_figure(
        "Vikings bring the heat, Falcons stay clean",
        f"Share of dropbacks where the quarterback was pressured. {SEASON} regular season through "
        f"Week {games['week'].max()}, ranked best to worst.", ncols=2)
    # 32 rows need more height than the standard panel
    for ax, x in ((left, 0.075), (right, 0.56)):
        ax.set_position([x, 0.135, 0.415, 0.665])
    x_max = max(offense["rate"].max(), defense["rate"].max()) * 1.03
    ranked_bars(left, offense, "Offense: pressure allowed (lower is better)", average, x_max)
    ranked_bars(right, defense, "Defense: pressure created (higher is better)", average, x_max)

    out = ROOT / "output" / "charts" / f"pressure_rates_{SEASON}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cs.finish(fig, out, source="Pro Football Reference charting + play-by-play via nflverse",
              notes=f"Blue = {HIGHLIGHT} best, orange = {HIGHLIGHT} worst. Pressure = hurry, hit or sack. "
                    f"Leaves out {len(skipped)} games PFR has not fully charted.")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
