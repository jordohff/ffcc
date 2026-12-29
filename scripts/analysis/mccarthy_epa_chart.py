"""Draw J.J. McCarthy's EPA per dropback by week, 2025 Vikings vs. 2026 Giants.

Run with: uv run --with matplotlib python scripts/analysis/mccarthy_epa_chart.py

The numbers come from the data. The headline is written by hand for 2026 through Week 15,
so re-check it after his next game.
"""

import sys
from pathlib import Path

import nflreadpy as nfl
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))  # so we can import the shared chart style
import chart_style as cs

OUT = ROOT / "output" / "charts" / "jordodata_mccarthy_epa_by_week.png"
MCCARTHY = "00-0039923"
MIN_DROPBACKS = 200  # to be included in the season ranking


def signed(value):
    return f"{value:+.2f}".replace("-", "−")


def load_dropbacks(season):
    """Regular-season dropbacks: passes, sacks and scrambles. No spikes or two-point tries."""
    return nfl.load_pbp([season]).filter(
        pl.col("season_type") == "REG", pl.col("qb_dropback") == 1, pl.col("two_point_attempt") != 1,
        pl.col("qb_spike") != 1, pl.col("qb_epa").is_not_null())


def draw_season(ax, season, team, color, weeks):
    dropbacks = load_dropbacks(season)
    league = dropbacks["qb_epa"].mean()
    mine = dropbacks.filter(pl.col("id") == MCCARTHY)
    games = mine.group_by("week").agg(
        pl.len().alias("n"), pl.col("qb_epa").mean(), pl.col("defteam").first(),
        (pl.col("home_team") == pl.col("posteam")).first().alias("home")).sort("week")
    ranked = dropbacks.group_by("id").agg(pl.len().alias("n"), pl.col("qb_epa").mean()).filter(
        pl.col("n") >= MIN_DROPBACKS).sort("qb_epa", descending=True)
    rank = ranked["id"].to_list().index(MCCARTHY) + 1
    print(season, f"avg {mine['qb_epa'].mean():.3f}, {len(mine)} dropbacks, rank {rank}/{len(ranked)}, league {league:.3f}")

    ax.grid(axis="x", visible=False)
    ax.bar(games["week"], games["qb_epa"], width=0.72, color=color, zorder=3)
    ax.axhline(0, color=cs.SAGE, lw=1.2, zorder=4)
    ax.axhline(league, color=cs.GOLD, lw=2, ls=(0, (4, 2)), zorder=5)
    for game in games.iter_rows(named=True):
        above = game["qb_epa"] >= 0
        # Labels for short positive bars start above the league line so it doesn't cross them
        y = max(game["qb_epa"], league) + 0.015 if above else game["qb_epa"] - 0.015
        ax.text(game["week"], y, signed(game["qb_epa"]), ha="center", va="bottom" if above else "top",
                fontproperties=cs.bold(13.5), zorder=6)
    played = {game["week"]: game for game in games.iter_rows(named=True)}
    ax.set_xticks(weeks, [f"{week}\n{'vs' if played[week]['home'] else 'at'}\n{played[week]['defteam']}"
                          if week in played else f"{week}\n–" for week in weeks])
    ax.set_xlim(weeks[0] - 0.6, weeks[-1] + 0.6)
    cs.panel_title(ax, f"{season} {team}: {signed(mine['qb_epa'].mean())} "
                       f"({rank}th of {len(ranked)} QBs)")
    return league


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, (left, right) = cs.new_figure(
        "J.J. McCarthy’s efficiency flipped in New York",
        "EPA per dropback by week. Expected points added per pass, sack or scramble; higher is better.",
        2, [18, 11])
    fig.subplots_adjust(wspace=0.06)
    league = draw_season(left, 2025, "Vikings", cs.SKY, range(1, 19))
    draw_season(right, 2026, "Giants", cs.SUNSET, range(6, 16))
    for ax in (left, right):
        ax.set_ylim(-0.62, 0.62)
        ax.yaxis.set_major_formatter(lambda v, _: signed(v) if abs(v) > 0.001 else "0")
    right.tick_params(labelleft=False)
    left.set_ylabel("EPA per dropback", fontsize=13)
    left.text(3, league + 0.015, "League average", color=cs.GOLD, fontproperties=cs.bold(13), va="bottom")
    cs.finish(fig, OUT, f"– = did not play (includes byes). Spikes and two-point tries excluded; receiver fumbles after "
                        f"the catch not charged to the QB.\nRanks are among QBs with {MIN_DROPBACKS}+ dropbacks. "
                        "2026 is through his Week 15 game; single games are 19 to 47 dropbacks, so expect big swings.",
              "play-by-play via nflverse")
    print(f"wrote {OUT.relative_to(ROOT)}")
