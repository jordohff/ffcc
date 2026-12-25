"""Draw the @Jordodata kicker chart (five seasons, Ka'imi Fairbairn highlighted).

Run with: uv run --with matplotlib python scripts/analysis/kicker_chart.py [--force]

Points added = 3 x (field goals made - field goals an average kicker would make from the same
distances). "Average" is a curve fit to every regular-season attempt in these seasons. Blocked
kicks count as misses; extra points are not included.
Fairbairn's edge over Dicker is within model error: nflverse's own make probabilities (the
added_nflverse column printed below) put Dicker slightly ahead. So the headline uses makes instead.

The numbers are calculated from the data. The headline, panel titles and label nudges were
written for 2026 through the Thursday game of Week 16, so re-check them after a fresh pull.
"""

import argparse
import sys
from pathlib import Path

import nflreadpy as nfl
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))  # so we can import the shared chart style
import chart_style as cs

CACHE = ROOT / "data" / "raw" / "analysis" / "field_goals.parquet"
OUT = ROOT / "output" / "charts" / "jordodata_fairbairn_kicking.png"
SEASONS = list(range(2022, 2027))
MIN_ATTEMPTS = 60
STAR, RIVAL = "K.Fairbairn", "C.Dicker"
BINS = ["Under 30", "30–39", "40–49", "50+"]


def load_kicks(force=False):
    """Every regular-season field goal attempt, one row per kick, oldest first."""
    if force or not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        # One season at a time, keeping only the columns we need, to save memory
        columns = ["season", "week", "season_type", "game_id", "play_id", "kicker_player_id",
                   "kicker_player_name", "kick_distance", "field_goal_attempt", "field_goal_result", "fg_prob"]
        pl.concat([nfl.load_pbp([season]).select(columns).filter(pl.col("field_goal_attempt") == 1)
                   for season in SEASONS], how="vertical_relaxed").write_parquet(CACHE)
    return (
        pl.read_parquet(CACHE)
        .filter(pl.col("season_type") == "REG")
        .sort("season", "week", "game_id", "play_id")
        .with_columns(
            (pl.col("field_goal_result") == "made").cast(int).alias("made"),
            pl.col("kick_distance").cut([29, 39, 49], labels=BINS).cast(str).alias("range"),
        )
    )


def add_expected(kicks):
    """Add each kick's chance of going in for an average kicker, from distance alone."""
    yards = kicks["kick_distance"].to_numpy() / 10
    curve = np.column_stack([yards, yards**2])
    chance = LogisticRegression(C=1e6).fit(curve, kicks["made"]).predict_proba(curve)[:, 1]
    return kicks.with_columns(pl.Series("expected", chance)).with_columns(
        (3 * (pl.col("made") - pl.col("expected"))).alias("added"))


def totals(kicks):
    return kicks.group_by("kicker_player_id").agg(
        pl.col("kicker_player_name").last().alias("name"), pl.len().alias("attempts"), pl.col("made").sum(),
        pl.col("added").sum(), (3 * (pl.col("made") - pl.col("fg_prob"))).sum().alias("added_nflverse"),
    ).filter(pl.col("attempts") >= MIN_ATTEMPTS).sort("added", descending=True)


def race_panel(ax, kicks, table):
    """Running total of points added, one line per kicker."""
    others = {"C.McLaughlin": ("McLaughlin", 1.6), "B.Aubrey": ("Aubrey", 0), "C.Little": ("Little", -1.9),
              "J.Moody": ("Moody", 0), "H.Butker": ("Butker", 0)}
    for player_id, name in table.select("kicker_player_id", "name").iter_rows():
        line = (kicks.filter(pl.col("kicker_player_id") == player_id)
                .group_by("season", "week", maintain_order=True).agg(pl.col("added").sum()))
        x = (line["season"] + line["week"] / 18.5).to_numpy()
        y = line["added"].cum_sum().to_numpy()
        color, width, order = {STAR: (cs.SUNSET, 4.5, 6), RIVAL: (cs.SKY, 3, 5)}.get(
            name, (cs.CREAM, 1.6, 4) if name in others else (cs.MUTED, 1.2, 2))
        ax.plot(x, y, color=color, lw=width, zorder=order, alpha=0.5 if color == cs.MUTED else 1,
                solid_capstyle="round", solid_joinstyle="round")
        if name in others:
            label, nudge = others[name]
            ax.text(x[-1] + 0.05, y[-1] + nudge, label, va="center", fontsize=12.5)
        elif name in (STAR, RIVAL):
            ax.scatter(x[-1], y[-1], s=130, color=color, ec=cs.CREAM, lw=1.8, zorder=7)
            ax.text(x[-1] + 0.09, y[-1] + (1.3 if name == STAR else -1.3), f"{name[2:]} {y[-1]:+.1f}", va="center",
                    fontproperties=cs.bold(16 if name == STAR else 13.5))
    ax.axhline(0, color=cs.GOLD, lw=2, ls=(0, (4, 2)), zorder=3)
    ax.text(2027.98, 0.7, "Average kicker", color=cs.GOLD, fontproperties=cs.bold(12.5), ha="right", va="bottom")
    cs.signed(ax)
    ax.grid(axis="x", visible=False)
    for season in SEASONS[1:]:
        ax.axvline(season, color=cs.GRID, lw=0.9)
    ax.set_xlim(2022, 2028.02)
    ax.set_xticks([season + 0.5 for season in SEASONS], SEASONS)
    ax.set_ylabel("Points added vs. an average kicker", fontsize=13)
    cs.panel_title(ax, "Running total of points added on field goals")


def distance_panel(ax, kicks):
    """Fairbairn's make rate against the league's, by distance."""
    star = kicks["kicker_player_name"] == STAR
    for row, label in enumerate(BINS):
        in_range = kicks["range"] == label
        his, league = kicks.filter(star & in_range)["made"], kicks.filter(~star & in_range)["made"]
        y = len(BINS) - 1 - row
        a, b = his.mean() * 100, league.mean() * 100
        ax.plot([b, a], [y, y], color=cs.SAGE, lw=3, zorder=2)
        ax.scatter(b, y, s=170, color=cs.GOLD, ec=cs.PANEL, lw=1.5, zorder=3)
        ax.scatter(a, y, s=260, color=cs.SUNSET, ec=cs.CREAM, lw=1.8, zorder=4)
        # Labels sit on the outer side of each dot
        side = 1 if a > b else -1
        ax.text(a + 1.5 * side, y, f"{a:.0f}%", ha="left" if side > 0 else "right", va="center",
                fontproperties=cs.bold(15))
        ax.text(b - 1.3 * side, y, f"{b:.0f}%", ha="right" if side > 0 else "left", va="center", fontsize=13)
        ax.text(a, y - 0.24, f"{his.sum()} of {len(his)}", ha="center", va="center", fontsize=12, color=cs.SAGE)
        if row == len(BINS) - 1:
            ax.text(a, y + 0.26, "Fairbairn", ha="center", fontproperties=cs.bold(13.5))
            ax.text(b, y + 0.26, "Everyone else", ha="center", fontproperties=cs.bold(13.5))
    ax.set(xlim=(60, 107), ylim=(-0.5, len(BINS) - 0.5))
    ax.grid(axis="y", visible=False)
    ax.set_yticks(range(len(BINS)), BINS[::-1])
    ax.set_xticks(range(60, 101, 10), [f"{v}%" for v in range(60, 101, 10)])
    ax.set_xlabel("Share of field goals made, by distance in yards", fontsize=13, labelpad=8)
    cs.panel_title(ax, "The edge comes from 30 yards and out")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="download fresh data first")
    kicks = add_expected(load_kicks(parser.parse_args().force))
    table = totals(kicks)
    with pl.Config(tbl_rows=12):
        print(table)
        print(table.sort("added_nflverse", descending=True).head(4))
        print(table.sort("made", descending=True).head(4))
    star = table.filter(pl.col("name") == STAR).row(0, named=True)

    fig, (left, right) = cs.new_figure(
        "Fairbairn: most field goals in the NFL since 2022",
        f"Ka’imi Fairbairn has made {star['made']} of {star['attempts']} ({star['made'] / star['attempts']:.0%}). "
        "Adjusted for distance, he and Cameron Dicker are the top two.", 2, [1.75, 1])
    race_panel(left, kicks, table)
    distance_panel(right, kicks)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cs.finish(fig, OUT,
              "Points added = 3 × (field goals made − makes expected from the same distances). Not adjusted for weather or "
              "stadium. Blocks count as misses; extra points excluded.\n"
              f"Left panel: the {len(table)} kickers with {MIN_ATTEMPTS}+ attempts. Regular seasons 2022–2026, "
              "through Thursday of Week 16, 2026.",
              "play-by-play via nflverse")
    print(f"wrote {OUT.relative_to(ROOT)}")
