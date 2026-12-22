"""How Harrison Wallace III's start compares with past undrafted receivers.

Compares each receiver's first five regular-season games with a target:
    x = share of his team's targets in those games (how much they trust him)
    y = receiving yards per game (what he did with it)
Share is used instead of raw targets so pass-heavy teams don't get extra credit.

Run: uv run --with matplotlib python scripts/analysis/udfa_receivers.py [--refresh]
"""

import re
import sys
from pathlib import Path

import nflreadpy as nfl
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import chart_style as cs

CACHE = ROOT / "data" / "raw" / "analysis"
OUT = ROOT / "output" / "charts"
FIRST_SEASON = 2009  # target data has a gap from 2003 to 2008
GAMES = 5
WALLACE = "Harrison Wallace III"
SUPPLEMENTAL_PICKS = {"Josh Gordon", "Terrelle Pryor"}  # drafted, but not listed in the main draft


def load(name, pull):
    """Read a cached table, or download it the first time (or with --refresh)."""
    path = CACHE / f"udfa_{name}.parquet"
    if not path.exists() or "--refresh" in sys.argv:
        CACHE.mkdir(parents=True, exist_ok=True)
        pull().write_parquet(path)
    return pd.read_parquet(path)


def simple_name(name):
    return re.sub(r"[^a-z]", "", re.sub(r" (jr|sr|ii|iii|iv|v)\.?$", "", name.lower()))


def udfa_starts():
    """One row per undrafted receiver: his first five games with a target, plus career yards."""
    players = load("players", nfl.load_players)
    picks = load("picks", nfl.load_draft_picks)
    stats = load("stats", lambda: nfl.load_player_stats(list(range(FIRST_SEASON, 2027))))
    stats = stats[stats["season_type"] == "REG"]

    # Undrafted = not in the draft table by ID, or by name in the same class
    drafted_ids = set(picks["gsis_id"].dropna())
    drafted_wrs = picks[picks["position"] == "WR"]
    drafted_names = set(zip(drafted_wrs["season"], drafted_wrs["pfr_player_name"].map(simple_name)))
    receivers = players[(players["position"] == "WR") & (players["rookie_season"] >= FIRST_SEASON)]
    drafted = [
        player.gsis_id in drafted_ids
        or player.display_name in SUPPLEMENTAL_PICKS
        or (player.rookie_season, simple_name(player.display_name)) in drafted_names
        for player in receivers.itertuples()
    ]
    undrafted = receivers[receivers["draft_pick"].isna() & ~pd.Series(drafted, index=receivers.index)]

    team = stats.groupby(["season", "week", "team"])["targets"].sum().rename("team_targets").reset_index()
    games = stats[stats["player_id"].isin(undrafted["gsis_id"])].merge(team, on=["season", "week", "team"])
    career_yards = games.groupby("player_id")["receiving_yards"].sum()
    first = games[games["targets"] > 0].sort_values(["season", "week"]).groupby("player_id").head(GAMES)
    starts = first.groupby("player_id").agg(
        name=("player_display_name", "first"), season=("season", "min"), games=("week", "size"),
        targets=("targets", "sum"), team_targets=("team_targets", "sum"), yards=("receiving_yards", "sum"))
    starts = starts[starts["games"] == GAMES]
    starts["share"] = 100 * starts["targets"] / starts["team_targets"]
    starts["yards_pg"] = starts["yards"] / GAMES
    starts["career_yards"] = career_yards
    return starts.sort_values("share", ascending=False)


def chart(starts):
    wallace = starts[starts["name"] == WALLACE].iloc[0]
    others = starts[starts["name"] != WALLACE]
    if wallace["share"] <= others["share"].max():
        raise SystemExit("Wallace no longer has the top target share - rewrite the headline.")
    fig, (left, right) = cs.new_figure(
        f"Biggest early role by an undrafted WR since {FIRST_SEASON}",
        f"Each dot is a receiver’s first {GAMES} NFL games with a target. {len(starts)} undrafted wide receivers who entered "
        f"the league since {FIRST_SEASON}.", 2, [1.75, 1])

    # Left: role vs. production
    left.scatter(others["share"], others["yards_pg"], s=50, color=cs.MUTED, alpha=0.55, lw=0)
    for column, line in (("share", left.axvline), ("yards_pg", left.axhline)):
        line(starts[column].mean(), color=cs.GOLD, lw=1.5, ls="--", zorder=1)
    left.text(starts["share"].mean() + 0.2, 84, "Average", color=cs.GOLD, fontproperties=cs.bold(12.5), va="center")
    labels = {  # name: (x nudge, y nudge, alignment)
        "Victor Cruz": (0.35, 0, "left"), "Willie Snead": (-0.35, 0, "right"), "Doug Baldwin": (-0.35, 0, "right"),
        "Tyrell Williams": (-0.35, 0, "right"), "Allen Hurns": (-0.35, 0, "right"),
        "Kenbrell Thompkins": (0, -4, "center"), "Preston Williams": (-0.35, 0, "right"),
        "Adam Thielen": (0, -4, "center"), "Jakobi Meyers": (0, 4, "center"),
    }
    for name, (dx, dy, align) in labels.items():
        player = others[others["name"] == name].iloc[0]
        left.scatter(player["share"], player["yards_pg"], s=62, color=cs.CREAM, zorder=4)
        left.text(player["share"] + dx, player["yards_pg"] + dy, f"{name} ’{player['season'] % 100:02d}", ha=align,
                  va="center", fontsize=12.5, zorder=5)
    left.scatter(wallace["share"], wallace["yards_pg"], s=320, color=cs.SUNSET, ec=cs.CREAM, lw=2, zorder=6)
    left.text(wallace["share"], wallace["yards_pg"] + 9, "Harrison Wallace ’26", ha="center", va="center",
              fontproperties=cs.bold(16))
    left.text(wallace["share"], wallace["yards_pg"] + 5, f"{wallace['share']:.0f}% of targets, "
              f"{wallace['yards_pg']:.0f} yards a game", ha="center", va="center", fontsize=12.5, color=cs.SAGE)
    left.set(xlim=(0, 28), ylim=(-3, 88))
    left.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    left.set_xlabel("Share of team’s targets", fontsize=13, labelpad=8)
    left.set_ylabel("Receiving yards per game", fontsize=13)
    cs.panel_title(left, "Bigger role to the right, more yards going up")

    # Right: careers of the receivers with the next-biggest roles
    closest = others.head(8).iloc[::-1]
    right.barh(range(len(closest)), closest["career_yards"], color=cs.SKY, height=0.62)
    for i, (_, player) in enumerate(closest.iterrows()):
        right.text(player["career_yards"] + 130, i, f"{player['career_yards']:,.0f}", va="center",
                   fontproperties=cs.bold(13))
    right.set_yticks(range(len(closest)), [f"{p['name']} ({p['share']:.0f}%)" for _, p in closest.iterrows()])
    right.tick_params(axis="y", labelcolor=cs.CREAM)
    right.grid(axis="y", visible=False)
    right.set_xlim(0, closest["career_yards"].max() * 1.28)
    right.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    right.set_xlabel("Career receiving yards so far", fontsize=13, labelpad=8)
    cs.panel_title(right, "The next 8: mixed careers")
    # Slide the right panel over to make room for the names
    left.set_position([0.065, 0.235, 0.505, 0.54])
    right.set_position([0.735, 0.235, 0.24, 0.54])
    cs.finish(fig, OUT / "harrison_wallace_udfa.png",
              "Regular season, through Week 15 of 2026. Games without a target are skipped, and the five games can span "
              "seasons.\nFive games is a small sample. Percentages on the right are target share in those first five games.",
              "nflverse")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    table = udfa_starts()
    print(table.head(12).round(1).to_string())
    print("yards rank:", int((table["yards_pg"] > table.loc[table["name"] == WALLACE, "yards_pg"].iloc[0]).sum()) + 1,
          "of", len(table))
    chart(table)
