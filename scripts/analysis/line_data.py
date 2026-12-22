"""Data and calculations shared by the offensive-line and sack scripts in this folder.

Pressures and yards before contact come from Pro Football Reference (PFR) charting,
available since 2018. Everything else comes from play-by-play. Both are pulled with
nflreadpy and cached in data/raw/analysis/ (not committed; re-pull any time).

Only games that PFR has charted are counted, so a rate never divides 13 games of
pressures by 14 games of dropbacks. The newest week is often only partly charted.
"""

from pathlib import Path

import nflreadpy as nfl
import polars as pl

CACHE = Path(__file__).resolve().parents[2] / "data" / "raw" / "analysis"
SEASONS = list(range(2018, 2027))
MIN_DROPBACKS = 150  # a QB season needs this many to count
TEAM_FIXES = {"LAR": "LA", "OAK": "LV"}  # PFR's codes -> the play-by-play codes

PLAY_COLUMNS = [
    "season", "week", "season_type", "posteam", "qb_dropback", "sack", "two_point_attempt",
    "rush_attempt", "qb_kneel", "rushing_yards", "success", "passer_player_id", "rusher_player_id",
]


def _pull_plays():
    # One season at a time, keeping only the columns we need, to save memory
    return pl.concat([nfl.load_pbp([season]).select(PLAY_COLUMNS) for season in SEASONS], how="vertical_relaxed")


SOURCES = {
    "pass": lambda: nfl.load_pfr_advstats(SEASONS, stat_type="pass", summary_level="week"),
    "rush": lambda: nfl.load_pfr_advstats(SEASONS, stat_type="rush", summary_level="week"),
    "plays": _pull_plays,
    "players": nfl.load_players,
}


def pull(force=False):
    """Download anything missing from the cache (or everything, with force=True)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, load in SOURCES.items():
        path = CACHE / f"{name}.parquet"
        if force or not path.exists():
            print(f"pulling {name}...")
            load().write_parquet(path)


def load_tables():
    """Return regular-season (pass charting, rush charting, plays), charted games only."""
    pull()
    team_code = pl.col("team").replace(TEAM_FIXES)
    passing = pl.read_parquet(CACHE / "pass.parquet").filter(pl.col("game_type") == "REG").with_columns(team_code)
    rushing = pl.read_parquet(CACHE / "rush.parquet").filter(pl.col("game_type") == "REG").with_columns(team_code)
    plays = (
        pl.read_parquet(CACHE / "plays.parquet")
        .filter((pl.col("season_type") == "REG") & (pl.col("two_point_attempt") == 0))
        .with_columns(pl.col("posteam").replace(TEAM_FIXES).alias("team"))
    )
    charted = passing.select("season", "week", "team").unique()
    return passing, rushing, plays.join(charted, on=["season", "week", "team"], how="semi")


def z(column):
    """Standard deviations above or below that season's league average."""
    column = pl.col(column)
    return ((column - column.mean()) / column.std()).over("season")


def team_lines(passing, rushing, plays):
    """One row per team season: raw blocking stats plus z-scores (higher = better)."""
    team = ["season", "team"]
    protection = (
        plays.filter(pl.col("qb_dropback") == 1)
        .group_by(team).agg(pl.len().alias("dropbacks"), pl.col("sack").sum().alias("sacks"))
        .join(passing.group_by(team).agg(pl.col("times_pressured").sum().alias("pressures")), on=team)
    )
    runs = (
        plays.filter((pl.col("rush_attempt") == 1) & (pl.col("qb_dropback") == 0) & (pl.col("qb_kneel") == 0))
        .group_by(team).agg((pl.col("rushing_yards") <= 0).mean().alias("stuff_rate"),
                            pl.col("success").mean().alias("run_success"))
    )
    before_contact = rushing.group_by(team).agg(
        (pl.col("rushing_yards_before_contact").sum() / pl.col("carries").sum()).alias("yards_before_contact"))
    return (
        protection.join(runs, on=team).join(before_contact, on=team)
        .with_columns((pl.col("pressures") / pl.col("dropbacks")).alias("pressure_rate"),
                      (pl.col("sacks") / pl.col("dropbacks")).alias("sack_rate"))
        .with_columns((-z("pressure_rate")).alias("pass_z"),
                      ((z("yards_before_contact") - z("stuff_rate") + z("run_success")) / 3).alias("run_raw"))
        .with_columns(z("run_raw").alias("run_z"))
        # Line strength: half pass protection, half run blocking. Sacks are left out on
        # purpose, or comparing it with a QB's sacks would be circular.
        .with_columns(((pl.col("pass_z") + pl.col("run_z")) / 2).alias("line"))
        .with_columns(z("line").alias("line"))
    )


def qb_seasons():
    """One row per QB, team and season, with sack stats minus that season's league average.

    p2s = pressure-to-sack rate (sacks / pressures). The "_vs_avg" columns are in points.
    """
    passing, rushing, plays = load_tables()
    players = (
        pl.read_parquet(CACHE / "players.parquet")
        .select("gsis_id", pl.col("pfr_id").alias("pfr_player_id"), "display_name", "position", "rookie_season")
        .drop_nulls("gsis_id").unique("gsis_id")
    )
    charted = passing.group_by("season", "team", "pfr_player_id").agg(
        pl.col("times_pressured").sum().alias("pressures"), pl.col("times_sacked").sum().alias("sacks"))
    qbs = (
        plays.filter(pl.col("qb_dropback") == 1)
        # On a scramble the QB is listed as the rusher, not the passer
        .with_columns(pl.coalesce("passer_player_id", "rusher_player_id").alias("gsis_id"))
        .group_by("season", "team", "gsis_id").agg(pl.len().alias("dropbacks"))
        .join(players, on="gsis_id").filter(pl.col("position") == "QB")
        .join(charted, on=["season", "team", "pfr_player_id"])
    )
    league = qbs.group_by("season").agg(
        (pl.col("sacks").sum() / pl.col("pressures").sum()).alias("league_p2s"),
        (pl.col("sacks").sum() / pl.col("dropbacks").sum()).alias("league_sack_rate"))
    lines = team_lines(passing, rushing, plays).select("season", "team", "line", "pass_z", "run_z")
    return (
        qbs.join(league, on="season").join(lines, on=["season", "team"])
        .with_columns((pl.col("sacks") / pl.col("pressures")).alias("p2s"),
                      (pl.col("sacks") / pl.col("dropbacks")).alias("sack_rate"))
        .with_columns(((pl.col("p2s") - pl.col("league_p2s")) * 100).alias("p2s_vs_avg"),
                      ((pl.col("sack_rate") - pl.col("league_sack_rate")) * 100).alias("sack_rate_vs_avg"))
        .sort("season", "team", "gsis_id")
    )


def qualified(qbs):
    return qbs.filter(pl.col("dropbacks") >= MIN_DROPBACKS)


def year_pairs(qbs):
    """Each QB's season next to their following one (their main team, if they had two)."""
    main = qbs.sort("dropbacks", descending=True).unique(["season", "gsis_id"], keep="first", maintain_order=True)
    return main.join(main.with_columns(pl.col("season") - 1), on=["season", "gsis_id"], suffix="_next").with_columns(
        (pl.col("team") != pl.col("team_next")).alias("changed_teams"))


def p2s_by_career_year(qbs):
    """One row per QB season with teams combined; career_year 1 is the rookie season."""
    return (
        qbs.group_by("season", "gsis_id", "display_name", "rookie_season", "league_p2s")
        .agg(pl.col("dropbacks", "sacks", "pressures").sum())
        .filter(pl.col("dropbacks") >= MIN_DROPBACKS)
        .with_columns((pl.col("season") - pl.col("rookie_season") + 1).alias("career_year"),
                      ((pl.col("sacks") / pl.col("pressures") - pl.col("league_p2s")) * 100).alias("p2s_vs_avg"))
        .sort("season", "gsis_id")
    )


def career_pairs(careers):
    """Each QB season from p2s_by_career_year next to the following one."""
    return careers.join(careers.with_columns(pl.col("season") - 1), on=["season", "gsis_id"], suffix="_next")
