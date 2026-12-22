"""Rank all 32 offensive lines for one season.

Run with: uv run scripts/analysis/offensive_line_rankings.py --season 2026

Pass protection = pressure rate and sack rate allowed. Run blocking = yards before
contact, stuffed-run rate and run success rate. The overall score averages the two.
(The sack charts use a version without sacks; see team_lines in line_data.py.)
"""

import argparse

import polars as pl
from line_data import load_tables, pull, team_lines, z

parser = argparse.ArgumentParser()
parser.add_argument("--season", type=int, default=2026)
parser.add_argument("--force", action="store_true", help="download fresh data first")
args = parser.parse_args()
if args.force:
    pull(force=True)

table = (
    team_lines(*load_tables())
    .with_columns(((-z("pressure_rate") - z("sack_rate")) / 2).alias("protection"))
    .with_columns(((pl.col("protection") + pl.col("run_raw")) / 2).alias("overall"))
    .filter(pl.col("season") == args.season)
    .with_columns(
        pl.col("overall").rank("min", descending=True).cast(int).alias("rank"),
        pl.col("protection").rank("min", descending=True).cast(int).alias("protection_rank"),
        pl.col("run_raw").rank("min", descending=True).cast(int).alias("run_rank"),
        (pl.col("pressure_rate", "sack_rate", "stuff_rate", "run_success") * 100).round(1),
        pl.col("yards_before_contact", "overall").round(2),
    )
    .sort("rank")
    .select("rank", "team", "overall", "protection_rank", "run_rank", "pressure_rate", "sack_rate",
            "yards_before_contact", "stuff_rate", "run_success")
)
with pl.Config(tbl_rows=32, tbl_cols=12, tbl_width_chars=160, tbl_hide_column_data_types=True):
    print(table)
