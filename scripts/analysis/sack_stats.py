"""How much of a QB's sack problem is the line, and does it last?

Run with: uv run scripts/analysis/sack_stats.py

Prints the numbers behind the charts in sack_charts.py. Correlations (r) run from -1 to 1;
near 0 means no relationship.
"""

import numpy as np
import polars as pl
from line_data import career_pairs, p2s_by_career_year, qb_seasons, qualified, year_pairs


def show(label, x, y):
    print(f"  {label:44s} r = {np.corrcoef(x, y)[0, 1]:+.2f}  (n = {len(x)})")


qbs = qualified(qb_seasons())
pairs = year_pairs(qbs)

for stat, name in (("p2s_vs_avg", "PRESSURE-TO-SACK RATE"), ("sack_rate_vs_avg", "SACK RATE")):
    print(f"\n{name} (vs. league average)")
    show("vs. line strength", qbs["line"], qbs[stat])
    show("vs. run blocking only", qbs["run_z"], qbs[stat])
    show("this season vs. next", pairs[stat], pairs[stat + "_next"])
    for changed, label in ((False, "same team"), (True, "changed teams")):
        group = pairs.filter(pl.col("changed_teams") == changed)
        show(f"this season vs. next, {label}", group[stat], group[stat + "_next"])
    # Two QBs behind the same line. Each pair counts both ways round, since neither comes first.
    mates = qbs.join(qbs, on=["season", "team"], suffix="_b").filter(pl.col("gsis_id") != pl.col("gsis_id_b"))
    show("two QBs, same line (each pair twice)", mates[stat], mates[stat + "_b"])

careers = p2s_by_career_year(qbs=qb_seasons())
print("\nPRESSURE-TO-SACK RATE BY NFL SEASON (points vs. league average)")
by_year = careers.with_columns(pl.col("career_year").clip(1, 9)).group_by("career_year").agg(
    pl.len().alias("n"), pl.col("p2s_vs_avg").mean().alias("average")).sort("career_year")
for year, n, average in by_year.iter_rows():
    print(f"  season {year}{'+' if year == 9 else ' '}  {average:+.1f}  (n = {n})")

# Did a bad season (+5 or worse) carry over? If veterans improve too, part of the rookie
# jump is just an extreme number drifting back toward average.
next_year = career_pairs(careers).filter(pl.col("p2s_vs_avg") >= 5)
for label, group in (("rookies", next_year.filter(pl.col("career_year") == 1)),
                     ("veterans", next_year.filter(pl.col("career_year") > 1))):
    improved = (group["p2s_vs_avg_next"] < group["p2s_vs_avg"]).sum()
    print(f"  bad {label}: {group['p2s_vs_avg'].mean():+.1f} -> {group['p2s_vs_avg_next'].mean():+.1f} "
          f"the next year ({improved} of {len(group)} improved)")
