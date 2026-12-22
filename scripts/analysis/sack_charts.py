"""Draw the three @Jordodata sack charts into output/charts/.

Run with: uv run --with matplotlib python scripts/analysis/sack_charts.py

The numbers on the charts are calculated from the data. The headlines and panel titles are
written by hand for 2026 through Week 14, so re-check them (and WEEKS) after a fresh pull.
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl
from line_data import MIN_DROPBACKS, career_pairs, p2s_by_career_year, qb_seasons, qualified, year_pairs

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))  # so we can import the shared chart style
import chart_style as cs

OUT = ROOT / "output" / "charts"
SOURCE = "Pro Football Reference charting + play-by-play via nflverse"
WEEKS = "2026 through Week 14, plus Week 15 where charted."
LINE_NOTE = ("Line strength = pressure rate allowed + run blocking (yards before contact, stuffed runs, "
             f"success rate), weighted equally; sacks excluded. {WEEKS}\n")
DASHES = (0, (4, 2))


def correlation(x, y):
    return f"{np.corrcoef(x, y)[0, 1]:.2f}".replace("-", "−")


def zero_line(ax, vertical=False):
    ax.axhline(0, color=cs.SAGE, lw=1, zorder=1)
    if vertical:
        ax.axvline(0, color=cs.SAGE, lw=1, zorder=1)


def trend_line(ax, x, y, ends, **style):
    slope, intercept = np.polyfit(x, y, 1)
    ends = np.array(ends)
    ax.plot(ends, slope * ends + intercept, color=cs.GOLD, lw=3, ls=DASHES, **style)


def line_chart(qbs, stat, *, title, subtitle, answer, trend, y_label, y_range, step, gap_y, trend_ends,
               raw_stat, raw_label, others, note, filename):
    """Left panel: the stat vs. line strength. Right panel: this season vs. next season.

    step is one label-sized nudge in y units. others lists the extra labeled players as
    (name, season, label, x nudge, y nudge in steps).
    """
    def find(name, season):
        return qbs.filter((pl.col("display_name") == name) & (pl.col("season") == season)).row(0, named=True)

    mendoza, cousins = find("Fernando Mendoza", 2026), find("Kirk Cousins", 2026)
    fig, (left, right) = cs.new_figure(title, subtitle, 2, [1.75, 1])

    # Left: line strength
    zero_line(left, vertical=True)
    cs.signed(left)
    left.scatter(qbs["line"], qbs[stat], s=50, color=cs.MUTED, alpha=0.45, lw=0)
    trend_line(left, qbs["line"], qbs[stat], (-2.6, 2.6))
    left.text(2.65, y_range[1] - step, f"Trend: {trend} (r = {correlation(qbs['line'], qbs[stat])})",
              ha="right", va="center", color=cs.GOLD, fontproperties=cs.bold(14))
    left.plot([mendoza["line"]] * 2, [mendoza[stat], cousins[stat]], color=cs.CREAM, lw=1.5, ls=":", zorder=3)
    left.text(mendoza["line"] - 0.08, gap_y, f"Same line,\n{mendoza[stat] - cousins[stat]:.0f}-point gap",
              ha="right", va="center", fontsize=13, style="italic")
    for name, season, label, dx, dy in others:
        qb = find(name, season)
        left.scatter(qb["line"], qb[stat], s=58, color=cs.CREAM, zorder=4)
        left.text(qb["line"] + dx, qb[stat] + dy * step, label, va="center", fontsize=12.5, zorder=5)
    for qb, color, label in ((mendoza, cs.SUNSET, "Fernando Mendoza ’26"), (cousins, cs.SKY, "Kirk Cousins ’26")):
        x, y = qb["line"], qb[stat]
        left.scatter(x, y, s=300, color=color, ec=cs.CREAM, lw=2, zorder=6)
        left.text(x + 0.13, y - 0.15 * step, label, va="center", fontproperties=cs.bold(16), zorder=7)
        left.text(x + 0.13, y - step, raw_label(qb[raw_stat] * 100), va="center", fontsize=12.5,
                  color=cs.SAGE, zorder=7)
    left.set(xlim=(-2.75, 2.75), ylim=y_range)
    left.set_xlabel("←  Worse line       Offensive line strength (std. devs vs. season average)       Better line  →",
                    fontsize=13, labelpad=8)
    left.set_ylabel(y_label, fontsize=13)
    cs.panel_title(left, f"Does line quality explain it? {answer}")

    # Right: does it carry over to next season?
    pairs = year_pairs(qbs)
    following = stat + "_next"
    zero_line(right, vertical=True)
    cs.signed(right)
    cs.signed(right, "x")
    for changed, color, alpha, label in ((False, cs.MUTED, 0.6, "Same team"), (True, cs.SKY, 0.95, "Changed teams")):
        group = pairs.filter(pl.col("changed_teams") == changed)
        right.scatter(group[stat], group[following], s=50, color=color, alpha=alpha, lw=0, zorder=2 + changed,
                      label=f"{label} (n = {len(group)}, r = {correlation(group[stat], group[following])})")
    trend_line(right, pairs[stat], pairs[following], trend_ends, zorder=4,
               label=f"All pairs (r = {correlation(pairs[stat], pairs[following])})")
    right.axvline(mendoza[stat], color=cs.SUNSET, lw=2.5)
    right.text(mendoza[stat] - 0.25 * step, y_range[0] + 0.35 * step, "Mendoza ’26", ha="right", va="bottom",
               fontproperties=cs.bold(13))
    right.set(xlim=(y_range[0], y_range[1] - step), ylim=y_range)
    right.legend(loc="upper left", facecolor=cs.PANEL, edgecolor="none", framealpha=1, fontsize=12,
                 labelcolor=cs.CREAM, handletextpad=0.5, borderpad=0.3)
    right.set_xlabel("This season vs. league average (pts)", fontsize=13, labelpad=8)
    right.set_ylabel("Next season vs. league average (pts)", fontsize=13)
    cs.panel_title(right, "Is it sticky? Moderately.")
    cs.finish(fig, OUT / filename, LINE_NOTE + note, SOURCE)


def career_chart(careers):
    """Pressure-to-sack rate by NFL season, and what happened to rookies who started badly."""
    stat, following = "p2s_vs_avg", "p2s_vs_avg_next"
    fig, (left, right) = cs.new_figure(
        "The big sack fix comes in year two",
        f"Pressure-to-sack rate by NFL season. QB seasons since 2018 with {MIN_DROPBACKS}+ dropbacks "
        f"({len(careers)}). Lower is better.", 2, [1.5, 1])
    mendoza = careers.filter(pl.col("display_name") == "Fernando Mendoza")[stat][0]
    for ax in (left, right):
        zero_line(ax)
        ax.grid(axis="x", visible=False)
        cs.signed(ax)
        ax.set_ylim(-20, 30)
        ax.scatter(1, mendoza, s=280, color=cs.SUNSET, ec=cs.CREAM, lw=2, zorder=6)

    # Left: every QB season, with the average for each career year
    group = careers.with_columns(pl.col("career_year").clip(1, 9))
    jitter = np.random.default_rng(1).uniform(-0.17, 0.17, len(group))  # spread dots sideways
    left.scatter(group["career_year"] + jitter, group[stat], s=40, color=cs.MUTED, alpha=0.45, lw=0)
    average = group.group_by("career_year").agg(
        pl.len().alias("n"), pl.col(stat).mean().alias("mean"),
        (1.96 * pl.col(stat).std() / pl.len().sqrt()).alias("range")).sort("career_year")
    left.errorbar(average["career_year"], average["mean"], yerr=average["range"], color=cs.GOLD, lw=3, marker="o",
                  ms=11, mec=cs.PANEL, mew=1.5, elinewidth=2, zorder=4)
    left.text(1.25, mendoza + 0.2, "Mendoza ’26", fontproperties=cs.bold(15), va="center", zorder=7)
    left.text(1.2, average["mean"][0] + 1.2, f"Rookies: {average['mean'][0]:+.1f}", fontproperties=cs.bold(14),
              color=cs.GOLD, zorder=7)
    left.set_xticks(range(1, 10), [f"{year if year < 9 else '9+'}\nn={n}" for year, n in
                                   zip(average["career_year"], average["n"])])
    left.set_xlim(0.6, 9.5)
    left.set_xlabel("NFL season (gold = average with 95% range; dots = one QB season)", fontsize=13, labelpad=6)
    left.set_ylabel("Pressure-to-sack rate vs. league average (pts)", fontsize=13)
    cs.panel_title(left, "One step down after year one, then flat")

    # Right: rookies at +5 or worse, and their second season
    bad = career_pairs(careers).filter((pl.col("career_year") == 1) & (pl.col(stat) >= 5))
    label_nudges = {"Caleb Williams": 0, "Tua Tagovailoa": 0.2, "Bryce Young": -0.8, "Jayden Daniels": -0.3,
                    "Justin Fields": 0.3, "Drake Maye": 0, "Kyler Murray": -1.2, "Tyler Shough": 1.7}
    for qb in bad.iter_rows(named=True):
        labeled = qb["display_name"] in label_nudges
        right.plot([1, 2], [qb[stat], qb[following]], color=cs.CREAM if labeled else cs.MUTED, lw=1.7, marker="o",
                   ms=6.5, zorder=3 if labeled else 2)
        if labeled:
            right.text(2.06, qb[following] + label_nudges[qb["display_name"]], qb["display_name"], fontsize=13,
                       va="center")
    before, after = bad[stat].mean(), bad[following].mean()
    right.plot([1, 2], [before, after], color=cs.GOLD, lw=5, marker="o", ms=13, mec=cs.PANEL, mew=1.5, zorder=5)
    right.text(1.62, 25, f"Average of these {len(bad)} QBs: {before:+.1f} to {after:+.1f}", ha="center",
               fontproperties=cs.bold(14), color=cs.GOLD)
    right.text(0.93, mendoza, "Mendoza", ha="right", va="center", fontproperties=cs.bold(14))
    right.set_xlim(0.6, 2.65)
    right.set_xticks([1, 2], ["Rookie year", "Year two"])
    cs.panel_title(right, "Rookies who started out bad (+5 or worse)")
    cs.finish(fig, OUT / "jordodata_p2s_by_season.png",
              f"The right panel only includes QBs with {MIN_DROPBACKS}+ dropbacks in both years, so it leaves out "
              f"those who lost the job. {WEEKS}", SOURCE)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    all_qbs = qb_seasons()
    qbs = qualified(all_qbs)
    sample = f"Every QB season since 2018 with {MIN_DROPBACKS}+ dropbacks ({len(qbs)}). Lower is better."

    line_chart(
        qbs, "p2s_vs_avg", title="Mendoza’s sacks: more QB than O-line",
        subtitle=f"How often pressure becomes a sack. {sample}", answer="Barely.", trend="nearly flat",
        y_label="Pressure-to-sack rate vs. league average (pts)", y_range=(-24, 33), step=3, gap_y=-7.5,
        trend_ends=(-20, 24), raw_stat="p2s", raw_label=lambda value: f"{value:.0f}% became sacks",
        others=[("Tommy DeVito", 2023, "Tommy DeVito ’23", 0.09, 0), ("Joe Milton III", 2026, "Joe Milton ’26", 0.09, 0),
                ("Baker Mayfield", 2026, "Baker Mayfield ’26", 0.09, 0),
                ("Geno Smith", 2025, "Geno Smith ’25 (LV)", 0.06, 0.75), ("Josh Allen", 2024, "Josh Allen ’24", 0.09, 0),
                ("Derek Carr", 2024, "Derek Carr ’24", 0.09, -0.1),
                ("Lamar Jackson", 2025, "Lamar Jackson ’25", 0.09, 0),
                ("Patrick Mahomes", 2023, "Patrick Mahomes ’23", 0.09, 0)],
        note="PFR logs fewer pressures than Fantasy Points Data, so its pressure-to-sack rates run higher.",
        filename="jordodata_p2s_vs_ol.png")

    line_chart(
        qbs, "sack_rate_vs_avg", title="Mendoza’s line is only part of the problem",
        subtitle=f"Sacks per dropback. {sample}", answer="Partly.", trend="worse line, more sacks",
        y_label="Sack rate vs. league average (pts)", y_range=(-6, 12), step=0.95, gap_y=5.8,
        trend_ends=(-5, 9), raw_stat="sack_rate", raw_label=lambda value: f"Sacked on {value:.1f}%",
        others=[("Tommy DeVito", 2023, "Tommy DeVito ’23", 0.09, 0), ("Joe Milton III", 2026, "Joe Milton ’26", 0.09, 0),
                ("Baker Mayfield", 2026, "Baker Mayfield ’26", 0.09, -0.05),
                ("Geno Smith", 2025, "Geno Smith ’25 (LV)", 0.12, 0), ("Josh Allen", 2024, "Josh Allen ’24", 0.09, 0),
                ("Derek Carr", 2024, "Derek Carr ’24", 0.02, -0.75),
                ("Lamar Jackson", 2025, "Lamar Jackson ’25", -0.05, 0.65),
                ("Patrick Mahomes", 2023, "Patrick Mahomes ’23", 0.09, 0)],
        note="The line measure includes pressure, which quarterbacks also influence, so the link is partly built in.",
        filename="jordodata_sackrate_vs_ol.png")

    career_chart(p2s_by_career_year(all_qbs))
    print(f"wrote 3 charts to {OUT.relative_to(ROOT)}/")
