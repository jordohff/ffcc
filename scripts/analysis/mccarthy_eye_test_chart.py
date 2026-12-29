"""Does the data back up the eye test on J.J. McCarthy? Accuracy and progressions, 2026.

Run with: uv run --with matplotlib python scripts/analysis/mccarthy_eye_test_chart.py

FTN charts every throw by hand: which read it went to and whether it was catchable. Deep throws
are harder to complete, so catchable rate is compared with what's normal at the same depth.
The headlines are written by hand for 2026 through Week 15, so re-check them if WEEKS changes.
"""

import sys
from pathlib import Path

import nflreadpy as nfl
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))  # so we can import the shared chart style
import chart_style as cs

OUT = ROOT / "output" / "charts" / "jordodata_mccarthy_eye_test.png"
MCCARTHY = "00-0039923"
WEEKS = 15  # last week FTN has fully charted
MIN_DROPBACKS = 200


def load_dropbacks():
    plays = nfl.load_pbp([2026]).filter(
        pl.col("season_type") == "REG", pl.col("week") <= WEEKS, pl.col("qb_dropback") == 1,
        pl.col("two_point_attempt") != 1, pl.col("qb_spike") != 1, pl.col("qb_epa").is_not_null()
    ).with_columns(pl.col("play_id").cast(pl.Int32))
    charting = nfl.load_ftn_charting([2026]).drop("season", "week")
    return plays.join(charting, left_on=["game_id", "play_id"],
                      right_on=["nflverse_game_id", "nflverse_play_id"], how="left")


def charted_throws(dropbacks):
    """Aimed throws, with the catchable rate that's normal for each throw's depth."""
    throws = dropbacks.filter(
        pl.col("sack") == 0, pl.col("qb_scramble") == 0, pl.col("read_thrown").is_not_null(),
        ~pl.col("is_throw_away"), pl.col("air_yards").is_not_null()
    ).with_columns(pl.col("is_catchable_ball").cast(float).alias("catchable"))
    # A smooth curve of catchable rate by air yards, fit to every throw in the league
    depth = throws["air_yards"].clip(-6, 45).to_numpy()
    curve = np.polynomial.Polynomial.fit(depth, throws["catchable"].to_numpy(), 4)
    return throws.with_columns(pl.Series("expected", curve(depth))).with_columns(
        (pl.col("catchable") - pl.col("expected")).alias("over_expected"))


def qb_table(dropbacks, throws):
    """One row per QB. Every column is set up so that higher is better."""
    progression = pl.col("read_thrown").is_in(["1", "2", "CHK"])  # leaves out designed throws and scramble drills
    past_first = pl.col("read_thrown").is_in(["2", "CHK"])
    overall = dropbacks.group_by("id").agg(pl.len().alias("dropbacks"), pl.col("qb_epa").mean().alias("epa"),
                                           pl.col("cpoe").mean())
    by_throw = throws.group_by("id").agg(
        pl.col("qb_epa").filter(pl.col("read_thrown") == "1").mean().alias("first_epa"),
        (100 * pl.col("over_expected").mean()).alias("accuracy"),
        (100 * past_first.filter(progression).mean()).alias("past_first_share"),
        (100 * pl.col("over_expected").filter(past_first).mean()).alias("past_first_accuracy"),
        (-100 * pl.col("is_interception_worthy").cast(float).mean()).alias("avoids_int_worthy"))
    return overall.join(by_throw, on="id").filter(pl.col("dropbacks") >= MIN_DROPBACKS)


def signed(value, digits=1):
    return f"{value:+.{digits}f}".replace("-", "−")


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def draw_ranks(ax, qbs):
    rows = [("epa", "EPA per dropback", lambda v: signed(v, 2)),
            ("first_epa", "EPA on first-read throws", lambda v: signed(v, 2)),
            ("cpoe", "Completion % over expected", signed),
            ("accuracy", "Catchable rate vs. expected", lambda v: signed(v) + " pts"),
            ("past_first_accuracy", "Same, but past first read", lambda v: signed(v) + " pts"),
            ("past_first_share", "Gets past his first read", lambda v: f"{v:.0f}% of throws"),
            ("avoids_int_worthy", "Avoids INT-worthy throws", lambda v: f"{-v:.1f}% INT-worthy")]
    count = len(qbs)
    ax.grid(visible=False)
    for row, (column, label, show) in enumerate(rows):
        mine = qbs.filter(pl.col("id") == MCCARTHY)[column][0]
        rank = int((qbs[column] > mine).sum()) + 1
        print(f"{label}: {show(mine)}, {ordinal(rank)} of {count}, median {qbs[column].median():.2f}")
        ax.scatter(range(1, count + 1), [row] * count, s=42, color=cs.MUTED, alpha=0.5, lw=0)
        ax.scatter(rank, row, s=720, color=cs.SUNSET, ec=cs.CREAM, lw=2, zorder=4)
        ax.text(rank, row + 0.02, rank, ha="center", va="center", fontproperties=cs.bold(14), zorder=5)
        ax.text(count + 1.2, row - 0.17, label, va="center", fontproperties=cs.bold(14.5))
        ax.text(count + 1.2, row + 0.2, show(mine), va="center", fontsize=13, color=cs.SAGE)
    ax.axvline((count + 1) / 2, color=cs.GOLD, lw=2, ls=(0, (4, 2)), zorder=1)
    ax.text((count + 1) / 2 + 0.3, -0.62, "Middle of the pack", color=cs.GOLD, fontproperties=cs.bold(12.5), va="center")
    ax.set(xlim=(0, count + 14.5), ylim=(len(rows) - 0.4, -0.95))
    ax.set_yticks([])
    ax.set_xticks([1, 10, 20, count], ["1st (best)", "10th", "20th", f"{count}th"])
    cs.panel_title(ax, f"Where he ranks among {count} QBs")


def draw_reads(ax, throws):
    mine = throws.filter(pl.col("id") == MCCARTHY)
    labels = []
    ax.grid(axis="x", visible=False)
    for spot, (tag, name) in enumerate((("1", "First read"), ("2", "Second read"), ("CHK", "Checkdown"))):
        group = mine.filter(pl.col("read_thrown") == tag)
        labels.append(f"{name}\n{len(group)} throws")
        for offset, column, color in ((-0.2, "expected", cs.SKY), (0.2, "catchable", cs.SUNSET)):
            value = 100 * group[column].mean()
            ax.bar(spot + offset, value, width=0.37, color=color, zorder=3,
                   label=None if spot else {"expected": "Expected at that depth", "catchable": "McCarthy"}[column])
            ax.text(spot + offset, value + 1.2, f"{value:.0f}%", ha="center", fontproperties=cs.bold(15), zorder=4)
        print(name, len(group), group["catchable"].mean(), group["expected"].mean(), group["air_yards"].mean())
    ax.set_xticks(range(3), labels)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.legend(loc="upper left", ncols=2, facecolor=cs.PANEL, edgecolor="none", fontsize=12.5, labelcolor=cs.CREAM)
    cs.panel_title(ax, "Catchable throws, by read")


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    dropbacks = load_dropbacks()
    throws = charted_throws(dropbacks)
    qbs = qb_table(dropbacks, throws)
    fig, (left, right) = cs.new_figure(
        "The eye test on J.J. McCarthy checks out",
        "Good results on his first read. Below-average accuracy, and it drops sharply on second reads. "
        f"2026 through Week {WEEKS}.", 2, [1.6, 1])
    draw_ranks(left, qbs)
    draw_reads(right, throws)
    cs.finish(fig, OUT,
              f"QBs with {MIN_DROPBACKS}+ dropbacks. Expected catchable rate = league average at the same throw depth. "
              "Reads leave out designed throws and scramble drills; past first read = second read or checkdown.\n"
              "Small sample past his first read (49 throws). In 2025 he was close to expected on second reads "
              "(55 throws), so treat that drop-off as a warning sign, not a verdict.",
              "FTN charting + play-by-play via nflverse")
    print(f"wrote {OUT.relative_to(ROOT)}")
