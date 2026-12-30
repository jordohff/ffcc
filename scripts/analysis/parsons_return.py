"""Packers pressure rate before and after Micah Parsons' 2026 return (@Jordodata chart).

Run with: uv run --with matplotlib python scripts/analysis/parsons_return.py

Parsons first played in Week 12 (at the Rams), found from snap counts. PFR has only
filled in sacks for that game, so it can't be counted and "after" starts in Week 13.

The headline and the panel text are written by hand for games through Week 16, so
re-check them after a fresh pull.
"""

import polars as pl
from pressure_rates import ROOT, SEASON, cs, game_rows

TEAM = "GB"
RETURN_WEEK = 12


def rate(games):
    return 100 * games["pressures"].sum() / games["dropbacks"].sum()


def opponents_usual(all_games, team_games):
    """What these opponents allow against everyone else, weighted by dropbacks vs. our team."""
    others = all_games.filter(pl.col("defteam") != TEAM)
    expected = sum(game["dropbacks"] * rate(others.filter(pl.col("posteam") == game["posteam"]))
                   for game in team_games.iter_rows(named=True))
    return expected / team_games["dropbacks"].sum()


def main():
    games, _ = game_rows()
    packers = games.filter(pl.col("defteam") == TEAM).sort("week")
    before = packers.filter(pl.col("week") < RETURN_WEEK)
    after = packers.filter(pl.col("week") >= RETURN_WEEK)

    fig, (left, right) = cs.new_figure(
        "Packers pressure is up since Parsons' return",
        f"Share of opponent dropbacks where Green Bay pressured the quarterback, {SEASON} through "
        f"Week {packers['week'].max()}. Parsons came back in Week {RETURN_WEEK}.", 2, [1.7, 1])

    # Left: every game, in order
    schedule = [w for w in range(1, packers["week"].max() + 1) if w != 11]  # Week 11 was the bye
    slot = {week: i for i, week in enumerate(schedule)}
    names = {row["week"]: row["posteam"] for row in packers.iter_rows(named=True)} | {RETURN_WEEK: "LA"}
    for row in packers.iter_rows(named=True):
        x, value = slot[row["week"]], 100 * row["pressures"] / row["dropbacks"]
        left.bar(x, value, width=0.74, color=cs.SUNSET if row["week"] > RETURN_WEEK else cs.SKY, lw=0)
        left.text(x, 1, f"{value:.0f}%", ha="center", fontproperties=cs.bold(13), color=cs.PINE)
    left.text(slot[RETURN_WEEK], 1, "Parsons'\nfirst game\n(not fully\ncharted)", ha="center", fontsize=11.5,
              color=cs.CREAM)
    for group, label, y_text in ((before, "Before", 34), (after, "After", 54)):
        start, end = slot[group["week"].min()] - 0.45, slot[group["week"].max()] + 0.45
        left.plot([start, end], [rate(group)] * 2, color=cs.GOLD, lw=3, ls=(0, (4, 2)))
        left.text((start + end) / 2, y_text, f"{label}: {rate(group):.1f}%", ha="center",
                  fontproperties=cs.bold(20), color=cs.CREAM)
        left.text((start + end) / 2, y_text - 0.6, f"{group['pressures'].sum():.0f} pressures on "
                  f"{group['dropbacks'].sum()} dropbacks", ha="center", va="top", fontsize=12.5, color=cs.SAGE)
    left.set_xticks(range(len(schedule)), [f"{names[w]}\nWk {w}" for w in schedule])
    left.set(ylim=(0, 59), xlim=(-0.7, len(schedule) - 0.3))
    left.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    left.grid(axis="x", visible=False)
    cs.panel_title(left, "Pressure rate by game (gold = average)")

    # Right: is it just the schedule, or the whole league?
    rest = games.filter(pl.col("defteam") != TEAM)
    lines = [
        ("Packers", rate(before), rate(after), cs.SUNSET, 5),
        ("Rest of NFL", rate(rest.filter(pl.col("week") < RETURN_WEEK)),
         rate(rest.filter(pl.col("week") > RETURN_WEEK)), cs.MUTED, 3),
        ("Their opponents\nvs. other teams", opponents_usual(games, before), opponents_usual(games, after), cs.CREAM, 3),
    ]
    nudge = {"Rest of NFL": (-0.45, 0.35), "Their opponents\nvs. other teams": (0.45, -0.55)}  # keep labels apart
    for name, first, last, color, width in lines:
        print(f"{name!r}: {first:.1f} -> {last:.1f}")
        down, up = nudge.get(name, (0, 0))
        right.plot([0, 1], [first, last], color=color, lw=width, marker="o", ms=11)
        right.text(-0.07, first + down, f"{first:.1f}%", ha="right", va="center", fontproperties=cs.bold(14))
        right.text(1.07, last + up, f"{last:.1f}%  {name}", ha="left", va="center", fontproperties=cs.bold(14),
                   linespacing=1.1)
    right.set_xticks([0, 1], ["Weeks 1–10", f"Weeks 13–{packers['week'].max()}"])
    right.set(xlim=(-0.4, 2.2), ylim=(18, 31))
    right.set_yticks([])
    right.grid(False)
    cs.panel_title(right, "Not an easier schedule")

    out = ROOT / "output" / "charts" / f"parsons_return_{SEASON}.png"
    without_miami = rate(after.filter(pl.col("posteam") != "MIA"))
    cs.finish(fig, out, source="Pro Football Reference charting + play-by-play via nflverse",
              notes=f"Only {len(after)} charted games since his return, and Miami is a big part of the jump: without it the "
                    f"\"after\" rate is {without_miami:.1f}%.\nPressure = hurry, hit or sack. Games PFR has not fully "
                    "charted are left out, including Parsons' first game back.")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
