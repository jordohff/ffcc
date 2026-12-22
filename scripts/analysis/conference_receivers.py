"""Draw the @Jordodata NFC vs. AFC wide receiver chart (TPRR vs. YPRR) into output/charts/.

Run with: uv run --with matplotlib python scripts/analysis/conference_receivers.py

TPRR = targets per route run (how often a receiver earns the ball).
YPRR = receiving yards per route run (what he does with his routes overall).

Real route data (nflverse participation) is only published after a season ends, so routes for
the current season are ESTIMATED: in each game, share of snaps played x his team's dropbacks.
We run the same estimate on last season, where real routes exist, to scale it and to see how
close it gets. The headline is written by hand, so re-check it after a fresh pull (delete
the cached receivers_*.parquet files in data/raw/analysis/ to re-pull).
"""

import sys
from pathlib import Path

import nflreadpy as nfl
import numpy as np
import polars as pl
from matplotlib.patheffects import withStroke

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))  # so we can import the shared chart style
import chart_style as cs

CACHE = ROOT / "data" / "raw" / "analysis"
OUT = ROOT / "output" / "charts" / "jordodata_nfc_vs_afc_wr.png"
SEASON = 2026
MIN_ROUTES = 250
# Hand-placed names (x, y nudge in points) for crowded stars. Re-check these after a fresh pull.
PLACED = {
    "Puka Nacua": (-2, 8), "CeeDee Lamb": (8, 0), "Amon-Ra St. Brown": (-3, 20),
    "DeVonta Smith": (8, 1), "Malik Nabers": (8, -3),
    "Justin Jefferson": (3, -8), "Matthew Golden": (1.5, 6), "Luther Burden III": (-42, 0),
    "George Pickens": (-10, -14), "Stefon Diggs": (8, 0), "Keenan Allen": (5, -8), "Rashee Rice": (10, -52),
}
AFC = ["BAL", "BUF", "CIN", "CLE", "DEN", "HOU", "IND", "JAX", "KC", "LAC", "LV", "MIA", "NE", "NYJ", "PIT", "TEN"]


def cached(name, load):
    """Read a table from the cache, downloading it the first time."""
    path = CACHE / f"receivers_{name}.parquet"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        load().write_parquet(path)
    return pl.read_parquet(path)


def load_dropbacks(season):
    """One row per regular-season dropback (attempt, sack, or scramble)."""
    return cached(f"dropbacks_{season}", lambda: nfl.load_pbp([season]).filter(
        (pl.col("season_type") == "REG") & (pl.col("qb_dropback") == 1) & (pl.col("two_point_attempt") == 0)
    ).select("game_id", pl.col("play_id").cast(pl.Int64), pl.col("posteam").alias("team")))


def receivers(season):
    """One row per WR: season targets, yards, latest team, and estimated routes (not yet scaled)."""
    team_dropbacks = load_dropbacks(season).group_by("game_id", "team").agg(pl.len().alias("dropbacks"))
    # Snap counts use Pro Football Reference IDs, so translate them to the IDs used everywhere else
    ids = cached("ids", lambda: nfl.load_players().select(
        pl.col("gsis_id").alias("player_id"), pl.col("pfr_id").alias("pfr_player_id"))).drop_nulls()
    routes = (
        cached(f"snaps_{season}", lambda: nfl.load_snap_counts([season]))
        .filter(pl.col("game_type") == "REG")
        .join(ids.unique("pfr_player_id"), on="pfr_player_id")
        .join(team_dropbacks, on=["game_id", "team"])
        .group_by("player_id").agg((pl.col("offense_pct") * pl.col("dropbacks")).sum().alias("est_routes"))
    )
    return (
        cached(f"stats_{season}", lambda: nfl.load_player_stats([season]))
        .filter((pl.col("season_type") == "REG") & (pl.col("position") == "WR"))
        .sort("week").group_by("player_id")
        .agg(pl.col("player_display_name", "team").last(), pl.col("targets", "receiving_yards").sum(),
             pl.col("week").max())
        .join(routes, on="player_id")
    )


def check_estimate(season):
    """Compare estimated with real routes. Returns the scale factor and the two correlations."""
    real = (
        cached(f"participation_{season}", lambda: nfl.load_participation([season]).select(
            pl.col("nflverse_game_id").alias("game_id"), pl.col("play_id").cast(pl.Int64), "offense_players"))
        .join(load_dropbacks(season), on=["game_id", "play_id"])
        .select(pl.col("offense_players").str.split(";").alias("player_id"))
        .explode("player_id").group_by("player_id").agg(pl.len().alias("routes"))
    )
    wrs = receivers(season).join(real, on="player_id").filter(pl.col("routes") >= MIN_ROUTES)
    scale = wrs["routes"].sum() / wrs["est_routes"].sum()
    fits = [np.corrcoef(wrs[stat] / wrs["routes"], wrs[stat] / wrs["est_routes"])[0, 1]
            for stat in ("targets", "receiving_yards")]
    error = (wrs["est_routes"] * scale / wrs["routes"] - 1).abs()
    print(f"{season} check: {len(wrs)} WRs, scale {scale:.3f}, r(TPRR) {fits[0]:.3f}, r(YPRR) {fits[1]:.3f}, "
          f"typical route error {error.median():.1%}, worst {error.max():.1%}")
    return scale, fits


def label_points(fig, ax, players):
    """Name the dots, best YPRR first, in the closest clear spot (with a thin line if it isn't right beside)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixels = fig.dpi / 72  # screen pixels per point
    dots = ax.transData.transform(players.select("tprr", "yprr").to_numpy())
    frame, taken, lines, skipped = ax.get_window_extent(), [], [], []
    angles = np.radians([0, 180, 90, 270, 30, 150, 330, 210, 60, 120, 300, 240])
    average = players["yprr"].mean()
    order = players.sort(pl.col("player_display_name").is_in(list(PLACED)), "yprr", descending=True)
    for player in order.iter_rows(named=True):
        first, last = player["player_display_name"].split(" ", 1)
        first = first if first.isupper() else f"{first[0]}."  # keep "DJ" and "KC"
        last = last.removesuffix(" Jr.").removesuffix(" III")
        point = (player["tprr"], player["yprr"])
        start = ax.transData.transform(point)
        # Good seasons are worth a longer leader line; the rest are named only if there's room close by
        distances = (8, 16, 26, 38, 52, 68) if player["yprr"] >= average else (8,)
        placed = PLACED.get(player["player_display_name"])
        spots = [placed] if placed else [(d * np.cos(a), d * np.sin(a)) for d in distances for a in angles]
        for dx, dy in spots:
            distance = np.hypot(dx, dy)
            ha = "left" if dx > 1 else "right" if dx < -1 else "center"
            va = "center" if abs(dy) < 1 else "bottom" if dy > 0 else "top"
            text = ax.annotate(f"{first} {last}", point, (dx, dy), textcoords="offset points",
                               ha=ha, va=va, fontsize=11.5, zorder=5,
                               path_effects=[withStroke(linewidth=3, foreground=cs.PANEL)])
            box = text.get_window_extent(renderer).padded(1.5 * pixels)
            line = start + np.outer(np.linspace(0, 1, 25), [dx * pixels, dy * pixels])
            gaps = np.hypot(*(line[:, None, :] - dots[None, :, :]).transpose(2, 0, 1)).min(axis=0)
            away = np.hypot(*(dots - start).T)
            others, not_touching = away > 1, away > 10 * pixels
            # When two dots touch, the name must point away from the other dot or they look swapped
            touching = (dots - start)[others & ~not_touching] @ [dx / distance, dy / distance]
            clear = (
                frame.x0 < box.x0 and box.x1 < frame.x1 and frame.y0 < box.y0 and box.y1 < frame.y1
                and (touching < 1).all()
                and not any(box.overlaps(other) for other in taken)
                and not box.padded(4 * pixels).count_contains(dots[others])
                and not any(box.count_contains(other) for other in lines)
                and (distance < 12 or (gaps[not_touching].min() > 6 * pixels
                                       and not any(other.count_contains(line) for other in taken)))
            )
            if placed or clear:
                taken.append(box)
                if distance > 12:
                    lines.append(line)
                    ax.annotate("", point, (dx, dy), textcoords="offset points", zorder=3,
                                arrowprops=dict(arrowstyle="-", color=cs.SAGE, lw=0.9, shrinkA=0, shrinkB=0))
                break
            text.remove()
        else:
            skipped.append(player["player_display_name"])
    print("no room to label:", ", ".join(skipped) or "nobody")


def main():
    scale, fits = check_estimate(SEASON - 1)
    everyone = receivers(SEASON).with_columns(routes=pl.col("est_routes") * scale)
    week = everyone["week"].max()
    wrs = everyone.filter(pl.col("routes") >= MIN_ROUTES).with_columns(
        tprr=pl.col("targets") / pl.col("routes") * 100, yprr=pl.col("receiving_yards") / pl.col("routes"),
        conference=pl.when(pl.col("team").is_in(AFC)).then(pl.lit("AFC")).otherwise(pl.lit("NFC"))).sort("yprr")

    def averages(group):  # totals over totals, so busier receivers count for more
        routes = group["routes"].sum()
        return group["targets"].sum() / routes * 100, group["receiving_yards"].sum() / routes

    average_x, average_y = averages(wrs)
    fig, axes = cs.new_figure(
        "The NFC has the edge at wide receiver",
        f"Targets vs. yards per route run (routes estimated). {len(wrs)} WRs with {MIN_ROUTES}+ routes, "
        f"{SEASON} through Week {week}.", 2)
    for ax, conference, color in zip(axes, ("NFC", "AFC"), (cs.SUNSET, cs.SKY)):
        group = wrs.filter(pl.col("conference") == conference)
        x, y = averages(group)
        print(f"{conference}: n={len(group)} TPRR {x:.1f}% YPRR {y:.2f} median {group['yprr'].median():.2f} "
              f"2+ YPRR: {(group['yprr'] >= 2).sum()}, without its best WR: "
              f"{averages(group.sort('yprr').head(-1))[1]:.2f}")
        ax.set(xlim=(7, 37), ylim=(0, 4.3))
        ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
        ax.axvline(average_x, color=cs.GOLD, lw=1.6, ls=(0, (4, 2)), zorder=1)
        ax.axhline(average_y, color=cs.GOLD, lw=1.6, ls=(0, (4, 2)), zorder=1)
        ax.scatter(group["tprr"], group["yprr"], s=75, color=color, ec=cs.PANEL, lw=1.2, zorder=4)
        ax.set_xlabel("Targets per route run (TPRR)", fontsize=13, labelpad=8)
        ax.set_ylabel("Yards per route run (YPRR)", fontsize=13)
        cs.panel_title(ax, f"{conference}: {y:.2f} YPRR, {x:.1f}% TPRR")
        label_points(fig, ax, group)
    print(wrs.sort("yprr", descending=True).select("player_display_name", "team", "routes", "tprr", "yprr").head(12))
    print("just missed:", everyone.filter(pl.col("routes").is_between(150, MIN_ROUTES)).sort(
        "receiving_yards", descending=True)["player_display_name"].head(8).to_list())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    cs.finish(fig, OUT, (
        f"Gold lines = average of all {len(wrs)} WRs. Panel titles = conference totals. Players are listed with their "
        "latest team. Some names are left off where dots crowd.\n"
        f"Routes = snap share × team dropbacks, scaled to {SEASON - 1} actuals (match with real {SEASON - 1} rates: "
        f"TPRR r = {fits[0]:.2f}, YPRR r = {fits[1]:.2f})."), "nflverse play-by-play + PFR snap counts")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
