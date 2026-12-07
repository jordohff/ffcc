"""Build shareable chart images from the 2026 in-season nflverse data.

    uv run scripts/make_social_graphs.py                 # half-PPR (default)
    uv run scripts/make_social_graphs.py --scoring ppr

Reads only free nflverse data (data/raw/inseason/ + schedules) - never the
paid sources in data/paid/, which can't be posted publicly. Run
`uv run scripts/pull_data.py --refresh-live` first to pick up the latest games.

Each chart is written as a standalone HTML/SVG page, then screenshotted to
PNG with the Playwright browser that's already installed in this environment
(no new project dependency). Output: output/graphs/*.html and *.png.

Charts:
  1. playoff_matchups  - every team's Week 15-17 opponents, colored by how many
                         fantasy points that opponent allows to each position
                         relative to league average.
  2. whos_peaking      - biggest risers and fallers: points per game over the
                         last 4 weeks vs. the weeks before that.
  3. usage_quadrant    - RB/WR/TE expected points per game (role) vs. points
                         above/below expected (cashing in or not), from
                         nflverse's ffopportunity model.

  4. backfield_splits  - 12 most split backfields: weekly share of RB carries +
                         targets per back (scoring-independent, one file).
  5. rookie_scorecard  - 2026 rookie RB/WR/TE points per game vs. draft pick,
                         over the range past rookies at that pick scored.
  6. boom_bust         - every game for the top 15 per position, colored by that
                         week's positional finish (top-12 boom / bust).
  7. team_tiers        - offensive vs. defensive EPA per play, every team
                         (scoring-independent, one file).
  8. te_snaps_targets  - TE snap share vs. targets per snap (stand-in for route
                         share vs. TPRR: no free 2026 routes data). One file.
  9. qb_epa_cpoe       - QB EPA per play vs. completion % over expected. One file.
 10. neutral_proe      - neutral-situation pass rate over expected per team, season
                         bar + last-4-weeks dot. One file.

Standing preference: every scatter-style chart gets a least-squares trend line
(add_trend_line). Charts with no x/y relationship to fit (the heatmap, the
dumbbell) don't.
"""

import argparse
import html
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INSEASON = ROOT / "data" / "raw" / "inseason"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "output" / "graphs"

SEASON = 2026
PLAYOFF_WEEKS = [15, 16, 17]
POSITIONS = ["QB", "RB", "WR", "TE"]
RECENT_WINDOW = 4          # "last N weeks" for the peaking chart
MIN_RECENT_GAMES = 3       # games required inside that window
MIN_EARLIER_GAMES = 4      # games required before it
MIN_PPG = 8.0              # fantasy-relevance floor (either window)
N_PER_SIDE = 12            # risers shown, fallers shown

# Diverging scale: blue = favorable matchup (defense allows MORE than average),
# red = tough, gray midpoint = about average. Values are % vs. league average.
BINS = [-0.25, -0.15, -0.05, 0.05, 0.15, 0.25]   # 7 buckets
FILLS = ["#a8191b", "#ec4647", "#f39c9c", "#efefef", "#84b9f3", "#257de0", "#0f4a96"]
INK_ON = ["#ffffff", "#ffffff", "#191919", "#191919", "#191919", "#ffffff", "#ffffff"]
BUCKET_LABELS = ["25%+ fewer", "15–25% fewer", "5–15% fewer", "within 5%",
                 "5–15% more", "15–25% more", "25%+ more"]

HANDLE = "@Jordodata"  # X handle shown in each chart's footer

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"


def load_weekly(scoring: str) -> pd.DataFrame:
    w = pd.read_parquet(INSEASON / f"weekly_stats_{SEASON}.parquet")
    w = w[(w.season_type == "REG") & w.position.isin(POSITIONS)].copy()
    if scoring == "ppr":
        w["pts"] = w.fantasy_points_ppr
    else:  # half-PPR = average of standard and full PPR (project convention)
        w["pts"] = (w.fantasy_points + w.fantasy_points_ppr) / 2
    return w


def bucket(v: float) -> int:
    for i, edge in enumerate(BINS):
        if v < edge:
            return i
    return len(BINS)


def page(title: str, body: str, width: int) -> str:
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{margin:0;background:{SURFACE};font-family:{FONT};color:{INK};}}
.wrap{{width:{width}px;padding:40px 48px 32px;box-sizing:border-box;}}
h1{{font-size:34px;margin:0 0 6px;font-weight:700;letter-spacing:-0.01em;}}
.sub{{font-size:17px;color:{INK2};margin:0 0 22px;}}
.foot{{font-size:13px;color:{INK2};margin-top:18px;display:flex;justify-content:space-between;}}
</style></head><body><div class="wrap">{body}</div></body></html>"""


# ---------------------------------------------------------------- chart 1
def playoff_matchups(w: pd.DataFrame, scoring_label: str, through: str) -> str:
    # Points each defense allows to each position, per game it played.
    allowed = w.groupby(["opponent_team", "position"]).pts.sum().unstack(fill_value=0)
    games = w.groupby("opponent_team").game_id.nunique()
    per_game = allowed.div(games, axis=0)
    rel = per_game / per_game.mean() - 1          # % vs league average

    sched = pd.read_parquet(RAW / "schedules.parquet")
    sched = sched[(sched.season == SEASON) & sched.week.isin(PLAYOFF_WEEKS)]
    opp = {}
    for r in sched.itertuples():
        opp[(r.home_team, r.week)] = (r.away_team, "vs")
        opp[(r.away_team, r.week)] = (r.home_team, "@")
    teams = sorted(rel.index)

    cw, ch, left, gap = 70, 30, 70, 18
    group_w = cw * len(PLAYOFF_WEEKS)
    width = left + len(POSITIONS) * group_w + (len(POSITIONS) - 1) * gap
    top = 58
    height = top + ch * len(teams)
    svg = [f'<svg width="{width}" height="{height}" font-family=\'{FONT}\'>']
    for pi, pos in enumerate(POSITIONS):
        x0 = left + pi * (group_w + gap)
        svg.append(f'<text x="{x0 + group_w / 2}" y="20" text-anchor="middle" font-size="18" '
                   f'font-weight="700" fill="{INK}">{pos}</text>')
        for wi, wk in enumerate(PLAYOFF_WEEKS):
            svg.append(f'<text x="{x0 + wi * cw + cw / 2}" y="46" text-anchor="middle" '
                       f'font-size="13" fill="{INK2}">Wk {wk}</text>')
    for ti, team in enumerate(teams):
        y = top + ti * ch
        svg.append(f'<text x="{left - 12}" y="{y + ch / 2 + 5}" text-anchor="end" font-size="15" '
                   f'font-weight="600" fill="{INK}">{team}</text>')
        for pi, pos in enumerate(POSITIONS):
            x0 = left + pi * (group_w + gap)
            for wi, wk in enumerate(PLAYOFF_WEEKS):
                x = x0 + wi * cw
                o = opp.get((team, wk))
                if o is None:  # bye
                    svg.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" '
                               f'rx="3" fill="{SURFACE}" stroke="{GRID}"/>'
                               f'<text x="{x + cw / 2}" y="{y + ch / 2 + 5}" text-anchor="middle" '
                               f'font-size="13" fill="{INK2}">BYE</text>')
                    continue
                b = bucket(rel.loc[o[0], pos])
                label = f"{'@' if o[1] == '@' else ''}{o[0]}"
                svg.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" '
                           f'rx="3" fill="{FILLS[b]}"/>'
                           f'<text x="{x + cw / 2}" y="{y + ch / 2 + 5}" text-anchor="middle" '
                           f'font-size="13" font-weight="600" fill="{INK_ON[b]}">{label}</text>')
    svg.append("</svg>")

    legend = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:16px;">'
        f'<span style="width:22px;height:14px;border-radius:3px;background:{FILLS[i]};'
        f'border:1px solid rgba(11,11,11,0.10);"></span>{BUCKET_LABELS[i]}</span>'
        for i in range(len(FILLS)))
    body = (f"<h1>Fantasy playoff matchups, Weeks 15–17</h1>"
            f'<p class="sub">Each cell is that week\'s opponent ("@" = away), colored by how many '
            f"{scoring_label} points the opponent allows to the position vs. league average "
            f"({through}). <b style='color:#257de0'>Blue = favorable</b>, "
            f"<b style='color:#ec4647'>red = tough</b>.</p>"
            f'<div style="font-size:14px;color:{INK2};margin-bottom:16px;">'
            f"<div style='margin-bottom:6px'>Points allowed vs. league average:</div>{legend}</div>"
            + "".join(svg)
            + f'<div class="foot"><span>Data: nflverse</span><span><b style="color:{INK}">{HANDLE}</b> · {SEASON} season</span></div>')
    return page("Playoff matchups", body, width + 96)


# ---------------------------------------------------------------- chart 2
def whos_peaking(w: pd.DataFrame, scoring_label: str, through: str):
    last_week = int(w.week.max())
    cut = last_week - RECENT_WINDOW + 1
    w = w.assign(window=w.week.ge(cut).map({True: "recent", False: "earlier"}))
    g = w.groupby(["player_id", "window"]).agg(ppg=("pts", "mean"), gp=("game_id", "nunique")).unstack()
    meta = w.sort_values("week").groupby("player_id")[["player_display_name", "position", "team"]].last()
    d = pd.DataFrame({
        "earlier": g[("ppg", "earlier")], "recent": g[("ppg", "recent")],
        "gp_e": g[("gp", "earlier")], "gp_r": g[("gp", "recent")],
    }).join(meta).dropna()
    d = d[(d.gp_e >= MIN_EARLIER_GAMES) & (d.gp_r >= MIN_RECENT_GAMES)
          & ((d.earlier >= MIN_PPG) | (d.recent >= MIN_PPG))]
    d["delta"] = d.recent - d.earlier
    risers = d.nlargest(N_PER_SIDE, "delta")
    fallers = d.nsmallest(N_PER_SIDE, "delta")

    xmax = max(d.loc[risers.index.union(fallers.index), ["earlier", "recent"]].max()) * 1.08
    pw, row, name_w, top = 640, 44, 210, 34
    plot_w = pw - name_w - 70

    def panel(rows: pd.DataFrame, color: str, title: str) -> str:
        h = top + row * len(rows) + 30
        sx = lambda v: name_w + v / xmax * plot_w  # noqa: E731
        s = [f'<svg width="{pw}" height="{h}" font-family=\'{FONT}\'>',
             f'<text x="0" y="20" font-size="20" font-weight="700" fill="{INK}">{title}</text>']
        for t in range(0, int(xmax) + 1, 5):  # recessive gridlines
            s.append(f'<line x1="{sx(t)}" x2="{sx(t)}" y1="{top}" y2="{h - 24}" stroke="{GRID}"/>'
                     f'<text x="{sx(t)}" y="{h - 6}" text-anchor="middle" font-size="12" '
                     f'fill="{INK2}">{t}</text>')
        for i, (_, r) in enumerate(rows.iterrows()):
            y = top + i * row + row / 2
            s.append(f'<text x="0" y="{y - 2}" font-size="15" font-weight="600" fill="{INK}">'
                     f'{html.escape(r.player_display_name)}</text>'
                     f'<text x="0" y="{y + 15}" font-size="12" fill="{INK2}">{r.position} · {r.team}</text>')
            x1, x2 = sx(r.earlier), sx(r.recent)
            s.append(f'<line x1="{x1}" x2="{x2}" y1="{y}" y2="{y}" stroke="{color}" '
                     f'stroke-width="2" stroke-opacity="0.45"/>'
                     f'<circle cx="{x1}" cy="{y}" r="6" fill="#9c9c9c" stroke="{SURFACE}" stroke-width="2"/>'
                     f'<circle cx="{x2}" cy="{y}" r="7" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>')
            sign = "+" if r.delta >= 0 else "−"
            lx = max(x1, x2) + 12
            s.append(f'<text x="{lx}" y="{y + 5}" font-size="13" fill="{INK}">'
                     f'{r.recent:.1f} <tspan fill="{INK2}">({sign}{abs(r.delta):.1f})</tspan></text>')
        s.append("</svg>")
        return "".join(s)

    legend = (f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:20px;">'
              f'<span style="width:12px;height:12px;border-radius:50%;background:#9c9c9c"></span>'
              f"Weeks 1–{cut - 1} avg</span>"
              f'<span style="display:inline-flex;align-items:center;gap:6px;">'
              f'<span style="width:12px;height:12px;border-radius:50%;background:#257de0"></span>'
              f'<span style="width:12px;height:12px;border-radius:50%;background:#ec4647;margin-left:-2px"></span>'
              f"Weeks {cut}–{last_week} avg (label shows change)</span>")
    body = (f"<h1>Who's peaking for the fantasy playoffs</h1>"
            f'<p class="sub">{scoring_label} points per game, last {RECENT_WINDOW} weeks vs. the weeks '
            f"before ({through}). Min. {MIN_RECENT_GAMES} recent games; "
            f"{MIN_PPG:.0f}+ PPG in either span.</p>"
            f'<div style="font-size:14px;color:{INK2};margin-bottom:18px;">{legend}</div>'
            f'<div style="display:flex;gap:40px;">'
            f'{panel(risers, "#257de0", "Heating up")}{panel(fallers, "#ec4647", "Cooling off")}</div>'
            f'<div class="foot"><span>Data: nflverse</span><span><b style="color:{INK}">{HANDLE}</b> · {SEASON} season</span></div>')
    return page("Who's peaking", body, 2 * pw + 40 + 96), risers, fallers


# ---------------------------------------------------------------- shared
TREND_COLOR = "#666666"


def add_trend_line(svg, boxes, xs, ys, sx, sy, x0, x1, label_end="right"):
    """Draw a least-squares trend line across the plot, labeled with its
    correlation, and reserve the label's spot in `boxes` so player labels
    avoid it. Standing preference: every scatter chart gets a trend line."""
    import numpy as np

    slope, intercept = np.polyfit(xs, ys, 1)
    r = float(np.corrcoef(xs, ys)[0, 1])
    m = 0.02 * (x1 - x0)  # trim each end by 2% of the axis, whatever its units
    xa, xb = x0 + m, x1 - m
    ya, yb = intercept + slope * xa, intercept + slope * xb
    svg.append(f'<line x1="{sx(xa):.1f}" y1="{sy(ya):.1f}" x2="{sx(xb):.1f}" y2="{sy(yb):.1f}" '
               f'stroke="{TREND_COLOR}" stroke-width="2" stroke-opacity="0.8"/>')  # solid: the median line is the dashed one
    # label just above one end of the line (whichever end the chart leaves open)
    text = f"Trend (r = {r:+.2f})"
    tw = 7.2 * len(text)
    if label_end == "right":
        lx, ly, anchor = sx(xb) - 4, sy(yb) - 10, "end"
        box = (lx - tw, ly - 13, lx, ly + 4)
    else:
        # the line climbs (or drops) under the label's width: lift the label by that much
        rise = (sy(yb) - sy(ya)) / (sx(xb) - sx(xa)) * (tw + 4)
        lx, ly, anchor = sx(xa) + 4, sy(ya) - 10 + min(0.0, rise), "start"
        box = (lx, ly - 13, lx + tw, ly + 4)
    svg.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-size="13" font-weight="600" '
               f'fill="{TREND_COLOR}" stroke="{SURFACE}" stroke-width="3" paint-order="stroke">{text}</text>')
    boxes.append(box)
    return slope, intercept, r


# ---------------------------------------------------------------- chart 3
QUAD_POSITIONS = ["RB", "WR", "TE"]          # QBs live on a different scale
QUAD_MIN_GAMES = 6
QUAD_MIN_XPPG = 10.0                          # expected PPR points per game floor
# Players confirmed OUT FOR THE SEASON, dropped from the quadrant (a "buy low" call
# on someone who won't play again is wrong). nflverse has no season-ending flag -
# reserve/IR doesn't mean done - so this is hand-kept from news, verified 2026-12-07
# with multiple sources each. Review it whenever a chart is rebuilt.
SEASON_ENDING = {
    "00-0038559": "Michael Wilson - neck fracture, season-ending IR (HC Mike LaFleur)",
    "00-0039075": "Puka Nacua - knee surgery, 4-5 month recovery (HC Sean McVay, ESPN)",
    "00-0033307": "Kendrick Bourne - fractured tibia (ESPN/Schefter)",
    "00-0038117": "Wan'Dale Robinson - ankle, out for season (HC Robert Saleh)",
    "00-0039880": "Malik Washington - torn ACL (HC Jeff Hafley)",
    "00-0041512": "Jadarian Price - torn ACL in practice (HC Mike Macdonald)",
}
LOGO_DIR = RAW / "team_logos"                 # cached, gitignored with the rest of data/raw
LOGO_R = 12                                   # logo coin radius, px


def team_logo_uris() -> dict[str, str]:
    """Team code -> base64 data URI of nflverse's squared team logo.

    Downloaded once into LOGO_DIR. Uses raw.githubusercontent.com directly:
    the github.com/.../raw/... URLs nflreadpy lists redirect through a host
    this environment's network blocks.
    """
    import base64

    import nflreadpy as nfl
    import requests

    LOGO_DIR.mkdir(parents=True, exist_ok=True)
    teams = nfl.load_teams().to_pandas()
    uris = {}
    for r in teams.itertuples():
        path = LOGO_DIR / f"{r.team_abbr}.png"
        if not path.exists():
            url = r.team_logo_squared.replace(
                "https://github.com/nflverse/nflverse-pbp/raw/master/",
                "https://raw.githubusercontent.com/nflverse/nflverse-pbp/master/")
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            path.write_bytes(resp.content)
        uris[r.team_abbr] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    return uris


def place_labels(svg, boxes, items, area) -> int:
    """Label logo coins without overlap. `items` is (x, y, own box index, name),
    already in priority order: each name takes the first free spot around its
    coin, and is skipped if none is free. `boxes` holds everything to avoid
    (captions, other coins, earlier labels). Returns how many were placed."""
    left, top, right, bottom = area

    def free(b):
        return (b[0] > left and b[2] < right and b[1] > top and b[3] < bottom
                and all(b[2] < o[0] or b[0] > o[2] or b[3] < o[1] or b[1] > o[3] for o in boxes))

    def line_clear(px, py, end, own):
        """A leader line must not pass over any other logo or label, or a reader
        could match the name to the wrong player. Sampled along its length."""
        for k in range(1, 21):
            t = k / 20
            qx, qy = px + (end[0] - px) * t, py + (end[1] - py) * t
            if (qx - px) ** 2 + (qy - py) ** 2 <= (LOGO_R + 1) ** 2:
                continue  # still inside its own logo
            for i, o in enumerate(boxes):
                if i != own and o[0] <= qx <= o[2] and o[1] <= qy <= o[3]:
                    return False
        return True

    labeled = 0
    for px, py, own, name in items:
        text = html.escape(name)
        tw = 7.6 * len(name) + 6  # generous width estimate + padding so names never touch
        placed = False
        # First ring: right next to the coin. Outer rings: farther out, joined to the
        # coin by a thin leader line - only used when the first ring is full.
        for o, lead in ((LOGO_R + 3, False), (LOGO_R + 22, True), (LOGO_R + 42, True)):
            options = [(px + o, py + 4, "start", (px + o - 1, py - 9, px + o + tw, py + 7), (px + o - 2, py)),
                       (px - o, py + 4, "end", (px - o - tw, py - 9, px - o + 1, py + 7), (px - o + 2, py)),
                       (px, py - o - 3, "middle", (px - tw / 2, py - o - 15, px + tw / 2, py - o), (px, py - o)),
                       (px, py + o + 12, "middle", (px - tw / 2, py + o, px + tw / 2, py + o + 15), (px, py + o)),
                       (px + o - 4, py - o + 2, "start", (px + o - 5, py - o - 10, px + o - 4 + tw, py - o + 5), (px + o - 5, py - o)),
                       (px - o + 4, py - o + 2, "end", (px - o + 4 - tw, py - o - 10, px - o + 5, py - o + 5), (px - o + 5, py - o)),
                       (px + o - 4, py + o + 8, "start", (px + o - 5, py + o - 4, px + o - 4 + tw, py + o + 11), (px + o - 5, py + o)),
                       (px - o + 4, py + o + 8, "end", (px - o + 4 - tw, py + o - 4, px - o + 5, py + o + 11), (px - o + 5, py + o))]
            for tx, ty, anchor, box, end in options:
                if free(box) and (not lead or line_clear(px, py, end, own)):
                    boxes.append(box)
                    if lead:
                        # leader runs from the coin's edge toward the label
                        dx, dy = end[0] - px, end[1] - py
                        n = (dx * dx + dy * dy) ** 0.5 or 1
                        svg.append(f'<line x1="{px + dx / n * (LOGO_R + 1):.1f}" y1="{py + dy / n * (LOGO_R + 1):.1f}" '
                                   f'x2="{end[0]:.1f}" y2="{end[1]:.1f}" stroke="#9c9c9c" stroke-width="1"/>')
                    svg.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" font-size="12.5" '
                               f'font-weight="600" fill="{INK}" stroke="{SURFACE}" stroke-width="3" '
                               f'paint-order="stroke">{text}</text>')
                    labeled += 1
                    placed = True
                    break
            if placed:
                break
    return labeled


def draw_coins(svg, boxes, points, logos, r=LOGO_R, clip="coin"):
    """Team-logo coins (logo clipped to a circle, hairline ring so light logos
    still read). `points` is (x, y, team). The svg needs a clipPath `clip` of
    radius `r`. Each coin's box is appended to `boxes`; returns the index of
    the first one."""
    first = len(boxes)
    pad = r + 1
    for px, py, team in points:
        svg.append(f'<g transform="translate({px:.1f},{py:.1f})">'
                   f'<image href="{logos[team]}" x="{-r}" y="{-r}" width="{2 * r}" '
                   f'height="{2 * r}" clip-path="url(#{clip})"/>'
                   f'<circle r="{r}" fill="none" stroke="rgba(11,11,11,0.18)" stroke-width="1"/></g>')
        boxes.append((px - pad, py - pad, px + pad, py + pad))
    return first


def usage_quadrant(scoring: str, scoring_label: str):
    d = pd.read_parquet(INSEASON / f"ff_opportunity_{SEASON}.parquet")
    d = d[d.position.isin(QUAD_POSITIONS)].copy()
    d["act"] = d.total_fantasy_points
    d["exp"] = d.total_fantasy_points_exp
    if scoring == "half_ppr":  # source is full PPR: take back half a point per catch
        d["act"] -= 0.5 * d.receptions
        d["exp"] -= 0.5 * d.receptions_exp
    last_week = int(d.week.max())
    # current team = team in the player's most recent game (handles mid-season trades)
    d = d.sort_values("week")
    g = (d.groupby(["player_id", "position"])
          .agg(name=("full_name", "last"), team=("posteam", "last"), gp=("game_id", "nunique"),
               act=("act", "sum"), exp=("exp", "sum"))
          .reset_index())
    # Usage floor: 10 expected PPR ppg; 8 for half-PPR, which knocks about a catch
    # per game off - roughly (not exactly) the same set of players in both versions.
    floor = QUAD_MIN_XPPG if scoring == "ppr" else QUAD_MIN_XPPG - 2.0
    g["xp"] = g.exp / g.gp
    g["poe"] = (g.act - g.exp) / g.gp
    g["ppg"] = g.act / g.gp
    g = g[(g.gp >= QUAD_MIN_GAMES) & (g.xp >= floor)]
    out = g[g.player_id.isin(SEASON_ENDING)]
    if len(out):
        print("usage_quadrant: dropped (out for season):", ", ".join(out.name))
    g = g[~g.player_id.isin(SEASON_ENDING)].reset_index(drop=True)
    split = float(g.xp.median())
    logos = team_logo_uris()

    W, H, L, R, T, B = 1600, 1000, 70, 30, 20, 56
    x0, x1 = int(g.xp.min()) - 1, int(g.xp.max()) + 2
    y0, y1 = int(g.poe.min()) - 1, int(g.poe.max()) + 2
    sx = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)  # noqa: E731
    sy = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)  # noqa: E731

    s = [f'<svg width="{W}" height="{H}" font-family=\'{FONT}\'>',
         f'<defs><clipPath id="coin"><circle cx="0" cy="0" r="{LOGO_R}"/></clipPath></defs>']
    for t in range(x0, x1 + 1, 2):
        s.append(f'<line x1="{sx(t)}" x2="{sx(t)}" y1="{T}" y2="{H - B}" stroke="{GRID}"/>'
                 f'<text x="{sx(t)}" y="{H - B + 22}" text-anchor="middle" font-size="13" fill="{INK2}">{t}</text>')
    for t in range(y0 + (y0 % 2), y1 + 1, 2):  # even ticks, so 0 is always labeled
        lbl = f"+{t}" if t > 0 else ("−" + str(-t) if t < 0 else "0")
        s.append(f'<line x1="{L}" x2="{W - R}" y1="{sy(t)}" y2="{sy(t)}" stroke="{GRID}"/>'
                 f'<text x="{L - 10}" y="{sy(t) + 4}" text-anchor="end" font-size="13" fill="{INK2}">{lbl}</text>')
    s.append(f'<line x1="{L}" x2="{W - R}" y1="{sy(0)}" y2="{sy(0)}" stroke="#c2c2c2" stroke-width="1.5"/>'
             f'<line x1="{sx(split)}" x2="{sx(split)}" y1="{T}" y2="{H - B}" stroke="#c2c2c2" '
             f'stroke-width="1.5" stroke-dasharray="5 4"/>')
    s.append(f'<text x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle" font-size="14" fill="{INK2}">'
             f'Usage → expected {scoring_label} points per game (dashed line = median, {split:.1f})</text>')
    s.append(f'<text transform="translate(16,{(T + H - B) / 2}) rotate(-90)" text-anchor="middle" '
             f'font-size="14" fill="{INK2}">Production → points per game above / below expected</text>')

    corners = [  # (title, blurb, x anchor, y, text-anchor)
        ("Cashing in", "big role, scoring even more", W - R - 14, T + 24, "end"),
        ("Buy low", "big role, points haven't caught up", W - R - 14, H - B - 34, "end"),
        ("Sell high", "scoring ahead of their role", L + 14, T + 24, "start"),
        ("Fading", "small role, not cashing in", L + 14, H - B - 34, "start"),
    ]
    for title, blurb, cx, cy, anchor in corners:
        s.append(f'<text x="{cx}" y="{cy}" text-anchor="{anchor}" font-size="18" font-weight="700" '
                 f'fill="{INK}">{title}</text><text x="{cx}" y="{cy + 19}" text-anchor="{anchor}" '
                 f'font-size="13" fill="{INK2}">{blurb}</text>')
    boxes = [  # keep labels out of the corner captions
        (W - R - 300, T, W - R, T + 50), (W - R - 300, H - B - 54, W - R, H - B),
        (L, T, L + 300, T + 50), (L, H - B - 54, L + 300, H - B),
    ]

    # Trend line (least-squares fit of production on usage), drawn behind the logos.
    # Every scatter chart in this script gets one - see add_trend_line.
    add_trend_line(s, boxes, g.xp, g.poe, sx, sy, x0, x1)

    first_coin = draw_coins(s, boxes, [(sx(r.xp), sy(r.poe), r.team) for r in g.itertuples()], logos)
    coin_index = {r.player_id: first_coin + i for i, r in enumerate(g.itertuples())}
    labeled = place_labels(
        s, boxes, [(sx(r.xp), sy(r.poe), coin_index[r.player_id], r.name)
                   for r in g.sort_values("ppg", ascending=False).itertuples()],
        (L, T, W - R, H - B))
    s.append("</svg>")

    body = (f"<h1>Usage vs. production: who's due, who's lucky</h1>"
            f'<p class="sub">Expected points measure a player\'s role: what their targets and carries '
            f"score on average, given depth and field position. Above zero = scoring more "
            f"than that role usually produces; below = less. The solid line is the trend. RB/WR/TE, {scoring_label}, games through "
            f"Week {last_week}; min. {QUAD_MIN_GAMES} games; players out for the season removed. Names shown highest points per game first, "
            f"where space allows.</p>"
            + "".join(s)
            + f'<div class="foot"><span>Data: nflverse (ffopportunity expected points)</span>'
              f'<span><b style="color:{INK}">{HANDLE}</b> · {SEASON} season</span></div>')
    print(f"usage_quadrant: labeled {labeled} of {len(g)} players")
    return page("Usage vs production", body, W + 96), g


# ---------------------------------------------------------------- chart 4
BF_TEAMS = 12                 # most-split backfields shown
BF_COLORS = ["#257de0", "#f47230", "#00b894"]   # palette slots 1-3: team's top 3 backs
BF_OTHER = "#c2c2c2"
BF_RECENT = 4                 # "last N weeks" share in each legend


def backfield_splits():
    w = pd.read_parquet(INSEASON / f"weekly_stats_{SEASON}.parquet")
    w = w[(w.position == "RB") & (w.season_type == "REG")].copy()
    w["opp"] = w.carries.fillna(0) + w.targets.fillna(0)   # opportunities = carries + targets
    w = w[w.opp > 0]
    last_week = int(w.week.max())
    # team = the team the back played for that week, so traded players split correctly
    season = w.groupby(["team", "player_id", "player_display_name"]).opp.sum().reset_index()
    season["sh"] = season.opp / season.groupby("team").opp.transform("sum")
    lead = season.groupby("team").sh.max().sort_values()
    teams = list(lead.index[:BF_TEAMS])
    recent = w[w.week > last_week - BF_RECENT]
    rec = recent.groupby(["team", "player_id"]).opp.sum()
    rec_tot = recent.groupby("team").opp.sum()

    sched = pd.read_parquet(RAW / "schedules.parquet")
    sched = sched[(sched.season == SEASON) & (sched.game_type == "REG") & (sched.week <= last_week)]
    played = {(t, wk) for r in sched.itertuples() if pd.notna(r.result)
              for t, wk in ((r.home_team, r.week), (r.away_team, r.week))}
    has_game = {(t, wk) for r in sched.itertuples()
                for t, wk in ((r.home_team, r.week), (r.away_team, r.week))}
    logos = team_logo_uris()

    PW, PH, cols = 372, 250, 4
    bx0, bx1, by0, by1 = 34, PW - 8, 92, PH - 26     # bar area inside a panel
    weeks = list(range(1, last_week + 1))
    slot = (bx1 - bx0) / len(weeks)
    bw = slot - 4
    panels = []
    for team in teams:
        backs = season[season.team == team].sort_values("opp", ascending=False)
        top = list(backs.player_id[:3])
        color = {pid: BF_COLORS[i] for i, pid in enumerate(top)}
        s = [f'<svg width="{PW}" height="{PH}" font-family=\'{FONT}\'>',
             f'<defs><clipPath id="c{team}"><circle cx="12" cy="14" r="12"/></clipPath></defs>',
             f'<image href="{logos[team]}" x="0" y="2" width="24" height="24" clip-path="url(#c{team})"/>',
             f'<circle cx="12" cy="14" r="12" fill="none" stroke="rgba(11,11,11,0.18)"/>',
             f'<text x="32" y="20" font-size="17" font-weight="700" fill="{INK}">{team}</text>',
             f'<text x="{PW - 8}" y="20" text-anchor="end" font-size="12" fill="{INK2}">'
             f'lead back {lead[team]:.0%} of season</text>']
        # legend: name, season share, last-N share
        for i, pid in enumerate(top):
            r = backs[backs.player_id == pid].iloc[0]
            last = rec.get((team, pid), 0) / rec_tot.get(team, 1) if team in rec_tot else 0
            y = 42 + i * 16
            s.append(f'<rect x="0" y="{y - 9}" width="10" height="10" rx="2" fill="{BF_COLORS[i]}"/>'
                     f'<text x="16" y="{y}" font-size="12.5" font-weight="600" fill="{INK}">'
                     f'{html.escape(r.player_display_name)}</text>'
                     f'<text x="{PW - 8}" y="{y}" text-anchor="end" font-size="12" fill="{INK2}">'
                     f'{r.sh:.0%} season · <tspan font-weight="700" fill="{INK}">{last:.0%}</tspan> '
                     f'last {BF_RECENT}</text>')
        # axis: 0 / 50 / 100%
        for v in (0, 0.5, 1):
            y = by1 - v * (by1 - by0)
            s.append(f'<line x1="{bx0}" x2="{bx1}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>'
                     f'<text x="{bx0 - 5}" y="{y + 4:.1f}" text-anchor="end" font-size="10" '
                     f'fill="{INK2}">{v:.0%}</text>')
        tw = w[w.team == team]
        for wi, wk in enumerate(weeks):
            x = bx0 + wi * slot + 2
            s.append(f'<text x="{x + bw / 2:.1f}" y="{PH - 10}" text-anchor="middle" font-size="10" '
                     f'fill="{INK2}">{wk}</text>')
            wkd = tw[tw.week == wk]
            if wkd.empty:
                note = "BYE" if (team, wk) not in has_game else ("TBD" if (team, wk) not in played else "")
                if note:
                    s.append(f'<text x="{x + bw / 2:.1f}" y="{(by0 + by1) / 2:.1f}" text-anchor="middle" '
                             f'font-size="9" fill="{INK2}" transform="rotate(-90 {x + bw / 2:.1f} '
                             f'{(by0 + by1) / 2:.1f})">{note}</text>')
                continue
            tot = wkd.opp.sum()
            parts = [(color[p], wkd[wkd.player_id == p].opp.sum()) for p in top]
            parts.append((BF_OTHER, wkd[~wkd.player_id.isin(top)].opp.sum()))
            y = by1
            for c, v in parts:   # stack from the baseline up, 2px surface gap between segments
                if v <= 0:
                    continue
                h = v / tot * (by1 - by0)
                s.append(f'<rect x="{x:.1f}" y="{y - h + 1:.1f}" width="{bw:.1f}" height="{max(h - 2, 0.5):.1f}" '
                         f'rx="2" fill="{c}"/>')
                y -= h
        s.append("</svg>")
        panels.append("".join(s))

    grid = (f'<div style="display:grid;grid-template-columns:repeat({cols},{PW}px);'
            f'column-gap:36px;row-gap:28px;">'
            + "".join(f"<div>{p}</div>" for p in panels) + "</div>")
    body = (f"<h1>Backfield committees: who's getting the work</h1>"
            f'<p class="sub">Each bar is one week: the share of the team\'s running back opportunities '
            f"(carries + targets) each back got. The {BF_TEAMS} most split backfields, ranked by how "
            f"little their lead back gets. Bold % = share over the last {BF_RECENT} weeks. "
            f'<span style="color:{BF_OTHER}">■</span> Other backs. Games through Week {last_week}.</p>'
            + grid
            + f'<div class="foot"><span>Data: nflverse</span>'
              f'<span><b style="color:{INK}">{HANDLE}</b> · {SEASON} season</span></div>')
    return page("Backfield committees", body, cols * PW + (cols - 1) * 36 + 96)


# ---------------------------------------------------------------- chart 5
RK_POSITIONS = ["RB", "WR", "TE"]   # rookie QBs score on a different scale
RK_MIN_GAMES = 4
RK_BAND = "#257de0"                 # palette slot 1: the historical range
RK_WINDOW = 0.45                    # +/- this much log(pick) per band point (about +/-57%)
RK_MIN_SAMPLE = 25                  # widen the window until it holds this many past rookies


def rookie_scorecard(scoring: str, scoring_label: str):
    """2026 rookies' points per game vs. where they were drafted, over the range
    rookies drafted at that spot scored from 2010-2025."""
    import numpy as np

    def ppg_table(w):
        w = w[w.season_type == "REG"].copy()
        w["pts"] = w.fantasy_points_ppr if scoring == "ppr" else (w.fantasy_points + w.fantasy_points_ppr) / 2
        return (w.sort_values("week")
                 .groupby(["player_id", "season"])
                 .agg(gp=("week", "nunique"), pts=("pts", "sum"),
                      name=("player_display_name", "last"), cur_team=("team", "last"))
                 .reset_index())

    picks = pd.read_parquet(RAW / "draft_picks.parquet")
    picks = picks[picks.position.isin(RK_POSITIONS)]

    # history: each player's rookie season (the season they were drafted)
    hist = picks[picks.season < SEASON].merge(
        ppg_table(pd.read_parquet(RAW / "weekly_stats.parquet")),
        left_on=["gsis_id", "season"], right_on=["player_id", "season"])
    hist = hist[hist.gp >= RK_MIN_GAMES]
    hist["ppg"] = hist.pts / hist.gp
    hist["lp"] = np.log(hist.pick)

    w26 = pd.read_parquet(INSEASON / f"weekly_stats_{SEASON}.parquet")
    last_week = int(w26[w26.season_type == "REG"].week.max())
    cls = picks[picks.season == SEASON].merge(
        ppg_table(w26), left_on=["gsis_id", "season"], right_on=["player_id", "season"])
    cls = cls[cls.gp >= RK_MIN_GAMES]
    out = cls[cls.player_id.isin(SEASON_ENDING)]
    if len(out):
        print("rookie_scorecard: dropped (out for season):", ", ".join(out.name))
    cls = cls[~cls.player_id.isin(SEASON_ENDING)].reset_index(drop=True)
    cls["ppg"] = cls.pts / cls.gp
    cls["lp"] = np.log(cls.pick)

    def nearby(lp):
        """Past rookies drafted near this log(pick). Few RB/WR/TE go in the top
        handful of picks, so the window widens there until it has enough of them."""
        win = RK_WINDOW
        while True:
            v = hist.ppg[(hist.lp - lp).abs() <= win]
            if len(v) >= RK_MIN_SAMPLE:
                return v
            win += 0.05

    # band: percentiles of historical rookie ppg within a sliding window on log(pick)
    band = np.array([[gpt, *np.percentile(nearby(gpt), [10, 25, 50, 75, 90])]
                     for gpt in np.linspace(0, np.log(257), 60)])
    # light smoothing (5-point moving average, edges padded) so small samples don't make it jagged
    padded = np.pad(band[:, 1:], ((2, 2), (0, 0)), mode="edge")
    band[:, 1:] = np.stack([np.convolve(padded[:, j], np.ones(5) / 5, mode="valid")
                            for j in range(5)], axis=1)
    # where each 2026 rookie sits in that history (share of past rookies near his slot he's outscoring)
    cls["pctile"] = [100 * (nearby(r.lp) < r.ppg).mean() for r in cls.itertuples()]

    W, H, L, R, T, B = 1600, 900, 70, 30, 20, 56
    x0, x1 = -0.12, np.log(257) + 0.12
    y0 = min(0, int(np.floor(cls.ppg.min())))
    y1 = int(max(cls.ppg.max(), band[:, 5].max())) + 2
    sx = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)  # noqa: E731
    sy = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)  # noqa: E731

    s = [f'<svg width="{W}" height="{H}" font-family=\'{FONT}\'>',
         f'<defs><clipPath id="coin"><circle cx="0" cy="0" r="{LOGO_R}"/></clipPath></defs>']
    for t in range(y0, y1 + 1, 2):
        s.append(f'<line x1="{L}" x2="{W - R}" y1="{sy(t)}" y2="{sy(t)}" stroke="{GRID}"/>'
                 f'<text x="{L - 10}" y="{sy(t) + 4}" text-anchor="end" font-size="13" fill="{INK2}">{t}</text>')
    for pk in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
        s.append(f'<line x1="{sx(np.log(pk))}" x2="{sx(np.log(pk))}" y1="{T}" y2="{H - B}" stroke="{GRID}"/>'
                 f'<text x="{sx(np.log(pk))}" y="{H - B + 22}" text-anchor="middle" font-size="13" '
                 f'fill="{INK2}">#{pk}</text>')
    s.append(f'<text x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle" font-size="14" fill="{INK2}">'
             f'Overall draft pick (log scale: each step doubles)</text>')
    s.append(f'<text transform="translate(16,{(T + H - B) / 2}) rotate(-90)" text-anchor="middle" '
             f'font-size="14" fill="{INK2}">{scoring_label} points per game</text>')

    def area(lo, hi):
        top = " ".join(f"{sx(r[0]):.1f},{sy(r[hi]):.1f}" for r in band)
        bot = " ".join(f"{sx(r[0]):.1f},{sy(r[lo]):.1f}" for r in band[::-1])
        return f"{top} {bot}"
    s.append(f'<polygon points="{area(1, 5)}" fill="{RK_BAND}" fill-opacity="0.10"/>'
             f'<polygon points="{area(2, 4)}" fill="{RK_BAND}" fill-opacity="0.20"/>'
             f'<polyline points="{" ".join(f"{sx(r[0]):.1f},{sy(r[3]):.1f}" for r in band)}" '
             f'fill="none" stroke="{RK_BAND}" stroke-width="2"/>')

    # legend for the band, top right
    lx, ly = W - R - 330, T + 18
    s.append(f'<rect x="{lx}" y="{ly - 11}" width="22" height="14" fill="{RK_BAND}" fill-opacity="0.10"/>'
             f'<text x="{lx + 30}" y="{ly}" font-size="13" fill="{INK}">Middle 80% of past rookies at that pick</text>'
             f'<rect x="{lx}" y="{ly + 11}" width="22" height="14" fill="{RK_BAND}" fill-opacity="0.30"/>'
             f'<text x="{lx + 30}" y="{ly + 22}" font-size="13" fill="{INK}">Middle 50%</text>'
             f'<line x1="{lx}" x2="{lx + 22}" y1="{ly + 40}" y2="{ly + 40}" stroke="{RK_BAND}" stroke-width="2"/>'
             f'<text x="{lx + 30}" y="{ly + 44}" font-size="13" fill="{INK}">Median, 2010–2025</text>')
    boxes = [(lx - 6, ly - 16, W - R, ly + 50)]

    add_trend_line(s, boxes, cls.lp, cls.ppg, sx, sy, x0, x1, label_end="left")

    logos = team_logo_uris()
    first = draw_coins(s, boxes, [(sx(r.lp), sy(r.ppg), r.cur_team) for r in cls.itertuples()], logos)
    labeled = place_labels(
        s, boxes, [(sx(r.lp), sy(r.ppg), first + i, r.name)
                   for i, r in sorted(enumerate(cls.itertuples()), key=lambda t: -t[1].ppg)],
        (L, T, W - R, H - B))
    s.append("</svg>")

    above = cls[cls.pctile >= 75].sort_values("pctile", ascending=False)
    body = (f"<h1>Rookie report card: who's beating their draft slot</h1>"
            f'<p class="sub">Each logo is a {SEASON} rookie, placed by draft pick and {scoring_label} points '
            f"per game. The blue band is how rookies drafted around that pick scored in their first "
            f"season, 2010–2025; above the band = outplaying the slot. The gray line is the trend "
            f"for this class. RB/WR/TE, games through Week {last_week}, min. {RK_MIN_GAMES} games; "
            f"players out for the season removed. Names shown highest points per game first, where space allows.</p>"
            + "".join(s)
            + f'<div class="foot"><span>Data: nflverse</span>'
              f'<span><b style="color:{INK}">{HANDLE}</b> · {SEASON} season</span></div>')
    print(f"rookie_scorecard: labeled {labeled} of {len(cls)} rookies; "
          f"{len(hist)} historical rookie seasons")
    print(above[["pick", "name", "position", "cur_team", "gp", "ppg", "pctile"]].round(1).to_string())
    return page("Rookie report card", body, W + 96)


# ---------------------------------------------------------------- chart 6
BB_TOP = 15                  # players per position panel (highest points per game)
BB_MIN_GAMES = 6
BB_BOOM_RANK = 12            # top-12 at the position that week = a "1" week (QB1/RB1/WR1/TE1)
BB_BUST_RANK = {"QB": 24, "TE": 24, "RB": 36, "WR": 36}   # outside this = no usable week
BB_BOOM, BB_BUST, BB_MID = "#257de0", "#f47230", "#c2c2c2"


def boom_bust(w: pd.DataFrame, scoring_label: str, through: str):
    """Every game for the top scorers at each position, as dots on one row per
    player; colored by where that game ranked at the position that week."""
    w = w.copy()
    # weekly positional rank among everyone who played that week
    w["wk_rank"] = w.groupby(["week", "position"]).pts.rank(ascending=False, method="min")
    g = (w.sort_values("week").groupby(["player_id", "position"])
          .agg(name=("player_display_name", "last"), team=("team", "last"),
               gp=("week", "nunique"), ppg=("pts", "mean"))
          .reset_index())
    g = g[(g.gp >= BB_MIN_GAMES) & ~g.player_id.isin(SEASON_ENDING)]

    PW, ROW, NAME, STATS, TOPAX = 760, 34, 190, 110, 30
    panels = []
    summary = []
    for pos in POSITIONS:
        top = g[g.position == pos].nlargest(BB_TOP, "ppg").reset_index(drop=True)
        games = w[w.player_id.isin(top.player_id)]
        xmax = int(games.pts.max() // 10 + 1) * 10
        plot_w = PW - NAME - STATS - 24   # gap so the last tick label clears the Boom header
        sx = lambda v: NAME + max(v, 0) / xmax * plot_w  # noqa: E731  (negative games drawn at 0)
        H = TOPAX + ROW * len(top) + 8
        s = [f'<svg width="{PW}" height="{H}" font-family=\'{FONT}\'>']
        s.append(f'<text x="0" y="16" font-size="20" font-weight="700" fill="{INK}">{pos}</text>'
                 f'<text x="{PW - STATS + 30}" y="16" text-anchor="middle" font-size="12" font-weight="600" fill="{INK2}">Boom</text>'
                 f'<text x="{PW - 30}" y="16" text-anchor="middle" font-size="12" font-weight="600" fill="{INK2}">Bust</text>')
        for t in range(0, xmax + 1, 10):
            s.append(f'<line x1="{sx(t)}" x2="{sx(t)}" y1="{TOPAX - 6}" y2="{H - 8}" stroke="{GRID}"/>'
                     f'<text x="{sx(t)}" y="{TOPAX - 10}" text-anchor="middle" font-size="11" fill="{INK2}">{t}</text>')
        for i, r in enumerate(top.itertuples()):
            cy = TOPAX + ROW * i + ROW / 2
            pg = games[games.player_id == r.player_id]
            q1, med, q3 = pg.pts.quantile([0.25, 0.5, 0.75])
            boom = (pg.wk_rank <= BB_BOOM_RANK).mean()
            bust = (pg.wk_rank > BB_BUST_RANK[pos]).mean()
            summary.append((pos, r.name, r.gp, r.ppg, boom, bust))
            if i % 2 == 0:
                s.append(f'<rect x="0" y="{cy - ROW / 2}" width="{PW}" height="{ROW}" fill="#f7f7f7"/>')
            s.append(f'<text x="0" y="{cy + 5}" font-size="14" font-weight="600" fill="{INK}">{html.escape(r.name)}'
                     f'<tspan font-weight="400" fill="{INK2}" font-size="12"> {r.team}</tspan></text>')
            s.append(f'<rect x="{sx(q1):.1f}" y="{cy - 7}" width="{sx(q3) - sx(q1):.1f}" height="14" rx="7" '
                     f'fill="#e3e3e3"/>')
            for gm in pg.itertuples():
                c = BB_BOOM if gm.wk_rank <= BB_BOOM_RANK else (BB_BUST if gm.wk_rank > BB_BUST_RANK[pos] else BB_MID)
                s.append(f'<circle cx="{sx(gm.pts):.1f}" cy="{cy}" r="5" fill="{c}" fill-opacity="0.9" '
                         f'stroke="{SURFACE}" stroke-width="1"/>')
            s.append(f'<line x1="{sx(med):.1f}" x2="{sx(med):.1f}" y1="{cy - 10}" y2="{cy + 10}" '
                     f'stroke="{INK}" stroke-width="2.5"/>')
            s.append(f'<text x="{PW - STATS + 30}" y="{cy + 5}" text-anchor="middle" font-size="14" '
                     f'font-weight="600" fill="{INK}">{boom:.0%}</text>'
                     f'<text x="{PW - 30}" y="{cy + 5}" text-anchor="middle" font-size="14" '
                     f'font-weight="600" fill="{INK}">{bust:.0%}</text>')
        s.append("</svg>")
        panels.append("".join(s))

    def dot(c):
        return f'<svg width="12" height="12" style="vertical-align:-1px"><circle cx="6" cy="6" r="5" fill="{c}"/></svg>'
    legend = (f'<div style="font-size:14px;color:{INK};margin:0 0 18px;display:flex;gap:22px;align-items:center">'
              f'<span>{dot(BB_BOOM)} Boom: top-12 at the position that week</span>'
              f'<span>{dot(BB_BUST)} Bust: outside the top 24 (QB/TE) or top 36 (RB/WR)</span>'
              f'<span>{dot(BB_MID)} In between</span>'
              f'<span><svg width="14" height="14" style="vertical-align:-2px"><line x1="7" x2="7" y1="0" y2="14" stroke="{INK}" stroke-width="2.5"/></svg>'
              f' Median game · shaded = middle 50% of games</span></div>')
    grid = (f'<div style="display:grid;grid-template-columns:{PW}px {PW}px;gap:28px 56px">'
            + "".join(panels) + "</div>")
    body = (f"<h1>Boom or bust: every game, top scorers at each position</h1>"
            f'<p class="sub">Each dot is one game, by {scoring_label} points. Top {BB_TOP} per position by '
            f"points per game, min. {BB_MIN_GAMES} games, {through}; players out for the season removed. "
            f"Boom/Bust columns = share of their games in each group.</p>"
            + legend + grid
            + f'<div class="foot"><span>Data: nflverse</span>'
              f'<span><b style="color:{INK}">{HANDLE}</b> · {SEASON} season</span></div>')
    return page("Boom or bust", body, 2 * PW + 56 + 96), pd.DataFrame(
        summary, columns=["pos", "name", "gp", "ppg", "boom", "bust"])


# ---------------------------------------------------------------- chart 7
TIER_LOGO_R = 24


def load_pbp() -> pd.DataFrame:
    """2026 regular-season plays that count for efficiency: dropbacks (passes,
    sacks, scrambles) and designed runs, the standard nflfastR definition.
    Kneels/spikes and two-point tries are left out."""
    d = pd.read_parquet(INSEASON / f"pbp_charts_{SEASON}.parquet")
    d = d[(d.season_type == "REG") & ((d["pass"] == 1) | (d.rush == 1))
          & d.epa.notna() & d.posteam.notna() & (d.two_point_attempt != 1)
          & (d.qb_kneel != 1) & (d.qb_spike != 1)]
    return d


def team_tiers():
    """Offensive EPA/play vs. defensive EPA/play allowed, every team."""
    d = load_pbp()
    last_week = int(d.week.max())
    off = d.groupby("posteam").epa.mean().rename("off")
    dfn = d.groupby("defteam").epa.mean().rename("def")
    t = pd.concat([off, dfn], axis=1).reset_index(names="team")
    logos = team_logo_uris()

    W, H, L, R, T, B = 1400, 1100, 80, 30, 20, 60
    pad = 0.03
    x0, x1 = t.off.min() - pad, t.off.max() + pad
    ylo, yhi = t["def"].min() - pad, t["def"].max() + pad
    sx = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)  # noqa: E731
    sy = lambda v: T + (v - ylo) / (yhi - ylo) * (H - T - B)  # noqa: E731  (flipped: fewer allowed = higher)

    s = [f'<svg width="{W}" height="{H}" font-family=\'{FONT}\'>',
         f'<defs><clipPath id="coinbig"><circle cx="0" cy="0" r="{TIER_LOGO_R}"/></clipPath>'
         f'<clipPath id="plot"><rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}"/></clipPath></defs>']
    step = 0.05
    for k in range(int(x0 / step) - 1, int(x1 / step) + 2):
        v = k * step
        if x0 <= v <= x1:
            s.append(f'<line x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H - B}" stroke="{GRID}"/>'
                     f'<text x="{sx(v):.1f}" y="{H - B + 22}" text-anchor="middle" font-size="13" fill="{INK2}">{v:+.2f}</text>')
    for k in range(int(ylo / step) - 1, int(yhi / step) + 2):
        v = k * step
        if ylo <= v <= yhi:
            s.append(f'<line x1="{L}" x2="{W - R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="{GRID}"/>'
                     f'<text x="{L - 10}" y="{sy(v) + 4:.1f}" text-anchor="end" font-size="13" fill="{INK2}">{v:+.2f}</text>')

    # Tier lines: equal net EPA (offense minus defense allowed), every 0.1.
    s.append('<g clip-path="url(#plot)">')
    for net in [x / 10 for x in range(-4, 5)]:
        # off - def = net  ->  def = off - net
        s.append(f'<line x1="{sx(x0):.1f}" y1="{sy(x0 - net):.1f}" x2="{sx(x1):.1f}" y2="{sy(x1 - net):.1f}" '
                 f'stroke="#c2c2c2" stroke-width="1" stroke-dasharray="2 5"/>')
    s.append("</g>")
    # league averages
    mo, md = d.epa.mean(), d.epa.mean()
    s.append(f'<line x1="{sx(mo):.1f}" x2="{sx(mo):.1f}" y1="{T}" y2="{H - B}" stroke="#9c9c9c" stroke-width="1.5" stroke-dasharray="6 4"/>'
             f'<line x1="{L}" x2="{W - R}" y1="{sy(md):.1f}" y2="{sy(md):.1f}" stroke="#9c9c9c" stroke-width="1.5" stroke-dasharray="6 4"/>')

    corners = [("Good offense, good defense", W - R - 14, T + 26, "end"),
               ("Bad offense, good defense", L + 14, T + 26, "start"),
               ("Good offense, bad defense", W - R - 14, H - B - 16, "end"),
               ("Bad offense, bad defense", L + 14, H - B - 16, "start")]
    for text, cx, cy, anchor in corners:
        s.append(f'<text x="{cx}" y="{cy}" text-anchor="{anchor}" font-size="17" font-weight="700" fill="{INK}" '
                 f'stroke="{SURFACE}" stroke-width="4" paint-order="stroke">{text}</text>')
    s.append(f'<text x="{(L + W - R) / 2}" y="{H - 12}" text-anchor="middle" font-size="14" fill="{INK2}">'
             f'Offense → EPA per play (better to the right)</text>'
             f'<text transform="translate(18,{(T + H - B) / 2}) rotate(-90)" text-anchor="middle" font-size="14" '
             f'fill="{INK2}">Defense → EPA per play allowed (better toward the top)</text>')

    boxes = []
    # Fit on defense QUALITY (EPA allowed, sign flipped) so the label's r matches
    # the direction the line visibly slopes on this flipped axis.
    add_trend_line(s, boxes, t.off, -t["def"], sx, lambda v: sy(-v), x0, x1, label_end="left")
    draw_coins(s, boxes, [(sx(r.off), sy(r["def"]), r.team) for _, r in t.iterrows()],
               logos, r=TIER_LOGO_R, clip="coinbig")
    s.append("</svg>")

    t["net"] = t.off - t["def"]
    print("team_tiers (best net first):")
    print(t.sort_values("net", ascending=False).round(3).to_string(index=False))
    body = (f"<h1>NFL team tiers: offense vs. defense</h1>"
            f'<p class="sub">Expected points added (EPA) per play: how much each play moved a team\'s '
            f"expected score, on passes, sacks, scrambles and runs. Dashed lines = league average; dotted "
            f"diagonals = equal net EPA (teams on the same diagonal are equally good overall, upper right "
            f"is best). Solid line = trend. Regular season through Week {last_week}.</p>"
            + "".join(s)
            + f'<div class="foot"><span>Data: nflverse (nflfastR play-by-play)</span>'
              f'<span><b style="color:{INK}">{HANDLE}</b> · {SEASON} season</span></div>')
    return page("Team tiers", body, W + 96)


# ---------------------------------------------------------------- chart 8
TE_MIN_GAMES = 6
TE_MIN_SNAP_SHARE = 0.30


def te_snaps_targets():
    """TE snap share vs. targets per snap. A stand-in for route share vs.
    targets per route run (TPRR): route counts come from nflverse's
    participation data, which stops at 2025 (no 2026 file is published), so
    2026 can only use snaps - which also count snaps spent blocking."""
    snaps = pd.read_parquet(INSEASON / f"snap_share_{SEASON}.parquet")
    snaps = snaps[(snaps.game_type == "REG") & (snaps.position == "TE") & (snaps.offense_snaps > 0)].copy()
    snaps["team_snaps"] = snaps.offense_snaps / snaps.offense_pct
    w = pd.read_parquet(INSEASON / f"weekly_stats_{SEASON}.parquet")
    w = w[w.season_type == "REG"][["player_id", "week", "player_display_name", "targets"]]
    d = snaps.merge(w, on=["player_id", "week"], how="left")
    d["targets"] = d.targets.fillna(0)  # on the field, no stat line = no targets
    last_week = int(d.week.max())
    d = d.sort_values("week")
    g = (d.groupby("player_id")
          .agg(team=("team", "last"), gp=("week", "nunique"), snaps=("offense_snaps", "sum"),
               team_snaps=("team_snaps", "sum"), tgt=("targets", "sum"))
          .reset_index())
    names = w.sort_values("week").groupby("player_id").player_display_name.last()
    g["name"] = g.player_id.map(names)
    g["share"] = g.snaps / g.team_snaps
    g["tps"] = g.tgt / g.snaps
    g = g[(g.gp >= TE_MIN_GAMES) & (g.share >= TE_MIN_SNAP_SHARE) & g.name.notna()]
    out = g[g.player_id.isin(SEASON_ENDING)]
    if len(out):
        print("te_snaps_targets: dropped (out for season):", ", ".join(out.name))
    g = g[~g.player_id.isin(SEASON_ENDING)].reset_index(drop=True)
    sx_split, sy_split = float(g.share.median()), float(g.tps.median())
    logos = team_logo_uris()

    W, H, L, R, T, B = 1600, 1000, 80, 30, 20, 56
    x0, x1 = 0.25, 1.0
    y0, y1 = 0.0, round(float(g.tps.max()) + 0.03, 2)
    sx = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)  # noqa: E731
    sy = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)  # noqa: E731

    s = [f'<svg width="{W}" height="{H}" font-family=\'{FONT}\'>',
         f'<defs><clipPath id="coin"><circle cx="0" cy="0" r="{LOGO_R}"/></clipPath></defs>']
    for k in range(5, 21):
        t = k * 0.05
        s.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{T}" y2="{H - B}" stroke="{GRID}"/>'
                 f'<text x="{sx(t):.1f}" y="{H - B + 22}" text-anchor="middle" font-size="13" fill="{INK2}">{t:.0%}</text>')
    t = 0.0
    while t <= y1 + 1e-9:
        s.append(f'<line x1="{L}" x2="{W - R}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="{GRID}"/>'
                 f'<text x="{L - 10}" y="{sy(t) + 4:.1f}" text-anchor="end" font-size="13" fill="{INK2}">{t:.2f}</text>')
        t = round(t + 0.04, 2)
    s.append(f'<line x1="{sx(sx_split):.1f}" x2="{sx(sx_split):.1f}" y1="{T}" y2="{H - B}" stroke="#c2c2c2" '
             f'stroke-width="1.5" stroke-dasharray="5 4"/>'
             f'<line x1="{L}" x2="{W - R}" y1="{sy(sy_split):.1f}" y2="{sy(sy_split):.1f}" stroke="#c2c2c2" '
             f'stroke-width="1.5" stroke-dasharray="5 4"/>')
    s.append(f'<text x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle" font-size="14" fill="{INK2}">'
             f'Role → share of team offensive snaps played (dashed = median, {sx_split:.0%})</text>'
             f'<text transform="translate(16,{(T + H - B) / 2}) rotate(-90)" text-anchor="middle" font-size="14" '
             f'fill="{INK2}">Involvement → targets per snap (dashed = median, {sy_split:.3f})</text>')
    corners = [
        ("Every-down weapons", "on the field a lot, and targeted", W - R - 14, T + 24, "end"),
        ("Breakout watch", "few snaps, but earns looks when out there", L + 14, T + 24, "start"),
        ("On the field, not the ball", "lots of snaps, few targets (often blocking)", W - R - 14, H - B - 34, "end"),
        ("Part-time, few looks", "backups and blocking specialists", L + 14, H - B - 34, "start"),
    ]
    for title, blurb, cx, cy, anchor in corners:
        s.append(f'<text x="{cx}" y="{cy}" text-anchor="{anchor}" font-size="18" font-weight="700" '
                 f'fill="{INK}">{title}</text><text x="{cx}" y="{cy + 19}" text-anchor="{anchor}" '
                 f'font-size="13" fill="{INK2}">{blurb}</text>')
    boxes = [(W - R - 330, T, W - R, T + 50), (L, T, L + 330, T + 50),
             (W - R - 330, H - B - 54, W - R, H - B), (L, H - B - 54, L + 330, H - B)]
    add_trend_line(s, boxes, g.share, g.tps, sx, sy, x0, x1)
    first = draw_coins(s, boxes, [(sx(r.share), sy(r.tps), r.team) for r in g.itertuples()], logos)
    labeled = place_labels(
        s, boxes, [(sx(r.share), sy(r.tps), first + i, r.name)
                   for i, r in sorted(enumerate(g.itertuples()), key=lambda t: -t[1].tgt)],
        (L, T, W - R, H - B))
    s.append("</svg>")

    print(f"te_snaps_targets: labeled {labeled} of {len(g)} TEs")
    print(g.sort_values("tps", ascending=False)[["name", "team", "gp", "share", "tps", "tgt"]].round(3).head(12).to_string(index=False))
    body = (f"<h1>Tight ends: how much they play vs. how often they're targeted</h1>"
            f'<p class="sub">Snap share = share of their team\'s offensive snaps played; targets per snap = '
            f"how often they get the ball when on the field. Snaps include blocking snaps (free 2026 data "
            f"has no routes-run counts), so a high snap share with few targets often means a blocker. "
            f"Solid line = trend. Games through Week {last_week}; min. {TE_MIN_GAMES} games and "
            f"{TE_MIN_SNAP_SHARE:.0%} snap share; players out for the season removed. Names shown most targets first, "
            f"where space allows.</p>"
            + "".join(s)
            + f'<div class="foot"><span>Data: nflverse (snap counts via Pro Football Reference)</span>'
              f'<span><b style="color:{INK}">{HANDLE}</b> · {SEASON} season</span></div>')
    return page("TE snaps vs targets", body, W + 96)


# ---------------------------------------------------------------- chart 9
QB_MIN_DROPBACKS = 150


def qb_epa_cpoe():
    """QB EPA per play (dropbacks + their own runs) vs. completion % over expected."""
    d = load_pbp()
    last_week = int(d.week.max())
    # Scrambles and sacks are dropbacks with no passer listed on some rows: credit the QB via rusher.
    d["qb_id"] = d.passer_player_id.where(d.passer_player_id.notna(), d.rusher_player_id.where(d.qb_dropback == 1))
    qbs = set(d.loc[d.qb_dropback == 1, "qb_id"].dropna())
    # their own designed runs count too (sneaks, keepers)
    runs = d[(d.rush == 1) & (d.qb_dropback != 1) & d.rusher_player_id.isin(qbs)].copy()
    runs["qb_id"] = runs.rusher_player_id
    plays = pd.concat([d[(d.qb_dropback == 1) & d.qb_id.notna()], runs])
    g = (plays.sort_values("week").groupby("qb_id")
          .agg(team=("posteam", "last"), plays=("epa", "size"), epa=("epa", "mean"),
               dropbacks=("qb_dropback", "sum"), cpoe=("cpoe", "mean"))
          .reset_index())
    w = pd.read_parquet(INSEASON / f"weekly_stats_{SEASON}.parquet")
    names = w.sort_values("week").groupby("player_id").player_display_name.last()
    g["name"] = g.qb_id.map(names)
    g = g[(g.dropbacks >= QB_MIN_DROPBACKS) & g.name.notna() & g.cpoe.notna()].reset_index(drop=True)
    logos = team_logo_uris()

    W, H, L, R, T, B = 1500, 1000, 80, 30, 20, 56
    x0, x1 = int(g.cpoe.min()) - 1.5, int(g.cpoe.max()) + 1.5
    y0, y1 = round(float(g.epa.min()) - 0.04, 2), round(float(g.epa.max()) + 0.05, 2)
    sx = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)  # noqa: E731
    sy = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)  # noqa: E731

    s = [f'<svg width="{W}" height="{H}" font-family=\'{FONT}\'>',
         f'<defs><clipPath id="coin"><circle cx="0" cy="0" r="{LOGO_R}"/></clipPath></defs>']
    for t in range(int(x0), int(x1) + 1):
        if t % 2 == 0 and x0 <= t <= x1:
            lbl = f"+{t}" if t > 0 else ("−" + str(-t) if t < 0 else "0")
            s.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{T}" y2="{H - B}" stroke="{GRID}"/>'
                     f'<text x="{sx(t):.1f}" y="{H - B + 22}" text-anchor="middle" font-size="13" fill="{INK2}">{lbl}%</text>')
    for k in range(int(y0 * 20) - 1, int(y1 * 20) + 2):
        v = k / 20
        if y0 <= v <= y1:
            s.append(f'<line x1="{L}" x2="{W - R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="{GRID}"/>'
                     f'<text x="{L - 10}" y="{sy(v) + 4:.1f}" text-anchor="end" font-size="13" fill="{INK2}">{v:+.2f}</text>')
    me, mc = (g.epa * g.plays).sum() / g.plays.sum(), (g.cpoe * g.dropbacks).sum() / g.dropbacks.sum()
    s.append(f'<line x1="{sx(mc):.1f}" x2="{sx(mc):.1f}" y1="{T}" y2="{H - B}" stroke="#c2c2c2" stroke-width="1.5" stroke-dasharray="5 4"/>'
             f'<line x1="{L}" x2="{W - R}" y1="{sy(me):.1f}" y2="{sy(me):.1f}" stroke="#c2c2c2" stroke-width="1.5" stroke-dasharray="5 4"/>')
    s.append(f'<text x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle" font-size="14" fill="{INK2}">'
             f'Accuracy → completion % over expected (CPOE)</text>'
             f'<text transform="translate(16,{(T + H - B) / 2}) rotate(-90)" text-anchor="middle" font-size="14" '
             f'fill="{INK2}">Efficiency → EPA per play (dropbacks + QB runs)</text>')
    corners = [("Accurate and efficient", W - R - 14, T + 24, "end"),
               ("Efficient without accuracy", L + 14, T + 24, "start"),
               ("Accurate, not producing", W - R - 14, H - B - 16, "end"),
               ("Struggling", L + 14, H - B - 16, "start")]
    for text, cx, cy, anchor in corners:
        s.append(f'<text x="{cx}" y="{cy}" text-anchor="{anchor}" font-size="18" font-weight="700" fill="{INK}">{text}</text>')
    boxes = [(W - R - 260, T, W - R, T + 32), (L, T, L + 280, T + 32),
             (W - R - 260, H - B - 36, W - R, H - B), (L, H - B - 36, L + 160, H - B)]
    add_trend_line(s, boxes, g.cpoe, g.epa, sx, sy, x0, x1)
    first = draw_coins(s, boxes, [(sx(r.cpoe), sy(r.epa), r.team) for r in g.itertuples()], logos)
    labeled = place_labels(
        s, boxes, [(sx(r.cpoe), sy(r.epa), first + i, r.name)
                   for i, r in sorted(enumerate(g.itertuples()), key=lambda t: -t[1].plays)],
        (L, T, W - R, H - B))
    s.append("</svg>")

    print(f"qb_epa_cpoe: labeled {labeled} of {len(g)} QBs")
    print(g.sort_values("epa", ascending=False)[["name", "team", "dropbacks", "epa", "cpoe"]].round(3).to_string(index=False))
    body = (f"<h1>Quarterbacks: efficiency vs. accuracy</h1>"
            f'<p class="sub">EPA per play = expected points added on every dropback (passes, sacks, scrambles) '
            f"and the QB's own runs. CPOE = how much more often he completes passes than expected, given how "
            f"hard the throws were. Dashed lines = league average among these QBs; solid line = trend. "
            f"Regular season through Week {last_week}; min. {QB_MIN_DROPBACKS} dropbacks.</p>"
            + "".join(s)
            + f'<div class="foot"><span>Data: nflverse (nflfastR play-by-play)</span>'
              f'<span><b style="color:{INK}">{HANDLE}</b> · {SEASON} season</span></div>')
    return page("QB EPA vs CPOE", body, W + 96)


# ---------------------------------------------------------------- chart 10
PROE_RECENT = 4                     # "last N weeks" dot
PROE_PASS, PROE_RUN = "#257de0", "#f47230"   # two categories (pass-lean / run-lean), not good vs bad


def neutral_proe():
    """Pass rate over expected in neutral situations, every team: season bar +
    last-4-weeks dot. Neutral = win probability 20-80%, downs 1-3, more than
    two minutes left in the half (the usual nflfastR definition)."""
    d = load_pbp()
    d = d[d.xpass.notna() & d.wp.between(0.2, 0.8) & d.down.isin([1, 2, 3])
          & (d.half_seconds_remaining > 120)].copy()
    last_week = int(d.week.max())
    recent = d.week > last_week - PROE_RECENT
    d["is_pass"] = (d["pass"] == 1).astype(float)
    season = d.groupby("posteam").agg(proe=("pass_oe", "mean"), rate=("is_pass", "mean"), n=("epa", "size"))
    rec = d[recent].groupby("posteam").pass_oe.mean().rename("recent")
    t = season.join(rec).reset_index(names="team").sort_values("proe", ascending=False).reset_index(drop=True)
    logos = team_logo_uris()

    W, ROW, T, NAMEW = 1300, 30, 46, 120
    H = T + ROW * len(t) + 40
    lo = min(t.proe.min(), t.recent.min()) - 2
    hi = max(t.proe.max(), t.recent.max()) + 2
    PL, PR = NAMEW + 20, W - 290
    COLS = [(W - 250, "Season"), (W - 160, f"Last {PROE_RECENT} wks"), (W - 60, "Neutral pass rate")]
    sx = lambda v: PL + (v - lo) / (hi - lo) * (PR - PL)  # noqa: E731
    s = [f'<svg width="{W}" height="{H}" font-family=\'{FONT}\'>',
         f'<defs><clipPath id="coin"><circle cx="0" cy="0" r="11"/></clipPath></defs>']
    step = 2 if hi - lo < 24 else 4
    for v in range(int(lo) // step * step, int(hi) + 1, step):
        if lo <= v <= hi:
            lbl = f"+{v}%" if v > 0 else ("−" + str(-v) + "%" if v < 0 else "0")
            s.append(f'<line x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T - 8}" y2="{H - 34}" stroke="{GRID}"/>'
                     f'<text x="{sx(v):.1f}" y="{T - 14}" text-anchor="middle" font-size="12" fill="{INK2}">{lbl}</text>')
    for cx, head in COLS:
        s.append(f'<text x="{cx}" y="{T - 14}" text-anchor="middle" font-size="12" font-weight="600" fill="{INK2}">{head}</text>')
    for i, r in t.iterrows():
        cy = T + ROW * i + ROW / 2
        if i % 2 == 0:
            s.append(f'<rect x="0" y="{cy - ROW / 2}" width="{W}" height="{ROW}" fill="#f7f7f7"/>')
        s.append(f'<g transform="translate(14,{cy})"><image href="{logos[r.team]}" x="-11" y="-11" width="22" '
                 f'height="22" clip-path="url(#coin)"/><circle r="11" fill="none" stroke="rgba(11,11,11,0.18)"/></g>'
                 f'<text x="34" y="{cy + 5}" font-size="14" font-weight="600" fill="{INK}">{r.team}</text>')
        x0, x1 = sorted([sx(0), sx(r.proe)])
        c = PROE_PASS if r.proe >= 0 else PROE_RUN
        s.append(f'<rect x="{x0:.1f}" y="{cy - 9}" width="{max(x1 - x0, 1):.1f}" height="18" rx="3" fill="{c}"/>')
        if pd.notna(r.recent):
            s.append(f'<circle cx="{sx(r.recent):.1f}" cy="{cy}" r="5.5" fill="{SURFACE}" stroke="{INK}" stroke-width="2"/>')
        rec_txt = f"{r.recent:+.1f}" if pd.notna(r.recent) else "–"
        for (cx, _), txt, wgt, col in zip(COLS, [f"{r.proe:+.1f}", rec_txt, f"{r.rate:.0%}"],
                                          ["700", "400", "400"], [INK, INK, INK2]):
            s.append(f'<text x="{cx}" y="{cy + 5}" text-anchor="middle" font-size="13.5" font-weight="{wgt}" fill="{col}">{txt}</text>')
    s.append(f'<line x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{T - 8}" y2="{H - 34}" stroke="#9c9c9c" stroke-width="1.5"/>')
    s.append(f'<text x="{sx(0) + 8:.1f}" y="{H - 14}" font-size="13" font-weight="600" fill="{PROE_PASS}">Passes more than expected →</text>'
             f'<text x="{sx(0) - 8:.1f}" y="{H - 14}" text-anchor="end" font-size="13" font-weight="600" fill="#c4561d">← Runs more than expected</text>')
    s.append("</svg>")

    def sw(c):
        return f'<svg width="14" height="12" style="vertical-align:-1px"><rect width="14" height="12" rx="2" fill="{c}"/></svg>'
    legend = (f'<div style="font-size:14px;color:{INK};margin:0 0 14px;display:flex;gap:22px;align-items:center">'
              f'<span>{sw(PROE_PASS)} {sw(PROE_RUN)} Season</span>'
              f'<span><svg width="14" height="14" style="vertical-align:-2px"><circle cx="7" cy="7" r="5" fill="{SURFACE}" '
              f'stroke="{INK}" stroke-width="2"/></svg> Last {PROE_RECENT} weeks</span></div>')
    print(t.round(1).to_string(index=False))
    body = (f"<h1>Who throws when they don't have to</h1>"
            f'<p class="sub">Pass rate over expected (PROE) in neutral situations: how much more (or less) often a team '
            f"passes than an average team would in the same spot, by down, distance, field position, score and time. "
            f"Neutral = win probability 20–80%, downs 1–3, outside the last two minutes of each half. "
            f"Regular season through Week {last_week}.</p>"
            + legend + "".join(s)
            + f'<div class="foot"><span>Data: nflverse (nflfastR expected pass model)</span>'
              f'<span><b style="color:{INK}">{HANDLE}</b> · {SEASON} season</span></div>')
    return page("Neutral PROE", body, W + 96)


def screenshot(html_path: Path, png_path: Path) -> None:
    js = f"""
const {{ chromium }} = require('playwright');
(async () => {{
  const b = await chromium.launch();
  const p = await b.newPage({{ viewport: {{ width: 800, height: 600 }}, deviceScaleFactor: 2 }});
  await p.goto('file://{html_path}');
  const box = await p.locator('.wrap').boundingBox();
  await p.setViewportSize({{ width: Math.ceil(box.width), height: Math.ceil(box.height) }});
  await p.screenshot({{ path: '{png_path}', fullPage: true }});
  await b.close();
}})();
"""
    subprocess.run(["node", "-e", js], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scoring", choices=["half_ppr", "ppr"], default="half_ppr")
    args = ap.parse_args()
    label = "Half-PPR" if args.scoring == "half_ppr" else "PPR"

    w = load_weekly(args.scoring)
    last_week = int(w.week.max())
    through = f"games through Week {last_week}"
    OUT.mkdir(parents=True, exist_ok=True)

    charts = {"playoff_matchups": playoff_matchups(w, label, through)}
    peaking_html, risers, fallers = whos_peaking(w, label, through)
    charts["whos_peaking"] = peaking_html
    charts["usage_quadrant"], _ = usage_quadrant(args.scoring, label)
    charts["rookie_scorecard"] = rookie_scorecard(args.scoring, label)
    charts["boom_bust"], bb = boom_bust(w, label, through)

    for name, doc in charts.items():
        h = OUT / f"{name}_{args.scoring}.html"
        p = OUT / f"{name}_{args.scoring}.png"
        h.write_text(doc, encoding="utf-8")
        screenshot(h, p)
        print(f"wrote {p}")
    charts = {}
    # scoring-independent charts (opportunity counts, not fantasy points): one file each
    for name, doc in {"backfield_splits": backfield_splits(),
                      "team_tiers": team_tiers(),
                      "te_snaps_targets": te_snaps_targets(),
                      "qb_epa_cpoe": qb_epa_cpoe(),
                      "neutral_proe": neutral_proe()}.items():
        h, p = OUT / f"{name}.html", OUT / f"{name}.png"
        h.write_text(doc, encoding="utf-8")
        screenshot(h, p)
        print(f"wrote {p}")

    for name, doc in charts.items():
        h = OUT / f"{name}_{args.scoring}.html"
        p = OUT / f"{name}_{args.scoring}.png"
        h.write_text(doc, encoding="utf-8")
        screenshot(h, p)
        print(f"wrote {p}")
    print("\nRisers:\n", risers[["player_display_name", "position", "team", "earlier", "recent", "delta"]].round(1))
    print("\nFallers:\n", fallers[["player_display_name", "position", "team", "earlier", "recent", "delta"]].round(1))


if __name__ == "__main__":
    main()
