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


def add_trend_line(svg, boxes, xs, ys, sx, sy, x0, x1):
    """Draw a least-squares trend line across the plot, labeled with its
    correlation, and reserve the label's spot in `boxes` so player labels
    avoid it. Standing preference: every scatter chart gets a trend line."""
    import numpy as np

    slope, intercept = np.polyfit(xs, ys, 1)
    r = float(np.corrcoef(xs, ys)[0, 1])
    xa, xb = x0 + 0.2, x1 - 0.2
    ya, yb = intercept + slope * xa, intercept + slope * xb
    svg.append(f'<line x1="{sx(xa):.1f}" y1="{sy(ya):.1f}" x2="{sx(xb):.1f}" y2="{sy(yb):.1f}" '
               f'stroke="{TREND_COLOR}" stroke-width="2" stroke-opacity="0.8"/>')  # solid: the median line is the dashed one
    # label just above the line's right end
    lx, ly = sx(xb) - 4, sy(yb) - 10
    text = f"Trend (r = {r:+.2f})"
    tw = 7.2 * len(text)
    svg.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="end" font-size="13" font-weight="600" '
               f'fill="{TREND_COLOR}" stroke="{SURFACE}" stroke-width="3" paint-order="stroke">{text}</text>')
    boxes.append((lx - tw, ly - 13, lx, ly + 4))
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

    # team coins: logo clipped to a circle, with a hairline ring so light logos still read
    pad = LOGO_R + 1
    first_coin = len(boxes)  # coins are appended right after the reserved boxes
    for r in g.itertuples():
        px, py = sx(r.xp), sy(r.poe)
        s.append(f'<g transform="translate({px:.1f},{py:.1f})">'
                 f'<image href="{logos[r.team]}" x="{-LOGO_R}" y="{-LOGO_R}" width="{2 * LOGO_R}" '
                 f'height="{2 * LOGO_R}" clip-path="url(#coin)"/>'
                 f'<circle r="{LOGO_R}" fill="none" stroke="rgba(11,11,11,0.18)" stroke-width="1"/></g>')
        boxes.append((px - pad, py - pad, px + pad, py + pad))

    def free(b):
        return (b[0] > L and b[2] < W - R and b[1] > T and b[3] < H - B
                and all(b[2] < o[0] or b[0] > o[2] or b[3] < o[1] or b[1] > o[3] for o in boxes))

    # Label greedily from the highest actual points per game down: each name takes
    # the first free spot around its coin, and is skipped if none is free.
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

    coin_index = {r.player_id: first_coin + i for i, r in enumerate(g.itertuples())}
    labeled = 0
    for r in g.sort_values("ppg", ascending=False).itertuples():
        px, py = sx(r.xp), sy(r.poe)
        own = coin_index[r.player_id]
        text = html.escape(r.name)
        tw = 7.6 * len(r.name) + 6  # generous width estimate + padding so names never touch
        placed = False
        # First ring: right next to the coin. Second ring: farther out, joined to the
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
                        s.append(f'<line x1="{px + dx / n * (LOGO_R + 1):.1f}" y1="{py + dy / n * (LOGO_R + 1):.1f}" '
                                 f'x2="{end[0]:.1f}" y2="{end[1]:.1f}" stroke="#9c9c9c" stroke-width="1"/>')
                    s.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" font-size="12.5" '
                             f'font-weight="600" fill="{INK}" stroke="{SURFACE}" stroke-width="3" '
                             f'paint-order="stroke">{text}</text>')
                    labeled += 1
                    placed = True
                    break
            if placed:
                break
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

    for name, doc in charts.items():
        h = OUT / f"{name}_{args.scoring}.html"
        p = OUT / f"{name}_{args.scoring}.png"
        h.write_text(doc, encoding="utf-8")
        screenshot(h, p)
        print(f"wrote {p}")
    charts = {}
    # scoring-independent charts (opportunity counts, not fantasy points): one file each
    for name, doc in {"backfield_splits": backfield_splits()}.items():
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
