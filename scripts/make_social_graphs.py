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
