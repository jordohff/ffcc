"""AFC playoff odds during NE @ KC (Dec 21, 2026), with the Chiefs included.

Remake of the rbsdm.com live odds chart, which left the Chiefs off. Uses the data behind
that page: each team's odds if KC wins and if NE wins, blended by live win probability.

Run: uv run --with matplotlib python scripts/analysis/playoff_odds_chart.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import chart_style as cs

DAY = "2026-12-21"
URL = f"https://rbsdm.com/box_scores/live_odds/data/{DAY}.json"
CACHE = ROOT / "data" / "raw" / "analysis" / f"live_odds_{DAY}.json"
OUT = ROOT / "output" / "charts" / "afc_playoff_odds_ne_kc.png"

# team: (name, color, line width, height of the end label)
LINES = {
    "KC": ("Chiefs", cs.SUNSET, 3.8, 97.1),
    "NE": ("Patriots", cs.SKY, 3.0, 84.0),
    "PIT": ("Steelers", cs.GOLD, 2.5, 77.5),
    "CLE": ("Browns", cs.CREAM, 2.5, 46.7),
}

if not CACHE.exists():
    response = requests.get(URL, timeout=30)
    response.raise_for_status()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(response.text)
data = json.loads(CACHE.read_text())

game = data["games"][0]
teams = [row[0] for row in data["teams"]]

# (time, KC win probability) for every play, plus halftime and the final whistle
plays = [(t, wp) for t, (_, wp) in zip(game.get("pt", []), game.get("wp", []))]
if plays:
    plays += [(r[0], r[2]) for r in game["tl"] if r[0] >= game["final_ts"]]
else:
    plays = [(r[0], r[2]) for r in game["tl"]]
plays.sort()
kc_wp = np.array([wp for _, wp in plays])


def et_hour(timestamp):
    """Clock time in ET as a number, e.g. 9:30 pm -> 21.5."""
    t = datetime.fromtimestamp(timestamp, ZoneInfo("America/New_York"))
    return t.hour + t.minute / 60 + t.second / 3600


hours = np.array([et_hour(t) for t, _ in plays])
if_result = data["segments"][0]["cond"][str(game["bank_id"])]["playoff"]

fig, odds = cs.new_figure(
    "Chiefs still 97% to make it after collapse",
    "AFC playoff odds during Patriots 23, Chiefs 20  |  Monday, Dec 21, 2026  |  Times ET",
)
odds.set_position([0.065, 0.37, 0.80, 0.445])
win = fig.add_axes([0.065, 0.165, 0.80, 0.125], facecolor=cs.PANEL)

for team, (name, color, width, label_y) in LINES.items():
    if_kc, if_ne = if_result[teams.index(team)]
    line = 100 * (kc_wp * if_kc + (1 - kc_wp) * if_ne)
    print(f"{team}: {line[0]:.1f}% -> {line[-1]:.1f}%")
    odds.plot(hours, line, color=color, lw=width, clip_on=False)
    odds.scatter(hours[-1], line[-1], s=75, color=color, zorder=6, clip_on=False)
    odds.text(hours[-1] + 0.06, label_y, f"{line[-1]:.0f}%  {name}", color=color,
              fontproperties=cs.bold(18), va="center")
odds.set(ylim=(40, 102), yticks=range(40, 101, 10))
odds.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")

ne_wp = 100 * (1 - kc_wp)
win.fill_between(hours, 50, ne_wp, where=ne_wp >= 50, color=cs.SKY, alpha=0.8, lw=0, interpolate=True)
win.fill_between(hours, 50, ne_wp, where=ne_wp <= 50, color=cs.SUNSET, alpha=0.7, lw=0, interpolate=True)
win.plot(hours, ne_wp, color=cs.CREAM, lw=1.8)
win.set(ylim=(0, 100), yticks=[0, 50, 100], yticklabels=["KC 100%", "50/50", "NE 100%"])
win.set_title("Win probability", loc="left", fontproperties=cs.bold(15), color=cs.GOLD, pad=6)

for ax in (odds, win):
    ax.set(xlim=(hours[0], hours[-1]), xticks=[21, 22, 23], xticklabels=["9 pm", "10 pm", "11 pm"])
    ax.tick_params(colors=cs.SAGE, length=0, labelsize=12.5)
    ax.grid(color=cs.GRID, lw=0.9)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)

OUT.parent.mkdir(parents=True, exist_ok=True)
cs.finish(fig, OUT, notes="Odds axis starts at 40%.", source="rbsdm.com live playoff odds")
