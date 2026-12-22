"""House style for shareable charts, branded @Jordodata ("Twilight Fairway").

The look: a golf course at dusk. Deep pine background, cream text, a heavy slab
headline, putting-green contour lines in the corner, and a footer with the J logo
beside the handle on a gold band. (The logo files themselves stay free of the lines.)

matplotlib is NOT a project dependency, so run chart scripts like this:
    uv run --with matplotlib python your_chart.py

Typical use:
    import chart_style as cs
    fig, (left, right) = cs.new_figure("Headline", "Subtitle", ncols=2)
    left.scatter(x, y, color=cs.MUTED)
    left.scatter(x0, y0, color=cs.SUNSET)     # the player the chart is about
    cs.panel_title(left, "What this panel shows")
    cs.finish(fig, "chart.png", notes="Method note", source="nflverse")
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to a file; no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge

HANDLE = "@Jordodata"

# Colors
PINE = "#10241e"    # page background
PANEL = "#17322a"   # chart background
GRID = "#28473d"
CREAM = "#f6ecd6"   # main text
SAGE = "#a9bfb2"    # secondary text
MUTED = "#6f8f81"   # background dots
GOLD = "#f2b84b"    # brand color: footer, trend lines, averages
SUNSET = "#e8743b"  # the subject of the chart
SKY = "#4a9bd6"     # the comparison

# Fonts (bundled in assets/fonts so charts look the same on every machine)
FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
for font_file in FONT_DIR.glob("*.ttf"):
    font_manager.fontManager.addfont(str(font_file))
HEADLINE = font_manager.FontProperties(fname=str(FONT_DIR / "AlfaSlabOne-Regular.ttf"))
BOLD = font_manager.FontProperties(fname=str(FONT_DIR / "IBMPlexSansCondensed-SemiBold.ttf"))
plt.rcParams["font.family"] = ["IBM Plex Sans Condensed", "DejaVu Sans"]
plt.rcParams["text.color"] = CREAM

FOOTER = 0.07  # footer height, as a share of the figure


def bold(size):
    """Semi-bold font at a given size: ax.text(..., fontproperties=cs.bold(13))."""
    font = BOLD.copy()
    font.set_size(size)
    return font


def _overlay(fig, zorder):
    """An invisible full-page layer measured in figure inches (16 x 9)."""
    width, height = fig.get_size_inches()
    layer = fig.add_axes([0, 0, 1, 1], zorder=zorder)
    layer.set(xlim=(0, width), ylim=(0, height))
    layer.axis("off")
    return layer, width, height


def _draw_contours(fig):
    """Putting-green contour lines in the top-right corner."""
    layer, width, height = _overlay(fig, zorder=-5)
    angle = np.linspace(0, 2 * np.pi, 400)
    for i in range(1, 8):
        wobble = 1 + 0.10 * np.sin(3 * angle + 0.5 + i * 0.12) + 0.05 * np.sin(5 * angle + i * 0.2)
        layer.plot(width - 0.9 + 0.42 * i * wobble * np.cos(angle),
                   height - 0.2 + 0.22 * i * wobble * np.sin(angle), color=GRID, lw=1.3)


def _draw_logo(layer, left, bottom, height):
    """The J logo. Same shapes as mark() in scripts/build_logo.py, which is 328 units tall."""
    scale = height / 328

    def point(x, y):  # logo coordinates count down from the top; the page counts up
        return left + (x - 108) * scale, bottom + (424 - y) * scale

    layer.add_patch(Rectangle(point(284, 306), 68 * scale, 210 * scale, color=CREAM, lw=0))
    layer.add_patch(Wedge(point(230, 302), 122 * scale, 180, 360, width=68 * scale, color=CREAM, lw=0))
    layer.add_patch(Polygon([point(270, 96), point(270, 210), point(108, 153)], color=SUNSET, lw=0))
    layer.add_patch(Circle(point(230, 296), 40 * scale, color=GOLD, lw=0))


def _draw_footer(fig, source):
    """The J logo on pine, then a gold band with the handle and the data source."""
    layer, width, height = _overlay(fig, zorder=10)
    band = FOOTER * height
    band_start = 1.22
    layer.add_patch(Rectangle((band_start, 0), width - band_start, band, color=GOLD, lw=0))
    _draw_logo(layer, left=0.66, bottom=0.08, height=band - 0.12)
    layer.text(band_start + 0.22, band * 0.48, HANDLE, fontproperties=HEADLINE, fontsize=21, color=PINE, va="center")
    layer.text(width - 0.4, band * 0.48, f"Data: {source}", fontproperties=bold(12), color=PINE,
               ha="right", va="center")


def new_figure(title, subtitle, ncols=1, width_ratios=None):
    """Start a branded 16:9 chart. Returns the figure and its panel(s)."""
    fig, axes = plt.subplots(1, ncols, figsize=(16, 9), dpi=200, facecolor=PINE, gridspec_kw=dict(
        width_ratios=width_ratios, left=0.065, right=0.975, top=0.775, bottom=0.235, wspace=0.16))
    _draw_contours(fig)
    headline = fig.text(0.04, 0.905, title, fontproperties=HEADLINE, fontsize=35)
    # Shrink long headlines until they fit across the page
    while headline.get_window_extent().x1 > 0.96 * fig.bbox.width:
        headline.set_fontsize(headline.get_fontsize() - 1)
    fig.text(0.041, 0.86, subtitle, fontsize=15.5, color=SAGE)
    for ax in np.atleast_1d(axes):
        ax.set_facecolor(PANEL)
        ax.set_axisbelow(True)
        ax.grid(color=GRID, lw=0.9)
        ax.tick_params(colors=SAGE, length=0, labelsize=12.5)
        ax.xaxis.label.set_color(CREAM)
        ax.yaxis.label.set_color(CREAM)
        for spine in ax.spines.values():
            spine.set_visible(False)
    return fig, axes


def panel_title(ax, text):
    """Panel heading in gold."""
    ax.set_title(text, loc="left", fontproperties=bold(19), color=GOLD, pad=10)


def signed(ax, axis="y"):
    """Show tick labels as +10 / 0 / -10, for 'vs. average' scales."""
    getattr(ax, f"{axis}axis").set_major_formatter(lambda v, _: f"{v:+.0f}".replace("-", "−") if v else "0")


def finish(fig, path, notes="", source="nflverse"):
    """Add the notes and branded footer, then save the chart."""
    fig.text(0.041, 0.092, notes, fontsize=11, color=SAGE, linespacing=1.4, va="bottom")
    _draw_footer(fig, source)
    fig.savefig(path, facecolor=PINE)
    plt.close(fig)
