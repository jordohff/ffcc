"""Draw the @Jordodata logo files into assets/logo/.

The mark is a J built from a golf hole: stem = flagstick, flag = top serif,
hook = cup, with the ball resting inside it.

Run with: uv run --with fonttools python scripts/build_logo.py
"""

from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "logo"
FONT = ROOT / "assets" / "fonts" / "AlfaSlabOne-Regular.ttf"

# Same colors as scripts/chart_style.py
PINE, CREAM, GOLD, SUNSET = "#10241e", "#f6ecd6", "#f2b84b", "#e8743b"
CONTOUR = "#28473d"


def mark(letter=CREAM, flag=SUNSET, ball=GOLD):
    """The J itself. It fills x 108-352, y 96-424 (328 units tall)."""
    return (
        f'<path d="M318 96V302A88 88 0 0 1 142 302" fill="none" stroke="{letter}" stroke-width="68"/>'
        f'<path d="M270 96V210L108 153Z" fill="{flag}"/>'
        f'<circle cx="230" cy="296" r="40" fill="{ball}"/>'
    )


def svg(width, height, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}">{body}</svg>\n')


def wordmark(text, x, baseline, size, color):
    """Turn text into outlines, so the logo never depends on an installed font."""
    font = TTFont(FONT)
    glyphs, names = font.getGlyphSet(), font.getBestCmap()
    scale = size / font["head"].unitsPerEm
    parts = []
    for char in text:
        pen = SVGPathPen(glyphs)
        glyph = glyphs[names[ord(char)]]
        glyph.draw(pen)
        parts.append(f'<path transform="translate({x:.1f} {baseline}) scale({scale:.4f} {-scale:.4f})" '
                     f'fill="{color}" d="{pen.getCommands()}"/>')
        x += glyph.width * scale
    return "".join(parts), x


def avatar():
    """Square profile picture; everything important stays inside X's circle crop."""
    rings = "".join(
        f'<ellipse cx="410" cy="440" rx="{r}" ry="{r * 0.72:.0f}" fill="none" stroke="{CONTOUR}" '
        f'stroke-width="5" transform="rotate(-24 410 440)"/>' for r in range(70, 420, 50))
    centered = f'<g transform="translate(256 256) scale(1.06) translate(-230 -260)">{mark()}</g>'
    return svg(512, 512, f'<rect width="512" height="512" fill="{PINE}"/>{rings}{centered}')


def lockup(letter, background=None):
    """The mark used as the J of 'Jordodata'."""
    word, end = wordmark("ordodata", 372, 424, 400, letter)
    width = round(end + 60)
    back = f'<rect width="{width}" height="520" fill="{background}"/>' if background else ""
    return svg(width, 520, back + f'<g transform="translate(-40 0)">{mark(letter)}</g>' + word)


FILES = {
    "avatar": avatar(),
    "mark": svg(460, 520, mark()),
    "mark_on_light": svg(460, 520, mark(letter=PINE)),
    "mark_one_color": svg(460, 520, mark(PINE, PINE, PINE)),
    "wordmark": lockup(CREAM, PINE),
    "wordmark_on_light": lockup(PINE),
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in FILES.items():
        (OUT / f"{name}.svg").write_text(content)
        print(f"wrote assets/logo/{name}.svg")
