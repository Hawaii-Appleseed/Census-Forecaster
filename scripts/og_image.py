"""Link-preview images (Open Graph cards) and the favicon for the estimates site.

Each page's card is drawn from the same fields as its card on the home page (eyebrow,
title, headline stat and its label), 1200 x 630, in the brand's fonts and colours
(site/assets/site.css). Fonts are Manrope and Poppins (SIL OFL 1.1), committed under
scripts/fonts/ with their licences.

Neither font encodes the ʻokina (U+02BB). On the pages, site/assets/okina.css re-encodes
each family's own U+2018 outline at U+02BB; here the text is pixels, so the card draws
U+2018 in its place. The page text, and the image's alt text, keep the real character.

Output is deterministic (no timestamps or metadata in the PNG), so a rebuild with the
same data and the same Pillow writes the same bytes.
"""
from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONTS = Path(__file__).resolve().parent / "fonts"
W, H = 1200, 630
PAD = 72

CHARCOAL = (47, 62, 70)
SLATE = (53, 79, 82)
TEAL_DEEP = (82, 121, 111)
TEAL = (132, 169, 140)
ASH_LIGHT = (229, 233, 226)
WHITE = (255, 255, 255)
MUTED = (96, 108, 114)       # --ha-muted flattened on white


def _manrope(size: int, weight: int) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONTS / "Manrope-Variable.ttf"), size)
    f.set_variation_by_axes([weight])
    return f


def _poppins(size: int, medium: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / ("Poppins-Medium.ttf" if medium else "Poppins-Regular.ttf")), size)


def _drawable(text: str) -> str:
    """The ʻokina as the font's own left single quote (see the module docstring)."""
    return text.replace("ʻ", "‘")


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, width: int, max_lines: int) -> list[str]:
    words, lines, cur = _drawable(text).split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if draw.textlength(trial, font=font) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        while draw.textlength(lines[-1] + "…", font=font) > width and " " in lines[-1]:
            lines[-1] = lines[-1].rsplit(" ", 1)[0]
        lines[-1] += "…"
    return lines


def _logo(height: int) -> Image.Image:
    logo = Image.open(Path(__file__).resolve().parent.parent / "site" / "assets" / "appleseed-logo-cropped.png").convert("RGB")
    return logo.resize((round(logo.width * height / logo.height), height), Image.LANCZOS)


def _png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def card(*, eyebrow: str, title: str, stat: str = "", stat_label: str = "") -> bytes:
    """The 1200 x 630 link-preview card, as PNG bytes."""
    im = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 14, H], fill=TEAL_DEEP)                  # the brand rule, on the left edge
    d.rectangle([0, H - 64, W, H], fill=ASH_LIGHT)
    im.paste(_logo(64), (PAD, PAD - 16))

    y = PAD + 92
    eb = _manrope(24, 700)
    x = PAD
    for ch in _drawable(eyebrow.upper()):                        # tracked caps, as .ha-est__eyebrow
        d.text((x, y), ch, font=eb, fill=TEAL_DEEP)
        x += d.textlength(ch, font=eb) + 4
    y += 50

    title_font = _manrope(60 if len(title) < 40 else 52, 800)
    for line in _wrap(d, title, title_font, W - 2 * PAD, 2):
        d.text((PAD, y), line, font=title_font, fill=CHARCOAL)
        y += title_font.size + 10
    y += 18
    if stat:
        sf = _manrope(84, 800)
        d.text((PAD, y), _drawable(stat), font=sf, fill=TEAL_DEEP)
        y += 112
        if stat_label:
            lf = _poppins(28)
            for line in _wrap(d, stat_label, lf, W - 2 * PAD, 2):
                d.text((PAD, y), line, font=lf, fill=MUTED)
                y += 38
    d.text((PAD, H - 46), _drawable("Hawaiʻi Appleseed Estimates  ·  open-source models, every figure with its data"),
           font=_poppins(22, medium=True), fill=SLATE)
    return _png(im)


def favicon(size: int) -> bytes:
    """The seedling mark from the logo, on a white square, ``size`` pixels a side."""
    logo = Image.open(Path(__file__).resolve().parent.parent / "site" / "assets" / "appleseed-logo-cropped.png").convert("RGB")
    mark = logo.crop((0, 0, 86, logo.height))                    # the seedling, left of the wordmark
    side = max(mark.size) + 12
    sq = Image.new("RGB", (side, side), WHITE)
    sq.paste(mark, ((side - mark.width) // 2, (side - mark.height) // 2))
    return _png(sq.resize((size, size), Image.LANCZOS))
