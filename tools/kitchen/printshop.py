"""Original package graphics and appliance legends, rendered at asset build time."""

from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
from functools import lru_cache
import math, random
import author as a


@lru_cache(96)
def font(size, face="b"):
    f = {"b": "Sans-Bold", "l": "Sans", "s": "Serif-Bold", "m": "SansMono"}[face]
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVu" + f + ".ttf", int(size)
    )


def save(im, key):
    p = Path("assets/pantry/texture") / (key + ".png")
    (a.root / p).parent.mkdir(parents=True, exist_ok=True)
    im.save(a.root / p)
    a.material(key, texture=p.as_posix())


def legend(key, name, bg, fg, face="b", size=(512, 92)):
    im = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(im)
    f = font(min(size[1] * 0.78, size[0] * 1.42 / len(name)), face)
    d.text((size[0] / 2, size[1] / 2), name, font=f, anchor="mm", fill=fg)
    save(im, key)


def label(key, name, small, bg, fg, accent, net, wide=True):
    w = 1224 if wide else 680
    h = 550
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    c = w // 2

    def tx(x, y, v, n, face="b", ink=fg):
        d.text((x, y), v, fill=ink, anchor="mm", font=font(n, face))

    for y, width, ink in [(13, 9, accent), (31, 2, fg), (503, 2, fg), (523, 9, accent)]:
        d.rectangle((0, y, w, y + width), fill=ink)
    tx(c, 80, "M A I S O N    /    0 8", 24, "b")
    for i in range(5):
        t = i * 0.96 + 0.4
        x = c + int(41 * math.cos(t))
        y = 153 + int(31 * math.sin(t))
        d.ellipse((x - 20, y - 15, x + 20, y + 15), fill=accent)
    d.line((c - 41, 198, c + 45, 116), fill=fg, width=4)
    tx(c, 258, name, min(87, int(712 / len(name))), "s")
    tx(c, 334, small, 26, "b")
    d.line((c - 120, 377, c + 120, 377), fill=accent, width=5)
    tx(c, 436, net, 25, "m")
    if wide:
        tx(157, 102, "INGREDIENTS", 22)
        for i, s in enumerate(
            [
                "Store in a cool dry place",
                "Keep sealed after opening",
                "Packed for Maison Kitchen",
                "Batch no.  234 / A038",
                "Best before  06 2028",
            ]
        ):
            tx(157, 162 + 37 * i, s, 16, "m")
        rng = random.Random(16)
        for i in range(2):
            x = 42 + i * (w - 297)
            for j in range(73):
                if rng.random() < 0.54:
                    d.rectangle(
                        (x + 3 * j, 372, x + 3 * j + rng.randint(1, 4), 464), fill=fg
                    )
        tx(w - 155, 104, "Nutrition Facts", 25)
        for i, s in enumerate(
            [
                "Serving      10 g",
                "Energy       22 kJ",
                "Total fat     0 g",
                "Protein       1 g",
            ]
        ):
            d.line((w - 270, 145 + i * 46, w - 41, 145 + i * 46), fill=fg, width=2)
            tx(w - 156, 170 + i * 46, s, 18, "m")
    save(im, key)


def make():
    for r in [
        (
            "evoo",
            "OLIVE OIL",
            "EXTRA VIRGIN",
            "#eae7c7",
            "#203729",
            "#9a9939",
            "COLD PRESSED   500 ml",
        ),
        ("saltWrap", "SEA SALT", "FLAKES", "#f3efe5", "#304852", "#7195a3", "100 g"),
        (
            "pepperWrap",
            "PEPPER",
            "BLACK  /  WHOLE",
            "#282523",
            "#f8ecd7",
            "#be8665",
            "85 g",
        ),
        (
            "jamWrap",
            "CHERRY",
            "FRUIT PRESERVE",
            "#f1e7d1",
            "#64213a",
            "#b44143",
            "220 g",
        ),
        (
            "soapWrap",
            "HAND WASH",
            "CEDAR  +  SAGE",
            "#e9e3d4",
            "#302b27",
            "#9d8358",
            "350 ml",
        ),
        (
            "iceMint",
            "PISTACHIO",
            "DAIRY  ICE  CREAM",
            "#acc7a9",
            "#19382b",
            "#d8ee9b",
            "350 ml",
        ),
        (
            "iceBerry",
            "BERRY",
            "FROZEN  YOGURT",
            "#f1c2bf",
            "#6b323f",
            "#dd5655",
            "350 ml",
        ),
        (
            "iceVanilla",
            "VANILLA",
            "DAIRY  ICE  CREAM",
            "#f4e2b7",
            "#582816",
            "#bd8959",
            "350 ml",
        ),
        (
            "iceCocoa",
            "COCOA",
            "DARK CHOCOLATE",
            "#682f24",
            "#f6e9d6",
            "#b47553",
            "350 ml",
        ),
        (
            "butcher",
            "BEEF",
            "RIB EYE   /   CHILLED",
            "#f4eddb",
            "#5e2924",
            "#a63929",
            "NET WT.  320 g",
            False,
        ),
        (
            "peas",
            "PEAS",
            "GARDEN  /  FROZEN",
            "#246c52",
            "#f5f4e1",
            "#a4bf52",
            "500 g",
            False,
        ),
        (
            "berries",
            "BERRIES",
            "WILD BLUEBERRIES",
            "#2d3f68",
            "#f2ebd3",
            "#a58aab",
            "450 g",
            False,
        ),
        (
            "dumpling",
            "GYOZA",
            "VEGETABLE DUMPLINGS",
            "#f6e8c8",
            "#552420",
            "#bd4e2f",
            "12   PIECES",
            False,
        ),
    ]:
        label(*r)
    for k, s in enumerate(
        ("POWER", "AUTO", "NORMAL", "QUICK", "RINSE", "DELAY", "START", "CANCEL")
    ):
        legend("wash" + str(k), s, "#bdbdb8", "#242829", size=(320, 93))
    legend("clock", "1:35", "#0f1a1d", "#80e2ec", "m", (235, 105))
    legend("lid", "O R G A N I C S", "#3b5350", "#f1e1c4")
    legend("logo", "S T E A D", "#1a2732", "#edd7ac")
    legend("steelMark", "  FORGED   /   20 cm  ", "#c8cccf", "#373c40")
    legend("batch", "R I B   E Y E     |     320 g", "#f3ede3", "#7a3028")
