#!/usr/bin/env python3
"""Generate a professional BeeFast results showcase (PIL, deterministic)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

S = 2
W, H = 1600, 1000
BG0 = (8, 13, 24)
BG1 = (13, 23, 41)
CARD = (17, 29, 51)
CARD2 = (21, 36, 63)
BORDER = (43, 65, 102)
GRID = (22, 35, 57)
TEXT = (234, 241, 252)
MUTED = (150, 170, 200)
DIM = (102, 123, 154)
BLUE = (56, 189, 248)
GREEN = (52, 211, 153)
AMBER = (251, 191, 36)
PURPLE = (167, 139, 250)
GOLD = (240, 190, 78)

OUT = Path(__file__).resolve().parent / "beefast-results.png"

FONT_DIRS = [Path(r"C:\Windows\Fonts"), Path("/usr/share/fonts/truetype/dejavu"),
             Path("/usr/share/fonts/truetype/liberation")]
FONT_FILES = {
    "bold": ["segoeuib.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"],
    "semibold": ["seguisb.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"],
    "regular": ["segoeui.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"],
    "mono": ["consola.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"],
    "monob": ["consolab.ttf", "DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf"],
}
_font_cache = {}
_font_paths = {}


def font(kind, size):
    key = (kind, round(size, 2))
    if key not in _font_cache:
        if kind not in _font_paths:
            found = None
            for d in FONT_DIRS:
                for name in FONT_FILES[kind]:
                    if (d / name).exists():
                        found = str(d / name)
                        break
                if found:
                    break
            _font_paths[kind] = found
        p = _font_paths[kind]
        px = max(6, int(round(size * S)))
        _font_cache[key] = ImageFont.truetype(p, px) if p else ImageFont.load_default()
    return _font_cache[key]


class Canvas:
    def __init__(self):
        self.img = Image.new("RGB", (W * S, H * S), BG0)
        self.d = ImageDraw.Draw(self.img)
        for y in range(H * S):
            t = y / float(H * S - 1)
            c = tuple(int(BG0[i] * (1 - t) + BG1[i] * t) for i in range(3))
            self.d.line([(0, y), (W * S, y)], fill=c)
        for gx in range(50, W, 80):
            self.d.line([(self.sc(gx), 0), (self.sc(gx), self.sc(H))], fill=GRID, width=1)
        for gy in range(50, H, 80):
            self.d.line([(0, self.sc(gy)), (self.sc(W), self.sc(gy))], fill=GRID, width=1)

    @staticmethod
    def sc(v):
        return int(round(v * S))

    def rrect(self, x, y, w, h, fill=CARD, outline=BORDER, r=18, width=1.6):
        self.d.rounded_rectangle([self.sc(x), self.sc(y), self.sc(x + w), self.sc(y + h)],
                                 radius=self.sc(r), fill=fill, outline=outline,
                                 width=max(1, self.sc(width)))

    def rrect_grad(self, x, y, w, h, top, bot, outline=None, r=18, width=1.6):
        X, Y, Wp, Hp = self.sc(x), self.sc(y), self.sc(w), self.sc(h)
        strip = Image.new("RGB", (Wp, Hp), top)
        sd = ImageDraw.Draw(strip)
        for j in range(Hp):
            t = j / float(max(1, Hp - 1))
            col = tuple(int(round(top[k] * (1 - t) + bot[k] * t)) for k in range(3))
            sd.line([(0, j), (Wp, j)], fill=col)
        mask = Image.new("L", (Wp, Hp), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, Wp - 1, Hp - 1], radius=self.sc(r), fill=255)
        self.img.paste(strip, (X, Y), mask)
        if outline:
            self.d.rounded_rectangle([X, Y, X + Wp - 1, Y + Hp - 1], radius=self.sc(r),
                                     outline=outline, width=max(1, self.sc(width)))

    def line(self, x1, y1, x2, y2, col=BORDER, width=1.6):
        self.d.line([(self.sc(x1), self.sc(y1)), (self.sc(x2), self.sc(y2))],
                    fill=col, width=max(1, self.sc(width)))

    def circle(self, cx, cy, r, fill=None, outline=None, width=2):
        self.d.ellipse([self.sc(cx - r), self.sc(cy - r), self.sc(cx + r), self.sc(cy + r)],
                       fill=fill, outline=outline, width=max(1, self.sc(width)))

    def poly(self, pts, fill=None, outline=None):
        self.d.polygon([(self.sc(x), self.sc(y)) for x, y in pts], fill=fill, outline=outline)

    def text(self, x, y, s, size=18, kind="regular", fill=TEXT, anchor="la"):
        self.d.text((self.sc(x), self.sc(y)), s, font=font(kind, size), fill=fill, anchor=anchor)

    def text_w(self, s, size=18, kind="regular"):
        return self.d.textlength(s, font=font(kind, size)) / S

    def pill(self, x, y, label, col=BLUE, bg=None, size=13.5, kind="bold", h=30, padx=14):
        tw = self.text_w(label, size, kind)
        w = tw + padx * 2
        self.d.rounded_rectangle([self.sc(x), self.sc(y), self.sc(x + w), self.sc(y + h)],
                                 radius=self.sc(h / 2), fill=bg or (20, 42, 66),
                                 outline=col, width=max(1, self.sc(1.4)))
        self.text(x + w / 2, y + h / 2, label, size, kind, col, anchor="mm")
        return w

    def pill_right(self, x_right, y, label, col=BLUE, **kw):
        w = self.text_w(label, kw.get("size", 13.5), kw.get("kind", "bold")) + 28
        self.pill(x_right - w, y, label, col, **kw)

    def arrow(self, x1, y, x2, col=MUTED, width=2, head=8):
        self.line(x1, y, x2 - head * 0.5, y, col, width)
        self.poly([(x2, y), (x2 - head * 1.4, y - head * 0.8), (x2 - head * 1.4, y + head * 0.8)], fill=col)

    def save(self):
        self.img.resize((W, H), Image.LANCZOS).save(OUT, optimize=True)
        return OUT


def icon_bolt(c, cx, cy, r, col=AMBER):
    c.rrect(cx - r, cy - r, 2 * r, 2 * r, fill=(22, 44, 72), outline=BLUE, r=r * 0.42, width=2.6)
    s = r / 30.0
    c.poly([(cx + 5 * s, cy - 21 * s), (cx - 14 * s, cy + 3 * s), (cx - 2 * s, cy + 3 * s),
            (cx - 7 * s, cy + 21 * s), (cx + 15 * s, cy - 5 * s), (cx + 2 * s, cy - 5 * s)], fill=col)


def icon_chip(c, cx, cy, r, col=BLUE):
    c.rrect(cx - r, cy - r, 2 * r, 2 * r, fill=(20, 40, 66), outline=col, r=r * 0.25, width=2.2)
    c.rrect(cx - r * 0.45, cy - r * 0.45, r * 0.9, r * 0.9, fill=col, r=r * 0.12, width=1)
    for d in (-0.55, 0.0, 0.55):
        c.line(cx + d * r, cy - r * 1.32, cx + d * r, cy - r * 0.98, col, 2.2)
        c.line(cx + d * r, cy + r * 0.98, cx + d * r, cy + r * 1.32, col, 2.2)
        c.line(cx - r * 1.32, cy + d * r, cx - r * 0.98, cy + d * r, col, 2.2)
        c.line(cx + r * 0.98, cy + d * r, cx + r * 1.32, cy + d * r, col, 2.2)


def icon_stack(c, cx, cy, r, col=GREEN):
    for i in range(3):
        yy = cy - r * 0.75 + i * r * 0.75
        c.poly([(cx - r, yy), (cx, yy - r * 0.45), (cx + r, yy), (cx, yy + r * 0.45)],
               fill=(18, 46, 42), outline=col)
        c.line(cx - r * 0.8, yy + r * 0.12, cx - r * 0.8, yy + r * 0.32, col, 2)
        c.line(cx + r * 0.8, yy + r * 0.12, cx + r * 0.8, yy + r * 0.32, col, 2)


def icon_wave(c, cx, cy, r, col=PURPLE):
    import math
    pts = []
    for i in range(41):
        t = i / 40.0
        x = cx - r + 2 * r * t
        y = cy - math.sin(t * math.pi * 2.0) * r * 0.45
        pts.append((x, y))
    c.d.line([(c.sc(x), c.sc(y)) for x, y in pts], fill=col, width=max(2, c.sc(2.6)), joint="curve")
    c.line(cx - r, cy + r * 0.75, cx + r, cy + r * 0.75, (58, 72, 104), 1.4)


def progress_bar(c, x, y, w, frac, col, bg=(28, 44, 72), h=10):
    c.rrect(x, y, w, h, fill=bg, outline=None, r=h / 2, width=1)
    c.rrect(x, y, max(h, w * frac), h, fill=col, outline=None, r=h / 2, width=1)


def main():
    c = Canvas()

    # ---------------- header ----------------
    icon_bolt(c, 86, 78, 28)
    c.text(136, 30, "BeeFast", 62, "bold", TEXT)
    c.text(140, 106, "Turbo speculative inference for Qwen4 35B-A3B on 2x Tesla V100",
           22, "regular", MUTED)
    px = 1540
    for label, col in [("VTQ 1.1 4.0bpw", AMBER), ("2x V100-16GB", BLUE), ("UNDERVOLTA POWERED", GREEN)]:
        w = c.text_w(label, 13.5, "bold") + 28
        c.pill(px - w, 48, label, col)
        px -= w + 12
    c.line(60, 166, 1540, 166, BORDER, 1.6)

    # ---------------- hero metric cards ----------------
    # prefill card
    c.rrect_grad(60, 196, 730, 318, (19, 36, 64), (14, 25, 46), outline=BORDER, r=22)
    c.rrect(60, 218, 6, 274, fill=BLUE, r=3, width=1)
    c.text(94, 220, "PREFILL", 17, "bold", BLUE)
    c.text(94, 246, "8,148", 96, "bold", TEXT)
    unit_x = 94 + c.text_w("8,148", 96, "bold") + 16
    c.text(unit_x, 302, "tok/s", 30, "bold", BLUE)
    c.text(94, 372, "4,096-token prompt in 0.503 s at 200 W  |  4K context", 18, "regular", MUTED)
    c.text(94, 414, "TARGET 6,500 - SMASHED (125%)", 13, "bold", DIM)
    c.text(706, 414, "125%", 13, "bold", BLUE, anchor="ra")
    progress_bar(c, 94, 438, 612, min(1.0, 8148.0 / 6500.0), BLUE)
    c.text(94, 462, "4 CUDA streams  |  two-half reads  |  unpack-ahead  |  cuBLAS MoE",
           14.5, "regular", MUTED)

    # decode card
    c.rrect_grad(810, 196, 730, 318, (19, 36, 64), (14, 25, 46), outline=BORDER, r=22)
    c.rrect(810, 218, 6, 274, fill=AMBER, r=3, width=1)
    c.text(844, 220, "DECODE", 17, "bold", AMBER)
    c.text(844, 246, "428.2", 96, "bold", TEXT)
    ux = 844 + c.text_w("428.2", 96, "bold") + 16
    c.text(ux, 302, "tok/s", 30, "bold", AMBER)
    c.pill_right(1510, 254, "PR #9 OPT-IN", AMBER, h=32, size=14)
    c.text(844, 372, "Drawn drafts (PR #9)  |  contributor rig 250 W  |  code prompt",
           18, "regular", MUTED)
    c.text(844, 414, "TARGET 500 TOK/S", 13, "bold", DIM)
    c.text(1456, 414, "86%", 13, "bold", AMBER, anchor="ra")
    progress_bar(c, 844, 438, 612, 428.2 / 500.0, AMBER)
    c.text(844, 462, "Reference rig: 403.8 median / 422.1 peak  |  E[tau] 9.68  |  121 ms TTFT",
           14.5, "regular", MUTED)

    # ---------------- stack cards ----------------
    cards = [
        (60, "THE MODEL", BLUE, icon_chip, [
            "Swift-Qwen4-35B-A3B",
            "VTQ 1.1 4.0bpw quant",
            "40 layers  |  256K context",
            "F16 KV cache  |  PLE map",
        ]),
        (568, "THE KERNELS", GREEN, icon_stack, [
            "VTQ QP arena + direct decode",
            "Fused hc3 VTQ  |  GDN/QSA fuse",
            "4-stream prefill  |  WY2 GDN  |  drawn draft",
            "Volta FA2  |  cuBLAS MoE  |  P2P",
        ]),
        (1076, "THE RIG", PURPLE, icon_wave, [
            "2x Tesla V100-PCIE-16GB (sm_70)",
            "SM 1380 MHz  |  HBM 877 MHz",
            "200 W cap  |  ECC on  |  guard",
            "UnderVolta VFE +200 / +200",
        ]),
    ]
    for x, title, col, icon, lines in cards:
        c.rrect(x, 540, 464, 232, fill=CARD, outline=BORDER, r=20)
        c.circle(x + 50, 584, 25, fill=(20, 38, 62), outline=col, width=2)
        icon(c, x + 50, 584, 13.5, col)
        c.text(x + 90, 562, title, 16, "bold", col)
        yy = 608
        for i, ln in enumerate(lines):
            if i == 0:
                c.text(x + 28, yy, ln, 18, "semibold", TEXT)
            else:
                c.text(x + 28, yy, ln, 15.5, "regular", MUTED)
            yy += 30
        c.rrect(x + 28, 726, 408, 2, fill=(30, 48, 78), outline=None, r=1, width=1)

    # ---------------- benchmark/strip ----------------
    c.rrect_grad(60, 800, 1480, 108, (18, 35, 62), (14, 26, 47), outline=BORDER, r=18)
    items = [
        ("BENCHMARK", "code prompt  |  4K ctx  |  F16 KV  |  --no-relax", BLUE),
        ("PREFILL STACK", "TP-EP 2  |  P2P stage link  |  --opt-in pf_hi", GREEN),
        ("DECODE STACK", "TP-EP 2  |  host link  |  --rows 16  |  temp 0", AMBER),
    ]
    for i, (lab, val, col) in enumerate(items):
        x = 90 + i * 492
        c.text(x, 822, lab, 13, "bold", col)
        c.text(x, 848, val, 16.5, "regular", TEXT)
        if i < 2:
            c.line(x + 464, 820, x + 464, 888, BORDER, 1.2)

    # ---------------- footer ----------------
    c.line(60, 932, 1540, 932, BORDER, 1.4)
    c.text(60, 948, "BeeFast  |  github.com/VideoBeeYT", 14.5, "regular", MUTED)
    c.text(1540, 948, "Reference rig (200 W) + PR #9 contributor rig (250 W).  6,000 + 6,500 prefill smashed.  Next: 500 decode.",
           14.5, "semibold", GOLD, anchor="ra")

    out = c.save()
    print(str(out))


if __name__ == "__main__":
    main()
