#!/usr/bin/env python3
"""Generate pixel-art BeeFast assets (banner, results, milestone, discord, architecture).

Renders at low resolution with Press Start 2P, then upscales x4 with NEAREST
for a crisp 8-bit look. Palette matches the BeeFast website.
Press Start 2P advance width == font size, so chars = size px each.
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import os
import urllib.request

HERE = Path(__file__).resolve().parent
FONT = os.environ.get("BEE_PIXEL_FONT") or str(HERE / "fonts" / "PressStart2P.ttf")
if not Path(FONT).exists():
    Path(FONT).parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(
        "https://github.com/google/fonts/raw/main/ofl/pressstart2p/PressStart2P-Regular.ttf",
        FONT)
S = 4

# palette (matches index.html)
BG    = (11, 15, 20)
GRID  = (20, 26, 34)
CARD  = (18, 26, 35)
CARD2 = (14, 20, 28)
HONEY = (255, 200, 61)
HLIT  = (255, 224, 138)
HDARK = (242, 157, 10)
TEXT  = (232, 238, 246)
MUTED = (159, 176, 195)
DIM   = (107, 122, 140)
GREEN = (124, 228, 155)
BLUE  = (125, 210, 255)
AMBER = (255, 200, 61)
INK   = (20, 16, 10)
WING  = (207, 232, 255)

_fc = {}
def F(size):
    if size not in _fc:
        _fc[size] = ImageFont.truetype(FONT, size)
    return _fc[size]


class PX:
    def __init__(self, w, h):
        self.W, self.H = w, h
        self.img = Image.new("RGB", (w, h), BG)
        self.d = ImageDraw.Draw(self.img)
        for gx in range(20, w, 20):
            self.d.line([(gx, 0), (gx, h)], fill=GRID)
        for gy in range(20, h, 20):
            self.d.line([(0, gy), (w, gy)], fill=GRID)

    def text(self, x, y, s, size=8, fill=TEXT, anchor="la"):
        self.d.text((x, y), s, font=F(size), fill=fill, anchor=anchor)

    def tw(self, s, size=8):
        return self.d.textlength(s, font=F(size))

    def rect(self, x, y, w, h, fill=None, outline=None):
        if fill:
            self.d.rectangle([x, y, x + w - 1, y + h - 1], fill=fill)
        if outline:
            self.d.rectangle([x, y, x + w - 1, y + h - 1], outline=outline)

    def frame(self, x, y, w, h, col):
        self.d.rectangle([x, y, x + w - 1, y + h - 1], outline=col)

    def card(self, x, y, w, h, accent=None):
        self.rect(x, y, w, h, fill=CARD)
        self.frame(x, y, w, h, (64, 52, 22))
        self.frame(x + 1, y + 1, w - 2, h - 2, (40, 33, 16))
        if accent:
            self.rect(x, y, 3, h, fill=accent)

    def bee(self, x, y):
        for (rx, ry, rw, rh) in [(3,0,2,1),(11,0,2,1),(2,1,4,1),(10,1,4,1),(3,2,2,1),(11,2,2,1),(4,3,1,1),(11,3,1,1)]:
            self.rect(x+rx, y+ry, rw, rh, fill=WING)
        for (rx, ry, rw, rh) in [(5,4,6,1),(3,5,10,1),(2,6,12,3),(2,9,12,1),(3,10,10,1),(5,11,6,1)]:
            self.rect(x+rx, y+ry, rw, rh, fill=HONEY)
        for (rx, ry, rw, rh) in [(5,6,1,1),(10,6,1,1),(4,7,2,2),(10,7,2,2),(6,12,1,1),(9,12,1,1)]:
            self.rect(x+rx, y+ry, rw, rh, fill=INK)

    def pill(self, x, y, label, col, size=8):
        w = int(self.tw(label, size)) + 12
        self.rect(x, y, w, 14, fill=CARD2)
        self.frame(x, y, w, 14, col)
        self.text(x + w // 2, y + 7, label, size, col, anchor="mm")
        return w

    def bar(self, x, y, w, frac, col, h=6, seg=8):
        self.rect(x, y, w, h, fill=CARD2)
        self.frame(x, y, w, h, (52, 44, 24))
        n = w // seg
        filled = int(n * min(1.0, frac))
        for i in range(filled):
            self.rect(x + 2 + i * seg, y + 2, seg - 2, h - 4, fill=col)

    def check(self, cx, cy, r, col):
        self.frame(cx - r, cy - r, 2 * r, 2 * r, col)
        self.rect(cx - r + 1, cy - r + 1, 2 * r - 2, 2 * r - 2, fill=(16, 32, 24))
        self.d.line([(cx - r * 0.45, cy + r * 0.05), (cx - r * 0.1, cy + r * 0.4)], fill=col, width=2)
        self.d.line([(cx - r * 0.1, cy + r * 0.4), (cx + r * 0.5, cy - r * 0.35)], fill=col, width=2)

    def arrow(self, x1, y, x2, col=MUTED):
        self.d.line([(x1, y), (x2 - 4, y)], fill=col, width=1)
        self.d.polygon([(x2, y), (x2 - 5, y - 3), (x2 - 5, y + 3)], fill=col)

    def save(self, out):
        self.img.resize((self.W * S, self.H * S), Image.NEAREST).save(out, optimize=True)
        return out


# ---------------------------------------------------------------- banner (300x84)
def banner():
    c = PX(300, 84)
    c.rect(0, 0, 300, 3, fill=HONEY)
    c.frame(0, 0, 300, 84, (64, 52, 22))
    c.bee(12, 14)
    c.text(36, 10, "Bee", 24, TEXT)
    c.text(36 + c.tw("Bee", 24), 10, "Fast", 24, HONEY)
    c.rect(246, 10, 46, 14, fill=CARD2)
    c.frame(246, 10, 46, 14, HONEY)
    c.text(269, 17, "v0.4.0", 8, HLIT, anchor="mm")
    c.text(36, 42, "Qwen4-35B-A3B inference for", 8, MUTED)
    c.text(36, 52, "Tesla V100 / V100S (sm_70)", 8, MUTED)
    c.text(10, 64, "8,148 PREFILL", 8, HLIT)
    c.text(10 + c.tw("8,148 PREFILL", 8) + 6, 64, "· 403.8 DECODE", 8, MUTED)
    c.text(10, 72, "256K CONTEXT", 8, HLIT)
    c.text(10 + c.tw("256K CONTEXT", 8) + 6, 72, "· 4 AGENTS 487 TOK/S", 8, MUTED)
    c.rect(0, 81, 300, 3, fill=HONEY)
    return c.save(HERE / "px-banner.png")


# ---------------------------------------------------------------- results (400x250)
def results():
    c = PX(400, 250)
    c.rect(0, 0, 400, 3, fill=HONEY)
    c.bee(10, 12)
    c.text(34, 12, "Bee", 16, TEXT)
    c.text(34 + c.tw("Bee", 16), 12, "Fast", 16, HONEY)
    c.text(10, 34, "Turbo Qwen4-35B-A3B on 2x Tesla V100", 8, MUTED)
    x = 390
    for lab, col in [("2x V100-16GB", BLUE), ("VTQ 4.0bpw", HONEY)]:
        w = int(c.tw(lab, 8)) + 12
        c.pill(x - w, 12, lab, col)
        x -= w + 6
    c.d.line([(10, 48), (390, 48)], fill=(64, 52, 22))

    # hero cards
    c.card(10, 56, 186, 96, accent=BLUE)
    c.text(20, 64, "PREFILL", 8, BLUE)
    c.text(20, 76, "8,148", 24, TEXT)
    c.text(20 + c.tw("8,148", 24) + 8, 92, "tok/s", 8, BLUE)
    c.text(20, 116, "4K in 0.503s @ 200W", 8, MUTED)
    c.text(20, 126, "TARGET 6,500 = 125%", 8, DIM)
    c.bar(20, 138, 166, 1.0, BLUE)
    c.text(186, 146, "125%", 8, BLUE, anchor="ra")

    c.card(204, 56, 186, 96, accent=HONEY)
    c.text(214, 64, "DECODE", 8, HONEY)
    c.text(214, 76, "428.2", 24, TEXT)
    c.text(214 + c.tw("428.2", 24) + 8, 92, "tok/s", 8, HONEY)
    w = int(c.tw("PR #9 OPT-IN", 8)) + 12
    c.pill(380 - w, 62, "PR #9 OPT-IN", HONEY)
    c.text(214, 116, "PR#9 drafts 250W rig", 8, MUTED)
    c.text(214, 126, "TARGET 500 - 86%", 8, DIM)
    c.bar(214, 138, 166, 428.2 / 500.0, HONEY)
    c.text(380, 146, "86%", 8, HONEY, anchor="ra")

    # stack cards
    cards = [
        (10, "THE MODEL", BLUE, ["Qwen4-35B-A3B", "VTQ 4.0bpw"]),
        (139, "THE KERNELS", GREEN, ["FA2+MoE+P2P", "DFlash2 spec"]),
        (268, "THE RIG", AMBER, ["2x V100-16GB", "200W ECC on"]),
    ]
    for x, title, col, lines in cards:
        c.card(x, 160, 122, 44)
        c.rect(x + 8, 168, 6, 6, fill=col)
        c.text(x + 20, 166, title, 8, col)
        c.text(x + 8, 180, lines[0], 8, TEXT)
        c.text(x + 8, 190, lines[1], 8, MUTED)

    # bench strip
    c.rect(10, 210, 380, 26, fill=CARD2)
    c.frame(10, 210, 380, 26, (52, 44, 24))
    for i, (lab, val, col) in enumerate([
        ("BENCHMARK", "code 4K F16", BLUE),
        ("PREFILL", "P2P + pf_hi", GREEN),
        ("DECODE", "rows16 T=0", HONEY)]):
        x = 20 + i * 128
        c.text(x, 214, lab, 8, col)
        c.text(x, 224, val, 8, TEXT)
        if i < 2:
            c.d.line([(x + 118, 213), (x + 118, 233)], fill=(52, 44, 24))

    c.text(10, 240, "github.com/VideoBeeYT/BeeFast", 8, MUTED)
    c.text(390, 240, "next: 500 decode", 8, HLIT, anchor="ra")
    return c.save(HERE / "px-results.png")


# ---------------------------------------------------------------- milestone (400x250)
def milestone():
    c = PX(400, 250)
    c.rect(0, 0, 400, 3, fill=HONEY)
    c.bee(10, 12)
    c.text(34, 12, "Bee", 16, TEXT)
    c.text(34 + c.tw("Bee", 16), 12, "Fast", 16, HONEY)
    c.text(10, 34, "Qwen4-35B-A3B on 2x Tesla V100-16GB", 8, MUTED)
    w = int(c.tw("MILESTONE UNLOCKED", 8)) + 12
    c.pill(390 - w, 12, "MILESTONE UNLOCKED", HONEY)
    c.d.line([(10, 48), (390, 48)], fill=(64, 52, 22))

    c.card(10, 56, 380, 118, accent=HONEY)
    c.text(24, 66, "4,096-TOKEN PROMPT | WARM | PREFILL", 8, BLUE)
    c.text(22, 80, "8,148", 32, TEXT)
    c.text(22 + c.tw("8,148", 32) + 10, 96, "tok/s", 16, GREEN)
    c.text(20, 136, "4,096 tokens in 0.503 s", 16, TEXT)
    c.check(330, 84, 18, GREEN)
    c.text(306, 106, "8,000", 12, GREEN)
    c.text(302, 120, "BROKEN", 8, TEXT)
    c.text(24, 160, "previous 6,055 -> +2,093 tok/s", 8, HLIT)

    c.text(24, 182, "DECODE 403.8", 8, MUTED)
    c.text(24 + c.tw("DECODE 403.8", 8) + 8, 182, "|", 8, DIM)
    c.text(24 + c.tw("DECODE 403.8 | ", 8) + 8, 182, "256K CONTEXT", 8, MUTED)
    c.text(24 + c.tw("DECODE 403.8 | 256K CONTEXT | ", 8) + 8, 182, "MIT", 8, MUTED)

    c.card(10, 196, 380, 40, accent=BLUE)
    c.text(24, 202, "TRY IT · github.com/", 8, HONEY)
    c.text(24, 214, "VideoBeeYT/BeeFast", 16, TEXT)
    c.text(380, 204, "* Star & Watch", 8, GREEN, anchor="ra")

    c.text(10, 242, "experimental open-source Qwen4 engine for V100 / V100S", 8, DIM)
    return c.save(HERE / "px-milestone.png")


# ---------------------------------------------------------------- discord (400x250)
def discord():
    c = PX(400, 250)
    c.rect(0, 0, 400, 3, fill=HONEY)
    c.bee(10, 12)
    c.text(34, 12, "Bee", 16, TEXT)
    c.text(34 + c.tw("Bee", 16), 12, "Fast", 16, HONEY)
    c.text(10, 34, "Qwen4-35B-A3B on 2x V100 - now open source", 8, MUTED)
    x = 390
    for lab, col in [("256K CONTEXT", HONEY), ("OPEN SOURCE", GREEN)]:
        w = int(c.tw(lab, 8)) + 12
        c.pill(x - w, 12, lab, col)
        x -= w + 6
    c.d.line([(10, 48), (390, 48)], fill=(64, 52, 22))

    c.card(10, 56, 186, 92, accent=BLUE)
    c.text(20, 64, "PREFILL", 8, BLUE)
    c.text(20, 76, "8,148", 24, TEXT)
    c.text(20 + c.tw("8,148", 24) + 8, 92, "tok/s", 8, BLUE)
    c.text(20, 114, "0.503 s @ 200 W, 4K", 8, MUTED)
    c.text(20, 124, "6,500 TARGET SMASHED", 8, DIM)
    c.bar(20, 136, 166, 1.0, BLUE)

    c.card(204, 56, 186, 92, accent=HONEY)
    c.text(214, 64, "DECODE", 8, HONEY)
    c.text(214, 76, "403.8", 24, TEXT)
    c.text(214 + c.tw("403.8", 24) + 8, 92, "tok/s", 8, HONEY)
    w = int(c.tw("PEAK 422.1", 8)) + 12
    c.pill(380 - w, 62, "PEAK 422.1", HONEY)
    c.text(214, 114, "Median 3 | no-relax", 8, MUTED)
    c.text(214, 124, "TARGET 500 - 81%", 8, DIM)
    c.bar(214, 136, 166, 403.8 / 500.0, HONEY)

    cards = [
        (10, "256K CONTEXT", HONEY, ["--ctx 262144", "F16 KV 2x16GB"]),
        (139, "EASY INSTALL", GREEN, ["./install.sh", "serve/bench"]),
        (268, "OPEN + SAFE", BLUE, ["MIT source", "ECC on HBM"]),
    ]
    for x, title, col, lines in cards:
        c.card(x, 156, 122, 42)
        c.rect(x + 8, 164, 6, 6, fill=col)
        c.text(x + 20, 162, title, 8, col)
        c.text(x + 8, 176, lines[0], 8, TEXT)
        c.text(x + 8, 186, lines[1], 8, MUTED)

    c.card(10, 204, 380, 34, accent=BLUE)
    c.text(24, 208, "TRY IT ON YOUR V100", 8, HONEY)
    c.text(24, 218, "VideoBeeYT/BeeFast", 12, TEXT)
    c.text(380, 208, "Companion:", 8, GREEN, anchor="ra")
    c.text(380, 218, "UnderVolta", 8, GREEN, anchor="ra")

    c.text(10, 243, "experimental open-source Qwen4 engine for V100 / V100S (sm_70)", 8, DIM)
    return c.save(HERE / "px-discord.png")


# ---------------------------------------------------------------- architecture (400x250)
def architecture():
    c = PX(400, 250)
    c.rect(0, 0, 400, 3, fill=HONEY)
    c.bee(10, 12)
    c.text(34, 12, "How BeeFast works", 16, TEXT)
    c.text(10, 34, "One installer, one CLI, Qwen4 on Tesla V100", 8, MUTED)
    c.d.line([(10, 48), (390, 48)], fill=(64, 52, 22))

    steps = [
        ("1", "INSTALL", "install.sh", "build+cli", BLUE),
        ("2", "FETCH", "fetch", "get model", GREEN),
        ("3", "DOCTOR", "doctor", "check gpu", AMBER),
        ("4", "SERVE", "serve", "api+bench", HONEY),
    ]
    for i, (num, title, cmd, body, col) in enumerate(steps):
        x = 10 + i * 97
        c.card(x, 54, 92, 52)
        c.rect(x, 54, 92, 3, fill=col)
        c.rect(x + 6, 62, 12, 12, fill=CARD2)
        c.frame(x + 6, 62, 12, 12, col)
        c.text(x + 12, 68, num, 8, col, anchor="mm")
        c.text(x + 22, 64, title, 8, TEXT)
        c.text(x + 6, 80, cmd, 8, col)
        c.text(x + 6, 90, body, 8, MUTED)
        if i < 3:
            c.arrow(x + 93, 80, x + 97, MUTED)

    c.card(10, 112, 186, 78)
    c.text(20, 118, "INSIDE THE ENGINE", 8, HONEY)
    items = [
        ("VTQ QP arena decode", BLUE),
        ("FA2 dense + sparse", GREEN),
        ("cuBLAS grouped MoE", AMBER),
        ("DFlash2 speculative", HONEY),
    ]
    yy = 132
    for t, col in items:
        c.rect(20, yy + 2, 5, 5, fill=col)
        c.text(30, yy, t, 8, TEXT)
        yy += 12
    c.text(20, 180, "VoltaXceed + V100 opts", 8, DIM)

    c.card(204, 112, 186, 78)
    c.text(214, 118, "WHAT YOU NEED", 8, BLUE)
    items = [
        ("2x V100-16GB", GREEN),
        ("CUDA 12.9 + GCC13", BLUE),
        ("28 GB disk model", AMBER),
        ("16 GB RAM (tight)", HONEY),
    ]
    yy = 132
    for t, col in items:
        c.rect(214, yy + 2, 5, 5, fill=col)
        c.text(224, yy, t, 8, TEXT)
        yy += 12
    c.text(214, 180, "V100S untested", 8, DIM)

    c.rect(10, 196, 380, 34, fill=CARD2)
    c.frame(10, 196, 380, 34, (52, 44, 24))
    c.text(20, 202, "TESTED: 2x V100 200W ECC", 8, BLUE)
    c.text(380, 202, "UNDERVOLT +200/+200", 8, HONEY, anchor="ra")
    c.text(20, 214, "RESULTS: 8,148 / 403.8", 8, GREEN)
    c.text(380, 214, "NEXT: 500 DECODE", 8, HLIT, anchor="ra")

    c.text(10, 238, "github.com/VideoBeeYT/BeeFast", 8, MUTED)
    c.text(390, 238, "one-rig results", 8, DIM, anchor="ra")
    return c.save(HERE / "px-architecture.png")


if __name__ == "__main__":
    for fn in (banner, results, milestone, discord, architecture):
        print(fn())