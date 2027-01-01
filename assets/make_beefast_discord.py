#!/usr/bin/env python3
"""Generate a Discord-ready BeeFast announcement image with the GitHub link."""
from pathlib import Path
import sys

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_beefast_results as base  # noqa: E402

OUT = HERE / "beefast-discord.png"
LINK = "github.com/VideoBeeYT/BeeFast"
UNDER = "github.com/VideoBeeYT/UnderVolta"


def main():
    c = base.Canvas()

    # Header
    base.icon_bolt(c, 86, 78, 28)
    c.text(136, 30, "BeeFast", 62, "bold", base.TEXT)
    c.text(140, 106, "Qwen4-35B-A3B on 2x Tesla V100  -  now open source",
           22, "regular", base.MUTED)
    px = 1540
    for label, col in [("OPEN SOURCE", base.GREEN), ("2x V100-16GB", base.BLUE),
                       ("256K CONTEXT", base.AMBER)]:
        w = c.text_w(label, 13.5, "bold") + 28
        c.pill(px - w, 48, label, col)
        px -= w + 12
    c.line(60, 166, 1540, 166, base.BORDER, 1.6)

    # Prefill card
    c.rrect_grad(60, 196, 730, 310, (19, 36, 64), (14, 25, 46), outline=base.BORDER, r=22)
    c.rrect(60, 218, 6, 266, fill=base.BLUE, r=3, width=1)
    c.text(94, 220, "PREFILL", 17, "bold", base.BLUE)
    c.text(94, 246, "8,148", 96, "bold", base.TEXT)
    ux = 94 + c.text_w("8,148", 96, "bold") + 16
    c.text(ux, 302, "tok/s", 30, "bold", base.BLUE)
    c.text(94, 372, "4,096-token prompt in 0.503 s  |  4K test prompt", 18, "regular", base.MUTED)
    c.text(94, 414, "6,500 TARGET SMASHED (125%)", 13, "bold", base.DIM)
    c.text(706, 414, "125%", 13, "bold", base.BLUE, anchor="ra")
    base.progress_bar(c, 94, 438, 612, min(1.0, 8148.0 / 6500.0), base.BLUE)
    c.text(94, 462, "Dense-all Volta FA2  |  FP16 P2P wire  |  cuBLAS VTQ MoE",
           14.5, "regular", base.MUTED)

    # Decode card
    c.rrect_grad(810, 196, 730, 310, (19, 36, 64), (14, 25, 46), outline=base.BORDER, r=22)
    c.rrect(810, 218, 6, 266, fill=base.AMBER, r=3, width=1)
    c.text(844, 220, "DECODE", 17, "bold", base.AMBER)
    c.text(844, 246, "403.8", 96, "bold", base.TEXT)
    ux = 844 + c.text_w("403.8", 96, "bold") + 16
    c.text(ux, 302, "tok/s", 30, "bold", base.AMBER)
    c.pill_right(1510, 254, "PEAK 422.1", base.AMBER, h=32, size=14)
    c.text(844, 372, "Median of 3  |  strict --no-relax  |  DFlash2-B16 drafter",
           18, "regular", base.MUTED)
    c.text(844, 414, "TARGET 500 TOK/S", 13, "bold", base.DIM)
    c.text(1456, 414, "81%", 13, "bold", base.AMBER, anchor="ra")
    base.progress_bar(c, 844, 438, 612, 403.76 / 500.0, base.AMBER)
    c.text(844, 462, "E[tau] 9.68 (765 / 79)  |  TTFT 121 ms  |  PLE keeper resident",
           14.5, "regular", base.MUTED)

    # Feature row
    cards = [
        (60, "256K CONTEXT", base.AMBER, base.icon_wave, [
            "Serves with --ctx 262144 by default",
            "F16 KV (~4.4 GB budget) fits 2x16GB",
            "Override --ctx 256..1048576",
        ]),
        (568, "EASY INSTALL", base.GREEN, base.icon_stack, [
            "./install.sh  then  beefast fetch",
            "beefast serve  /  beefast bench all",
            "One-command setup + doctor + logs",
        ]),
        (1076, "OPEN + SAFE", base.BLUE, base.icon_chip, [
            "Source, tests, CI and quickstart docs",
            "Tesla V100 (sm_70) UnderVolta guard",
            "Per-card undervolt, ECC on, HBM stock",
        ]),
    ]
    for x, title, col, icon, lines in cards:
        c.rrect(x, 526, 464, 190, fill=base.CARD, outline=base.BORDER, r=20)
        c.circle(x + 50, 570, 25, fill=(20, 38, 62), outline=col, width=2)
        icon(c, x + 50, 570, 13.5, col)
        c.text(x + 90, 548, title, 16, "bold", col)
        yy = 598
        for i, ln in enumerate(lines):
            c.text(x + 28, yy, ln, 15.5, "semibold" if i == 0 else "regular",
                   base.TEXT if i == 0 else base.MUTED)
            yy += 30

    # Big link banner
    c.rrect_grad(60, 742, 1480, 154, (22, 44, 76), (14, 28, 52), outline=base.BLUE, r=24, width=2.2)
    c.rrect(60, 742, 8, 154, fill=base.AMBER, r=4, width=1)
    c.text(96, 764, "TRY IT ON YOUR V100", 15, "bold", base.AMBER)
    c.text(96, 794, LINK, 58, "bold", base.TEXT)
    c.text(100, 862, "Clone -> ./install.sh -> beefast serve", 18, "regular", base.MUTED)
    c.text(1500, 786, "Companion:", 15, "bold", base.GREEN, anchor="ra")
    c.text(1500, 812, UNDER, 20, "bold", base.GREEN, anchor="ra")
    c.text(1500, 846, "Tests + docs + CI included", 15, "regular", base.MUTED, anchor="ra")

    # Footer
    c.line(60, 930, 1540, 930, base.BORDER, 1.4)
    c.text(60, 948, "BeeFast  |  experimental open-source Qwen4 engine for Tesla V100 / V100S (sm_70)",
           14.5, "regular", base.MUTED)
    c.text(1540, 948, "Next: 6,500 prefill / 500 decode  -  currently 8,148 / 403.8  (6,000 broken!)",
           14.5, "semibold", base.GOLD, anchor="ra")

    c.img.resize((base.W, base.H), Image.LANCZOS).save(OUT, optimize=True)
    print(str(OUT))


if __name__ == "__main__":
    main()
