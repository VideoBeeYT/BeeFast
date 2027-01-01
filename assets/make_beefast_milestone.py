#!/usr/bin/env python3
"""Generate a clean, bold BeeFast 8,000 tok/s prefill milestone image (PIL)."""
from pathlib import Path
import sys

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_beefast_results as base  # noqa: E402

OUT = HERE / "beefast-milestone.png"
LINK = "github.com/VideoBeeYT/BeeFast"


def check_mark(c, cx, cy, r, col):
    c.circle(cx, cy, r, fill=(16, 45, 40), outline=col, width=4)
    c.line(cx - r * 0.46, cy + r * 0.02, cx - r * 0.10, cy + r * 0.36, col, 6.5)
    c.line(cx - r * 0.10, cy + r * 0.36, cx + r * 0.52, cy - r * 0.38, col, 6.5)


def main():
    c = base.Canvas()

    # Header
    base.icon_bolt(c, 86, 78, 30)
    c.text(136, 28, "BeeFast", 64, "bold", base.TEXT)
    c.text(140, 108, "Qwen4-35B-A3B on 2x Tesla V100-16GB", 22, "regular", base.MUTED)
    c.pill_right(1540, 56, "MILESTONE UNLOCKED", base.AMBER, size=17, h=42, padx=20)
    c.line(60, 164, 1540, 164, base.BORDER, 1.6)

    # Hero card
    c.rrect_grad(80, 196, 1440, 500, (23, 45, 80), (13, 25, 47), outline=base.GOLD, r=30, width=2.4)
    c.rrect(80, 224, 10, 444, fill=base.AMBER, r=5, width=1)
    c.text(132, 226, "4,096-TOKEN PROMPT  |  WARM STEADY  |  PURE PREFILL", 17, "bold", base.BLUE)

    c.text(124, 270, "8,148", 250, "bold", base.TEXT)
    ux = 124 + c.text_w("8,148", 250, "bold") + 22
    c.text(ux, 418, "tok/s", 68, "bold", base.GREEN)
    c.text(132, 594, "4,096 tokens in 0.503 s", 40, "semibold", base.TEXT)

    check_mark(c, 1142, 376, 72, base.GREEN)
    c.text(1246, 318, "8,000", 64, "bold", base.GREEN)
    c.text(1246, 394, "BROKEN", 52, "bold", base.TEXT)
    c.text(1050, 498, "previous 6,055 tok/s  ->  +2,093 tok/s", 22, "semibold", base.GOLD)

    # One quiet stat row
    c.text(132, 654, "DECODE 403.8 tok/s", 19, "semibold", base.MUTED)
    c.text(430, 654, "|", 19, "regular", base.DIM)
    c.text(470, 654, "256K CONTEXT", 19, "semibold", base.MUTED)
    c.text(672, 654, "|", 19, "regular", base.DIM)
    c.text(712, 654, "OPEN SOURCE MIT", 19, "semibold", base.MUTED)
    c.text(1540, 654, "next token unchanged  |  0 failures", 18, "regular", base.MUTED, anchor="ra")

    # Link banner
    c.rrect_grad(80, 748, 1440, 150, (22, 44, 76), (14, 28, 52), outline=base.BLUE, r=28, width=2.2)
    c.rrect(80, 748, 10, 150, fill=base.AMBER, r=5, width=1)
    c.text(132, 780, "TRY IT ON YOUR V100", 16, "bold", base.AMBER)
    c.text(132, 810, LINK, 54, "bold", base.TEXT)
    c.text(1500, 804, "Star & Watch", 28, "bold", base.GREEN, anchor="ra")
    c.text(1500, 848, "tests + docs + one-command install", 18, "regular", base.MUTED, anchor="ra")

    # Footer
    c.text(80, 946, "BeeFast  |  experimental open-source Qwen4 engine for Tesla V100 / V100S (sm_70)",
           15, "regular", base.MUTED)
    c.text(1520, 946, "Companion safety: github.com/VideoBeeYT/UnderVolta",
           15, "regular", base.MUTED, anchor="ra")

    c.img.resize((base.W, base.H), Image.LANCZOS).save(OUT, optimize=True)
    print(str(OUT))


if __name__ == "__main__":
    main()
