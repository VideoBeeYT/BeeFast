#!/usr/bin/env python3
"""Generate the BeeFast 6,000 tok/s prefill milestone showcase image (PIL)."""
from pathlib import Path
import sys

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_beefast_results as base  # noqa: E402

OUT = HERE / "beefast-milestone.png"
LINK = "github.com/VideoBeeYT/BeeFast"


def check_mark(c, cx, cy, r, col):
    c.circle(cx, cy, r, fill=(16, 45, 40), outline=col, width=3)
    c.poly([(cx - r * 0.48, cy + r * 0.02), (cx - r * 0.10, cy + r * 0.38),
            (cx + r * 0.52, cy - r * 0.40)], fill=None, outline=col)
    # thick check strokes
    c.line(cx - r * 0.48, cy + r * 0.02, cx - r * 0.10, cy + r * 0.38, col, 4.2)
    c.line(cx - r * 0.10, cy + r * 0.38, cx + r * 0.52, cy - r * 0.40, col, 4.2)


def main():
    c = base.Canvas()

    # Header
    base.icon_bolt(c, 82, 72, 26)
    c.text(126, 24, "BeeFast", 56, "bold", base.TEXT)
    c.text(130, 94, "MILESTONE: 6,000 TOK/S PREFILL SHATTERED", 19, "bold", base.AMBER)
    px = 1540
    for label, col in [("6,055 TOK/S", base.GREEN), ("2x V100-16GB", base.BLUE),
                       ("OPEN SOURCE", base.AMBER)]:
        w = c.text_w(label, 13.5, "bold") + 28
        c.pill(px - w, 48, label, col)
        px -= w + 12
    c.line(60, 150, 1540, 150, base.BORDER, 1.6)

    # Hero card
    c.rrect_grad(60, 172, 1480, 400, (22, 43, 76), (13, 25, 47), outline=base.GOLD, r=26, width=2.0)
    c.rrect(60, 198, 8, 348, fill=base.AMBER, r=4, width=1)
    c.text(104, 196, "4K WARM PREFILL  -  MEASURED ON 2x TESLA V100-PCIE-16GB (sm_70)",
           16.5, "bold", base.BLUE)
    c.text(100, 226, "6,055", 188, "bold", base.TEXT)
    ux = 100 + c.text_w("6,055", 188, "bold") + 18
    c.text(ux, 332, "tok/s", 52, "bold", base.GREEN)
    c.pill_right(1500, 214, "NEW RECORD", base.GREEN, size=15.5, h=36)
    c.text(106, 452, "4,096 tokens in 0.676 s   |   previous 5,907 tok/s (0.693 s)   |   +148 tok/s",
           24, "semibold", base.TEXT)
    c.text(106, 500, "TARGET 6,000: SMASHED", 16, "bold", base.GREEN)
    c.text(1016, 500, "NEXT: 6,500 TOK/S (93%)", 16, "bold", base.AMBER, anchor="ra")
    # progress bar to 6500 with 6000 marker
    bx, by, bw, bh = 106, 526, 910, 16
    c.rrect(bx, by, bw, bh, fill=(17, 31, 55), outline=base.BORDER, r=bh / 2, width=1.2)
    fill_w = bw * (6055.0 / 6500.0)
    c.rrect(bx, by, fill_w, bh, fill=(38, 166, 142), outline=base.GREEN, r=bh / 2, width=1.2)
    tx = bx + bw * (6000.0 / 6500.0)
    c.line(tx, by - 8, tx, by + bh + 8, base.GOLD, 2.4)
    c.text(tx - 8, by + bh + 11, "6,000 target", 12.5, "bold", base.GOLD, anchor="ra")
    c.text(bx + bw, by + bh + 11, "6,500", 12.5, "bold", base.AMBER, anchor="ra")
    check_mark(c, 1118, 340, 50, base.GREEN)
    c.text(1182, 300, "6,000", 42, "bold", base.GREEN)
    c.text(1182, 352, "BROKEN", 34, "bold", base.TEXT)
    c.text(1118, 414, "next token 23683 unchanged  |  0 failures", 15.5, "semibold", base.MUTED)
    c.text(1118, 444, "P1+P2+P3 prefill patches (P4-P6 off)", 15.5, "regular", base.MUTED)

    # Left card: what changed
    c.rrect_grad(60, 590, 730, 262, (19, 36, 64), (14, 25, 46), outline=base.BORDER, r=22)
    c.rrect(60, 612, 6, 218, fill=base.BLUE, r=3, width=1)
    c.text(96, 608, "WHAT WON THE RACE", 18, "bold", base.BLUE)
    bullets = [
        ("P1", "Direct FP16 attention output  -  skips FP32 + pack round-trip"),
        ("P2", "Fused VTQ gate+up+SiLU  -  wires the existing dead kernel"),
        ("P3", "RS+inject + HC norm fused  -  one hyper pass instead of two"),
        ("A/B", "P4 AG overlap / P5 2-head FA2 / P6 FFN overlap were slower; off"),
    ]
    yy = 650
    for tag, txt in bullets:
        col = base.GREEN if tag != "A/B" else base.AMBER
        c.pill(94, yy - 2, tag, col, size=12.5, h=25, padx=10)
        c.text(166, yy, txt, 18, "regular", base.TEXT)
        yy += 43
    c.text(96, 820, "\"V100 has trash engines\"  ->  6,055 tok/s later.", 17, "semibold", base.GOLD)

    # Right card: still on the board
    c.rrect_grad(810, 590, 730, 262, (19, 36, 64), (14, 25, 46), outline=base.BORDER, r=22)
    c.rrect(810, 612, 6, 218, fill=base.AMBER, r=3, width=1)
    c.text(846, 608, "STILL ON THE BOARD", 18, "bold", base.AMBER)
    lines = [
        ("DECODE", "403.8 median / 422.1 peak tok/s  (target 500)", base.TEXT, base.MUTED),
        ("SPEC", "E[tau] 9.68  |  TTFT 121 ms  |  DFlash2-B16", base.TEXT, base.MUTED),
        ("CONTEXT", "256K verified  |  1M streaming mode in progress", base.TEXT, base.MUTED),
        ("SAFETY", "UnderVolta +200/+200  |  ECC on  |  HBM stock", base.TEXT, base.MUTED),
        ("ROADMAP", "6,500 prefill  -  500 decode  -  1M  -  vision", base.AMBER, base.MUTED),
    ]
    yy = 650
    for tag, txt, col, _ in lines:
        c.text(846, yy, tag + ":", 16.5, "bold", col)
        c.text(964, yy, txt, 16.5, "regular", base.TEXT if tag != "ROADMAP" else base.AMBER)
        yy += 39

    # Bottom banner
    c.rrect_grad(60, 870, 1480, 86, (22, 44, 76), (14, 28, 52), outline=base.BLUE, r=22, width=2.0)
    c.rrect(60, 870, 8, 86, fill=base.AMBER, r=4, width=1)
    c.text(96, 886, "TRY IT ON YOUR V100", 13.5, "bold", base.AMBER)
    c.text(96, 908, LINK, 33, "bold", base.TEXT)
    c.text(1500, 892, "Star & Watch on GitHub  -  tests, docs, one-command install", 18, "semibold", base.GREEN, anchor="ra")
    c.text(1500, 922, "Companion safety: github.com/VideoBeeYT/UnderVolta", 15, "regular", base.MUTED, anchor="ra")

    c.text(60, 972, "BeeFast  |  experimental open-source Qwen4-35B-A3B engine for Tesla V100 / V100S (sm_70)",
           13.5, "regular", base.MUTED)
    c.text(1540, 972, "4,096-token prompt  |  warm steady  |  next token unchanged",
           13.5, "regular", base.MUTED, anchor="ra")

    c.img.resize((base.W, base.H), Image.LANCZOS).save(OUT, optimize=True)
    print(str(OUT))


if __name__ == "__main__":
    main()
