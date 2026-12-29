#!/usr/bin/env python3
"""Generate BeeFast architecture / quickstart map (assets/architecture.png)."""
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

OUT = Path(__file__).resolve().parent / "architecture.png"
FONT_DIRS = [Path(r"C:\Windows\Fonts"), Path("/usr/share/fonts/truetype/dejavu"),
             Path("/usr/share/fonts/truetype/liberation")]
FONT_FILES = {
    "bold": ["segoeuib.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"],
    "regular": ["segoeui.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"],
    "mono": ["consola.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"],
    "monob": ["consolab.ttf", "DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf"],
}
_cache = {}
_paths = {}


def _path(kind):
    if kind not in _paths:
        found = None
        for d in FONT_DIRS:
            for n in FONT_FILES[kind]:
                p = d / n
                if p.exists():
                    found = str(p)
                    break
            if found:
                break
        _paths[kind] = found
    return _paths[kind]


def font(kind, size):
    k = (kind, round(size, 2))
    if k not in _cache:
        p = _path(kind)
        _cache[k] = ImageFont.truetype(p, int(round(size * S))) if p else ImageFont.load_default()
    return _cache[k]


def wrap(d, s, kind, size, maxw):
    f = font(kind, size)
    out = []
    for para in s.split("\n"):
        words = para.split()
        if not words:
            out.append("")
            continue
        cur = words[0]
        for w in words[1:]:
            t = cur + " " + w
            if d.textlength(t, font=f) / S <= maxw:
                cur = t
            else:
                out.append(cur)
                cur = w
        out.append(cur)
    return out


img = Image.new("RGB", (W * S, H * S), BG0)
d = ImageDraw.Draw(img)
for y in range(H * S):
    t = y / (H * S - 1)
    col = tuple(int(BG0[i] * (1 - t) + BG1[i] * t) for i in range(3))
    d.line([(0, y), (W * S, y)], fill=col)
for gx in range(60, W, 80):
    d.line([(gx * S, 0), (gx * S, H * S)], fill=GRID, width=1)
for gy in range(60, H, 80):
    d.line([(0, gy * S), (W * S, gy * S)], fill=GRID, width=1)


def sc(v):
    return int(round(v * S))


def rrect(x, y, w, h, fill=CARD, outline=BORDER, r=18, width=2):
    d.rounded_rectangle([sc(x), sc(y), sc(x + w), sc(y + h)], radius=sc(r), fill=fill,
                        outline=outline, width=max(1, sc(width)))


def text(x, y, s, size=18, kind="regular", fill=TEXT, anchor="la"):
    d.text((sc(x), sc(y)), s, font=font(kind, size), fill=fill, anchor=anchor)


def para(x, y, s, maxw, size=16, kind="regular", fill=MUTED, lh=None):
    lh = lh or size * 1.38
    for i, ln in enumerate(wrap(d, s, kind, size, maxw)):
        text(x, y + i * lh, ln, size, kind, fill)
    return len(wrap(d, s, kind, size, maxw)) * lh


def pill(x, y, label, col=BLUE, size=14, h=30, padx=14, anchor="la"):
    tw = d.textlength(label, font=font("bold", size)) / S
    w = tw + padx * 2
    if anchor == "ra":
        x -= w
    elif anchor == "ma":
        x -= w / 2
    d.rounded_rectangle([sc(x), sc(y), sc(x + w), sc(y + h)], radius=sc(h / 2),
                        fill=(22, 46, 68), outline=col, width=sc(1.5))
    text(x + w / 2, y + h / 2, label, size, "bold", col, anchor="mm")
    return w


def arrow(x1, y, x2, col=MUTED):
    d.line([(sc(x1), sc(y)), (sc(x2 - 4), sc(y))], fill=col, width=sc(2))
    d.polygon([(sc(x2), sc(y)), (sc(x2 - 10), sc(y - 7)), (sc(x2 - 10), sc(y + 7))], fill=col)


# header
cx, cy = 88, 78
d.rounded_rectangle([sc(cx - 26), sc(cy - 28), sc(cx + 26), sc(cy + 28)], radius=sc(14),
                    fill=(20, 42, 70), outline=BLUE, width=sc(3))
d.polygon([(sc(cx + 4), sc(cy - 20)), (sc(cx - 13), sc(cy + 3)), (sc(cx - 1), sc(cy + 3)),
           (sc(cx - 6), sc(cy + 21)), (sc(cx + 14), sc(cy - 4)), (sc(cx + 1), sc(cy - 4))],
          fill=AMBER)
text(136, 32, "How BeeFast works", 62, "bold", TEXT)
text(140, 108, "One installer, one CLI, Qwen4-35B-A3B speculative inference on Tesla V100 / V100S",
     23, "regular", MUTED)
pill(W - 60, 52, "V100 + V100S (sm_70)", AMBER, anchor="ra")
pill(W - 60 - 270, 52, "MIT + fork additions", PURPLE, anchor="ra")
pill(W - 60 - 548, 52, "UNDER ACTIVE DEVELOPMENT", GREEN, anchor="ra")
d.line([(sc(60), sc(166)), (sc(W - 60), sc(166))], fill=BORDER, width=sc(2))

# top flow steps
steps = [
    ("1", "Install", "Clone and run ./install.sh", "Builds the V100 sm_70 binary and installs the beefast CLI.", BLUE),
    ("2", "Fetch assets", "beefast fetch", "Downloads model shards + DFlash2-B16 drafter, or point to your own paths.", GREEN),
    ("3", "Check host", "beefast doctor", "Verifies CUDA, build, GPUs, model files, assets and PLE residency.", PURPLE),
    ("4", "Serve or bench", "beefast serve / bench", "Start the local HTTP API or reproduce prefill/decode benchmarks.", AMBER),
]
sx, sw, sgap, sy, sh = 60, 355, 20, 192, 156
for i, (num, title, cmd, body, col) in enumerate(steps):
    x = sx + i * (sw + sgap)
    rrect(x, sy, sw, sh)
    rrect(x, sy, sw, 6, fill=col, r=3, width=1)
    d.ellipse([sc(x + 18), sc(sy + 20), sc(x + 56), sc(sy + 58)], fill=(20, 40, 66), outline=col, width=sc(2))
    text(x + 37, sy + 39, num, 20, "bold", col, anchor="mm")
    text(x + 70, sy + 20, title, 21, "bold", TEXT)
    text(x + 70, sy + 50, cmd, 15, "monob", col)
    para(x + 20, sy + 82, body, sw - 40, size=14.5, kind="regular", fill=MUTED, lh=19)
    if i < 3:
        arrow(x + sw + 4, sy + sh / 2, x + sw + sgap - 4, MUTED)

# middle left: runtime architecture
mx, my, mw, mh = 60, 380, 740, 382
rrect(mx, my, mw, mh)
text(mx + 24, my + 18, "Inside the engine", 25, "bold", TEXT)
text(mx + 24, my + 54, "Upstream VoltaXceed + BeeFast V100 optimizations", 15.5, "regular", MUTED)
items = [
    ("Model loader", "Qwen4 GGUF/VTQ reader; PLE table mapped from shard 2 (11.52 GB) in host RAM, not VRAM.", BLUE),
    ("VTQ compute", "QP arena + Volta direct decode bridge, fused hc3 experts, GDN norm fusion, QSA all-fuse.", GREEN),
    ("Prefill", "Volta FA2 dense + sparse attention, cuBLAS grouped MoE, TP-EP 2 P2P stage link, --opt-in pf_hi.", PURPLE),
    ("Speculative decode", "DFlash2-B16 drafter, block size 16, 64K draft vocabulary; greedy/lossless --no-relax mode.", AMBER),
    ("Host glue", "Scalar Xeon path, optional PLE keeper warms and mlock()s shard 2 in page cache.", BLUE),
]
iy = my + 94
for title, body, col in items:
    d.ellipse([sc(mx + 26), sc(iy + 7), sc(mx + 40), sc(iy + 21)], fill=col)
    text(mx + 54, iy, title, 17, "bold", col)
    h = para(mx + 54, iy + 24, body, mw - 84, size=14.5, kind="regular", fill=TEXT, lh=19)
    iy += 24 + h + 8

# middle right: assets / hardware
rx, rw = 840, 700
rrect(rx, my, rw, mh)
text(rx + 24, my + 18, "What you need", 25, "bold", TEXT)
text(rx + 24, my + 54, "Runtime assets and supported hardware", 15.5, "regular", MUTED)
chunks = [
    ("Model (VTQ 1.1, 4.0 bpw)", "Swift-Qwen4-35B-A3B: shard 1 core 17.95 GB + shard 2 PLE 11.52 GB (~28 GB disk).", GREEN),
    ("Drafter", "DFlash2-B16 directory (~790 MB) + qwen4_ko_vocab64k_ids.txt (block 16).", GREEN),
    ("Host requirements", "Linux x86_64, CUDA 12.9, CMake 3.24+, Ninja, GCC/G++ 13, gold linker, Python 3, 16 GB host RAM (tight).", BLUE),
    ("GPUs", "2x Tesla V100-16GB (tested). V100S 32GB is sm_70 but UNTESTED - validate yourself; HBM clocks never changed.", AMBER),
]
cy2 = my + 94
for title, body, col in chunks:
    d.ellipse([sc(rx + 26), sc(cy2 + 7), sc(rx + 40), sc(cy2 + 21)], fill=col)
    text(rx + 54, cy2, title, 17, "bold", col)
    h = para(rx + 54, cy2 + 24, body, rw - 84, size=14.5, kind="regular", fill=TEXT, lh=19)
    cy2 += 24 + h + 10

# bottom band: safety / rig / status
by = 788
rrect(60, by, 1480, 108, fill=(15, 29, 50), outline=BORDER, r=18)
cols = [
    ("TESTED RIG", "2x V100-16GB, SM 1380, HBM 877 stock, 200 W cap, ECC on, 85% fans", BLUE),
    ("UNDERVOLT SAFETY", "UnderVolta +200/+100; 300 s soak passed (GPU1 failed +300 soak)", AMBER),
    ("CURRENT RESULTS", "4,895 tok/s prefill / 403.8 median decode - targets 6,000/500 not yet reached", GREEN),
]
for i, (lab, desc, col) in enumerate(cols):
    x = 86 + i * 488
    text(x, by + 16, lab, 13.5, "bold", col)
    para(x, by + 40, desc, 456, size=14.5, kind="regular", fill=TEXT, lh=19)

text(60, 946, "github.com/VideoBeeYT/BeeFast  |  Under active development  |  Results from one rig", 16, "regular", MUTED)
text(W - 60, 946, "BeeFast project  |  Upstream MIT + fork additions", 16, "bold", (240, 196, 92), anchor="ra")

img.resize((W, H), Image.LANCZOS).save(OUT, optimize=True)
print(OUT)
