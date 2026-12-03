"""Compose the side-by-side frames: reference render | model render on top, LTR and liquid-shift curves below, 1920 x 1080.

    ~/miniforge3/envs/pw/bin/python tools/render/compare_compose.py REF_FRAMES WM_FRAMES CURVES.npz OUT_DIR --title "..."
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ref")
ap.add_argument("wm")
ap.add_argument("curves")
ap.add_argument("out")
ap.add_argument("--title", default="")
a = ap.parse_args()

INK, OURS, GRID = "#1f2b3d", "#2a78d6", "#d9dde3"
c = np.load(a.curves)
t = c["t"]
ltr_ref, ltr_wm = np.abs(c["ltr_ref"]), np.abs(c["ltr_wm"])
sh_ref, sh_wm = -c["shift_ref"][:, 1] * 100, -c["shift_wm"][:, 1] * 100   # toward the outside of the curve (right), cm
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def font(size, bold=False):
    for p in (f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf",):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


F_LAB, F_SUB, F_TITLE = font(26, True), font(19), font(20, True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": "#9aa3ad", "axes.labelcolor": INK,
                     "xtick.color": "#5b6573", "ytick.color": "#5b6573"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(19.2, 3.6), dpi=100)
fig.subplots_adjust(left=0.05, right=0.985, bottom=0.2, top=0.84, wspace=0.16)
for ax in (a1, a2):
    ax.set_xlim(0, 5)
    ax.grid(color=GRID, lw=0.8)
    ax.set_xlabel("time after the decision (s)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
a1.axhline(0.6, color="#b54a3c", lw=1.2, ls=(0, (5, 3)))
a1.text(0.04, 0.615, "rollover threshold τ = 0.6", color="#b54a3c", fontsize=11, va="bottom")
a1.set_ylim(0, 1.05)
a1.set_ylabel("load transfer |LTR|")
a1.set_title("Vehicle response the planner scores", loc="left", fontsize=14, color=INK, fontweight="bold")
lo, hi = min(sh_ref.min(), sh_wm.min()), max(sh_ref.max(), sh_wm.max())
a2.set_ylim(lo - 3, hi + 3)
a2.axhline(0, color="#9aa3ad", lw=0.8)
a2.set_ylabel("liquid shift, outward (cm)")
a2.set_title("Liquid's sideways centre-of-mass shift", loc="left", fontsize=14, color=INK, fontweight="bold")
lines = []
for ax, yr, yw in ((a1, ltr_ref, ltr_wm), (a2, sh_ref, sh_wm)):
    ax.plot(t, yr, color=INK, lw=1.0, alpha=0.18)
    ax.plot(t, yw, color=OURS, lw=1.0, alpha=0.25)
    lr, = ax.plot([], [], color=INK, lw=2.4, label="reference: PLiMB FLIP")
    lw, = ax.plot([], [], color=OURS, lw=2.4, label="ours: world-model prediction")
    cur = ax.axvline(0, color="#5b6573", lw=1.0)
    lines.append((lr, lw, cur, yr, yw))
a1.legend(loc="upper left", frameon=False, fontsize=12, ncol=2, bbox_to_anchor=(0.0, 1.0))
a2.legend(loc="upper left", frameon=False, fontsize=12, ncol=2, bbox_to_anchor=(0.0, 1.0))


def label(img, text, sub, colour):
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, img.width, 76], fill=(255, 255, 255, 215))
    d.rectangle([0, 0, 8, 76], fill=colour)
    d.text((24, 9), text, font=F_LAB, fill=colour)
    d.text((24, 44), sub, font=F_SUB, fill=(70, 80, 95))


N = len(sorted(Path(a.ref).glob("rgb_*.png")))
for i in range(N):
    for lr, lw, cur, yr, yw in lines:
        lr.set_data(t[:i + 1], yr[:i + 1])
        lw.set_data(t[:i + 1], yw[:i + 1])
        cur.set_xdata([t[i], t[i]])
    fig.canvas.draw()
    chart = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
    L = Image.open(Path(a.ref) / f"rgb_{i:04d}.png").convert("RGB")
    R = Image.open(Path(a.wm) / f"rgb_{i:04d}.png").convert("RGB")
    label(L, "Reference · PLiMB FLIP simulation", "offline: two-way coupled liquid, ~12 s per decision", (31, 43, 61))
    label(R, "Ours · world-model prediction", "online: no fluid simulation, liquid estimated (one sloshing mode)", (42, 120, 214))
    canvas = Image.new("RGB", (1920, 1080), "white")
    canvas.paste(L, (0, 0))
    canvas.paste(R, (960, 0))
    canvas.paste(chart, (0, 720))
    d = ImageDraw.Draw(canvas)
    d.line([(960, 0), (960, 720)], fill="white", width=4)
    if a.title:
        tw = d.textlength(a.title, font=F_TITLE)
        d.rectangle([960 - tw / 2 - 14, 690, 960 + tw / 2 + 14, 720], fill="white")
        d.text((960 - tw / 2, 693), a.title, font=F_TITLE, fill=(31, 43, 61))
    canvas.save(out / f"rgb_{i:04d}.png")
print("composed", N, "frames ->", out)
