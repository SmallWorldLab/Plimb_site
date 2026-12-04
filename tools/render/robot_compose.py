"""Compose the delivery-robot frames: the render, a title card, and the wheel load transfer of the same route with the liquid
simulated (two-way coupled) and frozen (rigid payload), with a moving cursor.

    ~/miniforge3/envs/pw/bin/python tools/render/robot_compose.py FRAMES_DIR ROUTE_COUPLED.npz ROUTE_FROZEN.npz OUT_DIR
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("frames")
ap.add_argument("coupled")
ap.add_argument("frozen")
ap.add_argument("out")
a = ap.parse_args()

INK, OURS, RIGID = "#1f2b3d", "#2a78d6", "#5b6573"
Zc, Zf = np.load(a.coupled), np.load(a.frozen)
meta = json.loads(str(Zc["meta"]))
dt, every = float(meta["dt"]), int(meta["capture_every"])
t = Zc["t"]
lc, lf = np.abs(Zc["ltr"][:, 0]), np.abs(Zf["ltr"][:, 0])
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)


def font(size, bold=False):
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf", size)
    except OSError:
        return ImageFont.load_default()


F_T, F_S = font(30, True), font(20)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": "#9aa3ad", "axes.labelcolor": INK,
                     "xtick.color": "#5b6573", "ytick.color": "#5b6573"})
fig = plt.figure(figsize=(7.6, 3.1), dpi=100)
fig.patch.set_alpha(0.0)
ax = fig.add_axes([0.1, 0.19, 0.86, 0.66])
ax.set_facecolor((1, 1, 1, 0))
ax.set_xlim(0, t[-1])
ax.set_ylim(0, 1.4)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.grid(color="#e3e6ea", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_xlabel("time (s)")
ax.set_ylabel("|load transfer|")
ax.set_title("Left–right wheel load transfer, same route", loc="left", fontsize=13.5, color=INK, fontweight="bold")
ax.plot(t, lc, color=OURS, lw=1.0, alpha=0.2)
ax.plot(t, lf, color=RIGID, lw=1.0, alpha=0.2)
l1, = ax.plot([], [], color=OURS, lw=2.2, label=f"liquid simulated, two-way (peak {lc.max():.2f})")
l2, = ax.plot([], [], color=RIGID, lw=2.0, ls=(0, (4, 2)), label=f"liquid frozen, rigid payload (peak {lf.max():.2f})")
cur = ax.axvline(0, color="#5b6573", lw=1.0)
ax.legend(loc="upper left", frameon=False, fontsize=11, ncol=1, borderaxespad=0.2)


def card(img, box, alpha=225):
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle(box, 14, fill=(255, 255, 255, alpha))
    return d


frames = sorted(Path(a.frames).glob("rgb_*.png"))
for i, fp in enumerate(frames):
    k = min(max(i * every - 1, 0), len(t) - 1)
    l1.set_data(t[:k + 1], lc[:k + 1])
    l2.set_data(t[:k + 1], lf[:k + 1])
    cur.set_xdata([t[k], t[k]])
    fig.canvas.draw()
    chart = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba())
    im = Image.open(fp).convert("RGBA")
    d = card(im, (28, 26, 900, 132))
    d.rectangle([28, 40, 35, 118], fill=OURS)
    d.text((52, 38), "Delivery robot with an open water tank", font=F_T, fill=INK)
    d.text((52, 84), "PLiMB: FLIP liquid two-way coupled with a Newton rigid body · half speed", font=F_S, fill=(70, 80, 95))
    cx, cy = 34, im.height - chart.height - 34
    card(im, (cx - 6, cy - 6, cx + chart.width + 6, cy + chart.height + 6))
    im.alpha_composite(chart, (cx, cy))
    im.convert("RGB").save(OUT / f"rgb_{i:04d}.png")
print("composed", len(frames), "frames ->", OUT)
