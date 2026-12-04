"""Compose the cargo-robot frames: the render, a title card, and each cargo's centre-of-mass shift from rest (from the
simulated particles: FLIP for the liquids, MPM for the soil) with the turn and the stop marked, a moving cursor.

    ~/miniforge3/envs/pw/bin/python tools/render/cargo_compose.py FRAMES_DIR ROUTE.npz OUT_DIR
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
ap.add_argument("route")
ap.add_argument("out")
a = ap.parse_args()

INK = "#1f2b3d"
COL = {"water": "#2a78d6", "oil": "#2b2723", "soil": "#9a5b22"}
NAME = {"water": "water", "oil": "heavy oil", "soil": "soil"}
Z = np.load(a.route)
meta = json.loads(str(Z["meta"]))
every, t = int(meta["capture_every"]), Z["t"]
lc = Z["liquid_com"].astype(np.float64)
shift = np.linalg.norm(lc[:, :, :2] - lc[:1, :, :2], axis=-1) * 100           # cm, horizontal, from the settled start
cargos = meta["cargos"]
tm = meta["times"]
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
fig = plt.figure(figsize=(7.6, 3.2), dpi=100)
fig.patch.set_alpha(0.0)
ax = fig.add_axes([0.09, 0.18, 0.88, 0.66])
ax.set_facecolor((1, 1, 1, 0))
ax.set_xlim(0, t[-1])
top = shift.max() * 1.45
ax.set_ylim(0, top)
ax.grid(color="#e3e6ea", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
t_turn0, t_turn1, t_stop = tm["turn"], tm["turn"] + meta["turn"], tm["stop"]
t_stop1 = t_stop + meta["speed"] / meta["brake"]
for x0, x1, lab in ((t_turn0, t_turn1, "turn"), (t_stop, t_stop1, "stop")):
    ax.axvspan(x0, x1, color="#eef1f4", zorder=0)
    ax.text((x0 + x1) / 2, top * 0.97, lab, ha="center", va="top", fontsize=11, color="#5b6573")
ax.set_xlabel("time (s)")
ax.set_ylabel("cm")
ax.set_title("Cargo's centre of mass: shift from rest", loc="left", fontsize=13.5, color=INK, fontweight="bold")
lines = []
for w, c in enumerate(cargos):
    ax.plot(t, shift[:, w], color=COL[c], lw=1.0, alpha=0.18)
    ln, = ax.plot([], [], color=COL[c], lw=2.2, label=f"{NAME[c]} ({meta['M'][w]:.0f} kg)")
    lines.append((ln, shift[:, w]))
cur = ax.axvline(0, color="#5b6573", lw=1.0)
ax.legend(loc="upper left", frameon=False, fontsize=11, ncol=3, bbox_to_anchor=(0.0, 0.88))


def card(img, box, alpha=225):
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle(box, 14, fill=(255, 255, 255, alpha))
    return d


frames = sorted(Path(a.frames).glob("rgb_*.png"))
for i, fp in enumerate(frames):
    k = min(max(i * every - 1, 0), len(t) - 1)
    for ln, y in lines:
        ln.set_data(t[:k + 1], y[:k + 1])
    cur.set_xdata([t[k], t[k]])
    fig.canvas.draw()
    chart = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba())
    im = Image.open(fp).convert("RGBA")
    d = card(im, (28, 26, 1040, 132))
    d.rectangle([28, 40, 35, 118], fill=(232, 160, 12))
    d.text((52, 38), "Cargo robots on a construction site", font=F_T, fill=INK)
    d.text((52, 84), "Two-way coupled cargo · water, heavy oil: PLiMB FLIP · soil: Newton granular MPM · half speed", font=F_S, fill=(70, 80, 95))
    cx, cy = im.width - chart.width - 30, im.height - chart.height - 30
    card(im, (cx - 6, cy - 6, cx + chart.width + 6, cy + chart.height + 6))
    im.alpha_composite(chart, (cx, cy))
    im.convert("RGB").save(OUT / f"rgb_{i:04d}.png")
print("composed", len(frames), "frames ->", OUT)
