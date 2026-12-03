"""Compose the four-way frames, 1920 x 1080: reference | ours | rigid payload | Qi pendulum on top (crops of 960 x 720 renders),
LTR curves and each model's scored verdict on the plan below.

    ~/miniforge3/envs/pw/bin/python tools/render/compare_compose4.py CMP_DIR OUT_DIR --scored ref=0.634,ours=0.694,rigid=0.573,qi=0.540
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cmp")
ap.add_argument("out")
ap.add_argument("--scored", required=True, help="peak LTR of this plan as scored (calibrated), per side")
ap.add_argument("--title", default="")
ap.add_argument("--tau", type=float, default=0.6)
a = ap.parse_args()

C = Path(a.cmp)
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
INK = "#1f2b3d"
SIDES = [  # key, colour, label, subtitle
    ("ref", INK, "Reference · PLiMB FLIP", "offline, two-way coupled liquid"),
    ("ours", "#2a78d6", "Ours", "liquid state estimated + correction"),
    ("rigid", "#6250d6", "Rigid payload", "vehicle simulation, liquid frozen"),
    ("qi", "#eb6834", "Qi et al. pendulum", "published low-order slosh model"),
]
scored = dict(kv.split("=") for kv in a.scored.split(","))
scored = {k: float(v) for k, v in scored.items()}
cv = np.load(C / "curves.npz")
t = cv["t"]


def font(size, bold=False):
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf", size)
    except OSError:
        return ImageFont.load_default()


F_LAB, F_SUB, F_TITLE = font(22, True), font(15), font(20, True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": "#9aa3ad", "axes.labelcolor": INK,
                     "xtick.color": "#5b6573", "ytick.color": "#5b6573"})
fig = plt.figure(figsize=(19.2, 5.04), dpi=100)
a1 = fig.add_axes([0.045, 0.15, 0.53, 0.72])
a2 = fig.add_axes([0.66, 0.15, 0.32, 0.72])
a1.set_xlim(0, 5)
ys = [np.abs(cv[f"ltr_{k}"]) for k, *_ in SIDES]
a1.set_ylim(0, max(0.8, max(y.max() for y in ys) + 0.08))
a1.grid(color="#e3e6ea", lw=0.8)
for s in ("top", "right"):
    a1.spines[s].set_visible(False)
    a2.spines[s].set_visible(False)
a1.axhline(a.tau, color="#b54a3c", lw=1.2, ls=(0, (5, 3)))
a1.text(0.04, a.tau + 0.012, f"rollover threshold τ = {a.tau}", color="#b54a3c", fontsize=11, va="bottom")
a1.set_xlabel("time after the decision (s)")
a1.set_ylabel("load transfer |LTR|")
a1.set_title("Predicted vehicle response on this plan", loc="left", fontsize=14, color=INK, fontweight="bold")
live = []
for (k, col, lab, _), y in zip(SIDES, ys):
    a1.plot(t, y, color=col, lw=1.0, alpha=0.18)
    ln, = a1.plot([], [], color=col, lw=2.6 if k in ("ref", "ours") else 2.0, label=lab)
    live.append((ln, y))
cur = a1.axvline(0, color="#5b6573", lw=1.0)
a1.legend(loc="upper left", frameon=False, fontsize=12, ncol=4)
# verdicts as scored: peak LTR after each model's calibration shift; safe -> the planner may pick it
names = [lab for _, _, lab, _ in SIDES]
vals = [scored[k] for k, *_ in SIDES]
yy = np.arange(len(SIDES))[::-1]
a2.barh(yy, vals, color=[c for _, c, _, _ in SIDES], height=0.56)
a2.axvline(a.tau, color="#b54a3c", lw=1.2, ls=(0, (5, 3)))
a2.set_yticks(yy)
a2.set_yticklabels(names, fontsize=12)
a2.set_xlim(0.3, max(vals) + 0.2)
a2.set_xlabel("peak |LTR| on this plan, as scored")
a2.set_title("Each model's verdict on this plan", loc="left", fontsize=14, color=INK, fontweight="bold")
for y, v, (k, *_) in zip(yy, vals, SIDES):
    if k == "ref":
        txt = "unsafe" if v >= a.tau else "safe"
    else:
        txt = "flags it unsafe" if v >= a.tau else "calls it safe → picks it"
    a2.text(v + 0.008, y, f"{v:.2f}  {txt}", va="center", fontsize=12, color=INK)


def label(img, text, sub, colour):
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, img.width, 62], fill=(255, 255, 255, 220))
    d.rectangle([0, 0, 7, 62], fill=colour)
    d.text((18, 7), text, font=F_LAB, fill=colour)
    d.text((18, 38), sub, font=F_SUB, fill=(70, 80, 95))


def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


N = len(sorted((C / "r_ref").glob("rgb_*.png")))
for i in range(N):
    for ln, y in live:
        ln.set_data(t[:i + 1], y[:i + 1])
    cur.set_xdata([t[i], t[i]])
    fig.canvas.draw()
    chart = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
    canvas = Image.new("RGB", (1920, 1080), "white")
    for j, (k, col, lab, sub) in enumerate(SIDES):
        im = Image.open(C / f"r_{k}" / f"rgb_{i:04d}.png").convert("RGB").crop((60, 0, 660, 720)).resize((480, 576), Image.LANCZOS)
        label(im, lab, sub, hexrgb(col))
        canvas.paste(im, (480 * j, 0))
    d = ImageDraw.Draw(canvas)
    for j in (1, 2, 3):
        d.line([(480 * j, 0), (480 * j, 576)], fill="white", width=4)
    if a.title:
        tw = d.textlength(a.title, font=F_TITLE)
        d.rectangle([960 - tw / 2 - 14, 546, 960 + tw / 2 + 14, 576], fill="white")
        d.text((960 - tw / 2, 549), a.title, font=F_TITLE, fill=hexrgb(INK))
    canvas.paste(chart, (0, 576))
    canvas.save(OUT / f"rgb_{i:04d}.png")
print("composed", N, "frames ->", OUT)
