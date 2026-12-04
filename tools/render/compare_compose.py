"""Compose the side-by-side frames: reference render | model render on top, below the LTR curves the planner scores (peaks marked)
and each side's verdict on the plan against the rollover threshold, 1920 x 1080. The liquid's centre-of-mass shift is not charted:
the paper scores the vehicle response, and the drawn liquid is only the model's one-mode estimate.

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
TAU = 0.6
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
fig = plt.figure(figsize=(19.2, 3.6), dpi=100)
a1 = fig.add_axes([0.05, 0.2, 0.6, 0.64])
a2 = fig.add_axes([0.74, 0.2, 0.24, 0.64])
a1.set_xlim(0, 5)
a1.grid(color=GRID, lw=0.8)
a1.set_xlabel("time after the decision (s)")
for s_ in ("top", "right"):
    a1.spines[s_].set_visible(False)
    a2.spines[s_].set_visible(False)
top = max(1.05, max(ltr_ref.max(), ltr_wm.max()) + 0.12)
a1.axhline(TAU, color="#b54a3c", lw=1.2, ls=(0, (5, 3)))
a1.text(0.04, TAU + 0.015, f"rollover threshold τ = {TAU}", color="#b54a3c", fontsize=11, va="bottom")
a1.set_ylim(0, top)
a1.set_ylabel("load transfer |LTR|")
a1.set_title("Vehicle response the planner scores", loc="left", fontsize=14, color=INK, fontweight="bold")
a1.plot(t, ltr_ref, color=INK, lw=1.0, alpha=0.18)
a1.plot(t, ltr_wm, color=OURS, lw=1.0, alpha=0.25)
lr, = a1.plot([], [], color=INK, lw=2.4, label="reference: PLiMB FLIP")
lw, = a1.plot([], [], color=OURS, lw=2.4, label="ours: world-model prediction")
cur = a1.axvline(0, color="#5b6573", lw=1.0)
a1.legend(loc="upper left", frameon=False, fontsize=12, ncol=2, bbox_to_anchor=(0.0, 1.0))
peaks = []
jr, jw = int(ltr_ref.argmax()), int(ltr_wm.argmax())
close = abs(t[jr] - t[jw]) < 0.8                                   # labels side by side: earlier peak's to the left
for y, col, j in ((ltr_ref, INK, jr), (ltr_wm, OURS, jw)):
    ha = ("right" if j <= (jw if j == jr else jr) else "left") if close else "center"
    m, = a1.plot([], [], "o", color=col, ms=7, zorder=5)
    tx = a1.text(t[j] + {"right": -0.06, "left": 0.06, "center": 0}[ha], y[j] + 0.035, f"peak {y[j]:.2f}", color=col, fontsize=11.5,
                 ha=ha, va="bottom", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    tx.set_visible(False)
    peaks.append((j, m, tx, y))
# verdict: peak |LTR| of the plan against the threshold
vals = [ltr_ref.max(), ltr_wm.max()]
yy = [1, 0]
a2.barh(yy, vals, color=[INK, OURS], height=0.5)
a2.axvline(TAU, color="#b54a3c", lw=1.2, ls=(0, (5, 3)))
a2.set_yticks(yy)
a2.set_yticklabels(["Reference", "Ours"], fontsize=12)
a2.set_xlim(0, top + 0.45)
a2.set_xticks(np.arange(0, top + 0.01, 0.2))
a2.set_ylim(-0.6, 1.6)
a2.set_xlabel("peak |LTR| on this plan")
a2.set_title("Verdict on this plan", loc="left", fontsize=14, color=INK, fontweight="bold")
for y, v in zip(yy, vals):
    a2.text(v + 0.02, y, f"{v:.2f}  {'unsafe' if v >= TAU else 'safe'}", va="center", fontsize=12.5, color=INK, fontweight="bold")

def label(img, text, sub, colour):
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, img.width, 76], fill=(255, 255, 255, 215))
    d.rectangle([0, 0, 8, 76], fill=colour)
    d.text((24, 9), text, font=F_LAB, fill=colour)
    d.text((24, 44), sub, font=F_SUB, fill=(70, 80, 95))


N = len(sorted(Path(a.ref).glob("rgb_*.png")))
for i in range(N):
    lr.set_data(t[:i + 1], ltr_ref[:i + 1])
    lw.set_data(t[:i + 1], ltr_wm[:i + 1])
    cur.set_xdata([t[i], t[i]])
    for j, m, tx, y in peaks:
        m.set_data([t[j]], [y[j]]) if i >= j else m.set_data([], [])
        tx.set_visible(i >= j)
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
