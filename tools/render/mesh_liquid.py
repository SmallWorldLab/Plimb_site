"""FLIP particles -> liquid surface meshes, one per truck and frame, in the tank frame (x forward, y left, z up,
origin at the tank-floor centre). Shepard-normalised Gaussian splat on a grid, then marching cubes at half the
interior density, so the surface meets the walls instead of shrinking away from them.

    ~/miniforge3/envs/pw/bin/python tools/render/mesh_liquid.py CAPTURE.npz OUT_DIR [--every 2] [--h 0.012] [--sigma 0.022]

CAPTURE.npz is a PLiMB capture (``teaser_capture.py``: particles [F, N, P, 3], tank [L, W, H, depth]) or, with
--single KEY, a single-truck ``flip_truck.py`` file (KEY_frames [F, P, 3]). Writes OUT_DIR/f{frame:04d}_t{truck:02d}.npz
(v float16 [V, 3], f int32 [T, 3]).
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

ap = argparse.ArgumentParser()
ap.add_argument("capture")
ap.add_argument("out")
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--h", type=float, default=0.012)
ap.add_argument("--sigma", type=float, default=0.022)
ap.add_argument("--single", default="", help="key prefix of a single-truck flip_truck.py file, e.g. flip3d")
ap.add_argument("--tank", default="1.2,1.0,1.0", help="L,W,H for --single files")
ap.add_argument("--frames", default="", help="first,last frame (inclusive) to mesh")
ap.add_argument("--jobs", type=int, default=24)
ap.add_argument("--trucks", default="", help="comma-separated truck indices to mesh (default: all)")
a = ap.parse_args()

if a.single:
    Z = np.load(a.capture, mmap_mode="r")
    PART = Z[f"{a.single}_frames"]
    TANK = [float(x) for x in a.tank.split(",")]
    SINGLE = True
else:
    Z = np.load(a.capture)
    PART = Z["particles"]
    TANK = list(Z["tank"][:3])
    SINGLE = False
L, W, H = TANK
h, sig = a.h, a.sigma
pad = int(np.ceil(3 * sig / h)) + 1
nx, ny, nz = int(round(L / h)), int(round(W / h)), int(round(H / h))
lo = np.array([-L / 2, -W / 2, 0.0]) - pad * h
shape = (nx + 2 * pad, ny + 2 * pad, nz + 2 * pad)
mask = np.zeros(shape, np.float32)
mask[pad:pad + nx, pad:pad + ny, pad:pad + nz] = 1.0
norm = gaussian_filter(mask, sig / h, mode="constant")
inside = mask > 0
EPS = 0.004  # keep the surface a few mm inside the shell


def mesh(points):
    p = np.asarray(points, np.float32)
    idx = np.floor((p - lo) / h).astype(int)
    idx = np.clip(idx, [pad, pad, pad], [pad + nx - 1, pad + ny - 1, pad + nz - 1])
    g = np.zeros(shape, np.float32)
    np.add.at(g, (idx[:, 0], idx[:, 1], idx[:, 2]), 1.0)
    rho = gaussian_filter(g, sig / h, mode="constant")
    rho = np.where(inside, rho / np.maximum(norm, 1e-6), 0.0)
    ref = np.percentile(rho[inside & (rho > 0.05 * rho.max())], 70)
    v, f, _, _ = marching_cubes(rho, level=0.5 * ref, step_size=1, allow_degenerate=False)
    v = v * h + lo + 0.5 * h
    v = np.clip(v, [-L / 2 + EPS, -W / 2 + EPS, EPS], [L / 2 - EPS, W / 2 - EPS, H - EPS])
    return v.astype(np.float16), f.astype(np.int32)


def job(args):
    fr, k = args
    dst = Path(a.out) / f"f{fr:04d}_t{k:02d}.npz"
    if dst.exists():
        return
    pts = PART[fr] if SINGLE else PART[fr, k]
    v, f = mesh(pts)
    np.savez_compressed(dst, v=v, f=f)


if __name__ == "__main__":
    os.makedirs(a.out, exist_ok=True)
    F = PART.shape[0]
    f0, f1 = (int(x) for x in a.frames.split(",")) if a.frames else (0, F - 1)
    K = 1 if SINGLE else PART.shape[1]
    ks = [int(x) for x in a.trucks.split(",")] if a.trucks else list(range(K))
    todo = [(fr, k) for fr in range(f0, f1 + 1, a.every) for k in ks]
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, _ in enumerate(ex.map(job, todo, chunksize=4)):
            if i % 200 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    print("done", len(todo), "meshes ->", a.out)
