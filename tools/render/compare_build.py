"""Side-by-side inputs: the PLiMB FLIP reference and the world model's prediction of the same plan, as single-truck captures that
``scene.py`` renders unchanged, plus the model's liquid as meshes.

    ~/miniforge3/envs/pw/bin/python tools/render/compare_build.py REF_CLONE.npz WM.npz FRAC.npy MESH_REF_DIR OUT_DIR --plans 0,9

REF_CLONE.npz: the reference re-run with the scored start state (``run_plans_capture``: run-up in FLIP, the source's state cloned to
every plan at T0, particles of every truck for 5 s). WM.npz: the world model's outputs for the same rows (series at 10 Hz, prior
trajectory at 20 Hz, start state). FRAC.npy: the ROM's sloshing-mass fractions (x, y).

Reference side: the logged pose of the plan's truck and its FLIP surface (MESH_REF_DIR, ``mesh_liquid.py``), unchanged.
Model side, from the model's outputs only (no reference value after T0 enters):
  pose  - progress ``s`` and lateral error ``e_y`` placed on the plan's road from the shared T0 pose. ``s`` is the path
          follower's progress label, which runs behind the road position by a convention offset; it is converted with the
          mean offset of the other plans' references (never the plan shown);
          heading = road heading + the prior's heading error; roll from the predicted series; pitch 0 (not predicted);
  liquid - the ROM's modal state ``q`` from the prior. Its centre-of-mass shift is ``frac * q`` per axis; drawn as the first
          sloshing mode of the tank (half a sine across each axis) with the amplitudes that give that shift (clipped at the floor
          and lid, volume kept).
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

ap = argparse.ArgumentParser()
ap.add_argument("ref")
ap.add_argument("wm")
ap.add_argument("frac")
ap.add_argument("mesh_ref")
ap.add_argument("out")
ap.add_argument("--plans", default="0,9")
a = ap.parse_args()

NAMES = ["x", "y", "yaw", "roll", "pitch", "vx", "vy", "r", "ltr", "load_min", "e_y", "e_v", "s", "steer", "throttle", "brake",
         "w0", "w1", "w2", "w3"]
IX = {n: i for i, n in enumerate(NAMES)}
Z = np.load(a.ref, mmap_mode="r")
Kp = int(Z["Kp"])
LOG = np.array(Z["log"][Kp:Kp + 300]).astype(np.float64)       # [300, 11, 20], step i at t = (i + 1) / 60
PATHS = np.array(Z["path"]).astype(np.float64)
TANK = np.array(Z["tank"]).astype(np.float64)                     # L, W, H, depth
Wm = np.load(a.wm)
SN, PN = list(Wm["series_names"]), list(Wm["prior_names"])
FRAC = np.load(a.frac)
T60 = np.arange(1, 301) / 60
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)


def road(Q):
    t0 = (Q[1] - Q[0]) / np.linalg.norm(Q[1] - Q[0])          # extend straight backwards: the truck starts before the plan's road
    Q = np.concatenate([Q[0] + np.arange(-30, 0)[:, None] * t0, Q])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    sp = np.r_[0, np.cumsum(seg)]
    hd = np.unwrap(np.arctan2(np.diff(Q[:, 1]), np.diff(Q[:, 0])))

    def at(s):
        x, y = np.interp(s, sp, Q[:, 0]), np.interp(s, sp, Q[:, 1])
        h = np.interp(s, 0.5 * (sp[1:] + sp[:-1]), hd)
        return np.stack([x, y], -1), h

    def project(p):
        j = int(np.argmin(((Q - p) ** 2).sum(1)))
        j = min(j, len(Q) - 2)
        t = (Q[j + 1] - Q[j]) / seg[j]
        s = sp[j] + float(np.dot(p - Q[j], t))
        c, h = at(s)
        n = np.array([-np.sin(h), np.cos(h)])
        return s, float(np.dot(p - c, n))
    return at, project


def spline(t_knots, y_knots, t):
    return CubicSpline(t_knots, y_knots, axis=0, bc_type="natural")(t)


# ------------------------------------------------------------------------------------------------ the model's liquid surface
L_, W_, H_, D_ = TANK
EPS = 0.004
NX, NY = 49, 41
XS, YS = np.linspace(-L_ / 2 + EPS, L_ / 2 - EPS, NX), np.linspace(-W_ / 2 + EPS, W_ / 2 - EPS, NY)
GX, GY = np.meshgrid(XS, YS, indexing="ij")


MODE_X, MODE_Y = np.sin(np.pi * GX / L_), np.sin(np.pi * GY / W_)   # first sloshing mode of a rectangular tank, per axis


def heights(ax, ay):
    """Surface z = D + ax sin(pi x / L) + ay sin(pi y / W) (+ c), clipped to the tank, c keeping the liquid volume."""
    f = lambda c: np.clip(D_ + c + ax * MODE_X + ay * MODE_Y, 0, H_ - EPS).mean() - D_
    c = brentq(f, -3 * H_, 3 * H_)
    return np.clip(D_ + c + ax * MODE_X + ay * MODE_Y, EPS, H_ - EPS)


def com(z):
    v = z.sum()
    return (GX * z).sum() / v, (GY * z).sum() / v


def surface_for(dx, dy):
    """First-mode amplitudes whose clipped, volume-kept surface puts the centre of mass at (dx, dy)."""
    g = np.array([dx / L_, dy / W_]) * np.pi**2 * D_ / 2   # unclipped: shift = 2 a A / (pi^2 D) along an axis of length a
    mag = np.hypot(dx, dy)
    if mag < 1e-5:
        return heights(0.0, 0.0)
    d = g / np.linalg.norm(g)
    fit = lambda m: np.hypot(*com(heights(*(m * d)))) - mag
    hi = np.linalg.norm(g)
    while fit(hi) < 0 and hi < 50:
        hi *= 1.5
    m = brentq(fit, 0.0, hi) if fit(hi) > 0 else hi
    return heights(*(m * d))


def liquid_mesh(z):
    """Closed mesh: top heightfield, floor, four walls."""
    top = np.stack([GX, GY, z], -1).reshape(-1, 3)
    bot = np.stack([GX, GY, np.full_like(z, EPS)], -1).reshape(-1, 3)
    V = np.concatenate([top, bot])
    n = NX * NY
    idx = np.arange(n).reshape(NX, NY)
    F = []
    a_, b_, c_, d_ = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    F += [np.stack([a_, b_, c_], 1), np.stack([a_, c_, d_], 1)]                       # top, normal up
    F += [np.stack([a_ + n, c_ + n, b_ + n], 1), np.stack([a_ + n, d_ + n, c_ + n], 1)]  # floor, normal down
    for ring in (idx[:, 0], idx[-1, :], idx[::-1, -1], idx[0, ::-1]):                 # walls, counter-clockwise seen from above
        p, q = ring[:-1], ring[1:]
        F += [np.stack([p, p + n, q + n], 1), np.stack([p, q + n, q], 1)]
    return V.astype(np.float16), np.ascontiguousarray(np.concatenate(F)[:, ::-1]).astype(np.int32)   # inward, as marching cubes' FLIP meshes


# ------------------------------------------------------------------------------------------------ build
def label_offset(j):
    """Road position minus the follower's progress label ``s`` for plan j's reference (t >= 0.5 s): the label's convention."""
    at_j, project_j = road(PATHS[j])
    rows = range(30, 300, 6)
    return np.mean([project_j(LOG[i, j, :2])[0] - LOG[i, j, IX["s"]] for i in rows])


OFFS = np.array([label_offset(j) for j in range(LOG.shape[1])])
print("label offset per plan (m):", OFFS.round(3))

for k in (int(x) for x in a.plans.split(",")):
    c_k = float(np.delete(OFFS, k).mean())                        # from the other plans only
    at, project = road(PATHS[k])
    ref = LOG[:, k].copy()
    # reference capture: the logged truck, unchanged
    cap = dict(ids=np.array([339 + k]), log=ref[:, None].astype(np.float32), log_names=np.array(NAMES), path=PATHS[k:k + 1].astype(np.float32),
               vref=np.array(Z["vref"][k:k + 1]), step_dt=1 / 60, load="slosh", tank=TANK)
    np.savez(OUT / f"ref_p{k}.npz", **cap)
    (OUT / f"mesh_ref_p{k}").mkdir(exist_ok=True, parents=True)
    for i in range(300):
        dst = OUT / f"mesh_ref_p{k}" / f"f{i:04d}_t00.npz"
        if not dst.exists():
            dst.symlink_to(Path(a.mesh_ref).resolve() / f"f{i:04d}_t{k:02d}.npz")

    # model: knots at T0 (the shared start) and at its own output times
    st, ser, tr = Wm["st"][k], Wm["series"][k], Wm["traj"][k]
    s_start, d_start = project(ref[0, :2] - (ref[1, :2] - ref[0, :2]))   # the T0 pose (one step before the first logged row)
    t10, t20 = np.r_[0, np.arange(1, 51) * 0.1], np.r_[0, np.arange(1, 101) * 0.05]
    s = spline(t10, np.r_[s_start, c_k + ser[:, SN.index("s")]], T60)
    d = d_start + spline(t10, np.r_[st[6], ser[:, SN.index("e_y")]], T60) - st[6]
    roll = np.deg2rad(spline(t10, np.r_[np.rad2deg(st[3]), ser[:, SN.index("roll")]], T60))
    v = spline(t10, np.r_[st[0], ser[:, SN.index("v")]], T60)
    ltr = spline(t10, np.r_[ref[0, IX["ltr"]], Wm["ltr"][k]], T60)   # t = 0 knot: the observed LTR at T0
    epsi = spline(t20, np.r_[st[7], tr[:, PN.index("e_psi")]], T60)
    steer = spline(t20, np.r_[st[8], tr[:, PN.index("steer")]], T60)
    c, h = at(s)
    n = np.stack([-np.sin(h), np.cos(h)], -1)
    xy = c + n * d[:, None]
    mlog = np.zeros_like(ref)
    mlog[:, IX["x"]], mlog[:, IX["y"]], mlog[:, IX["yaw"]] = xy[:, 0], xy[:, 1], h + epsi
    mlog[:, IX["roll"]], mlog[:, IX["pitch"]], mlog[:, IX["vx"]] = roll, 0.0, v
    mlog[:, IX["ltr"]], mlog[:, IX["steer"]], mlog[:, IX["s"]], mlog[:, IX["e_y"]] = ltr, steer, s, d
    cap = dict(cap, log=mlog[:, None].astype(np.float32))
    np.savez(OUT / f"wm_p{k}.npz", **cap)

    q = spline(t20, np.r_[[Wm["modal0"][k][:2]], tr[:, [PN.index("q0"), PN.index("q1")]]], T60)
    shift = q * FRAC[None, :2]
    md = OUT / f"mesh_wm_p{k}"
    md.mkdir(exist_ok=True)
    for i in range(300):
        V, F = liquid_mesh(surface_for(*shift[i]))
        np.savez_compressed(md / f"f{i:04d}_t00.npz", v=V, f=F)
    np.savez(OUT / f"curves_p{k}.npz", t=T60, ltr_ref=ref[:, IX["ltr"]], ltr_wm=ltr, roll_ref=ref[:, IX["roll"]], roll_wm=roll,
             shift_wm=shift, gap_xy=np.linalg.norm(xy - ref[:, :2], axis=1))
    print(f"plan {k}: start gap {np.linalg.norm(xy[0] - ref[0, :2]):.3f} m, end gap {np.linalg.norm(xy[-1] - ref[-1, :2]):.2f} m, "
          f"peak LTR ref {np.abs(ref[:, IX['ltr']]).max():.3f} model {np.abs(ltr).max():.3f}, max |shift| {np.abs(shift).max(0).round(3)}")
