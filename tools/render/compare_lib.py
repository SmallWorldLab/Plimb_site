"""Shared pieces of the side-by-side builders: log layout, road placement, splines, and a liquid drawn from a centre-of-mass shift."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

NAMES = ["x", "y", "yaw", "roll", "pitch", "vx", "vy", "r", "ltr", "load_min", "e_y", "e_v", "s", "steer", "throttle", "brake",
         "w0", "w1", "w2", "w3"]
IX = {n: i for i, n in enumerate(NAMES)}
T60 = np.arange(1, 301) / 60          # log row i is the state after policy step i (60 Hz)


def road(Q):
    """Placement on a plan's road (1 m polyline, extended 30 m straight backwards): ``at(s) -> (xy, heading)``, ``project(xy) -> (s, d)``."""
    t0 = (Q[1] - Q[0]) / np.linalg.norm(Q[1] - Q[0])
    Q = np.concatenate([Q[0] + np.arange(-30, 0)[:, None] * t0, Q])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    sp = np.r_[0, np.cumsum(seg)]
    hd = np.unwrap(np.arctan2(np.diff(Q[:, 1]), np.diff(Q[:, 0])))

    def at(s):
        x, y = np.interp(s, sp, Q[:, 0]), np.interp(s, sp, Q[:, 1])
        h = np.interp(s, 0.5 * (sp[1:] + sp[:-1]), hd)
        return np.stack([x, y], -1), h

    def project(p):
        j = min(int(np.argmin(((Q - p) ** 2).sum(1))), len(Q) - 2)
        t = (Q[j + 1] - Q[j]) / seg[j]
        s = sp[j] + float(np.dot(p - Q[j], t))
        c, h = at(s)
        return s, float(np.dot(p - c, np.array([-np.sin(h), np.cos(h)])))
    return at, project


def spline(t_knots, y_knots, t):
    return CubicSpline(t_knots, y_knots, axis=0, bc_type="natural")(t)


def label_offsets(log, paths):
    """Per plan: road position minus the path follower's progress label ``s`` (t >= 0.5 s), the label's convention [K]."""
    out = []
    for j in range(log.shape[1]):
        _, project = road(paths[j])
        out.append(np.mean([project(log[i, j, :2])[0] - log[i, j, IX["s"]] for i in range(30, 300, 6)]))
    return np.array(out)


def predicted_log(ref0, ref1, path, c_label, t_knots, s, e_y, roll_deg, v, ltr, st, t_prior=None, epsi=None, steer=None):
    """A 60 Hz log of a predicted truck. Knots at T0 (the shared start, from the start state ``st`` and the T0 pose) and the
    model's output times. ``s``: the follower's progress label, converted to road position with ``c_label``. Pitch 0."""
    at, project = road(path)
    s_start, d_start = project(ref0 - (ref1 - ref0))              # the T0 pose: one step before the first logged row
    tk = np.r_[0, t_knots]
    S = spline(tk, np.r_[s_start, c_label + s], T60)
    d = d_start + spline(tk, np.r_[st[6], e_y], T60) - st[6]
    roll = np.deg2rad(spline(tk, np.r_[np.rad2deg(st[3]), roll_deg], T60))
    V = spline(tk, np.r_[st[0], v], T60)
    L = spline(tk, np.r_[ltr[0], ltr], T60) if ltr is not None else 0 * T60
    tp = np.r_[0, t_prior] if t_prior is not None else None
    E = spline(tp, np.r_[st[7], epsi], T60) if epsi is not None else 0 * T60
    St = spline(tp, np.r_[st[8], steer], T60) if steer is not None else 0 * T60
    c, h = at(S)
    xy = c + np.stack([-np.sin(h), np.cos(h)], -1) * d[:, None]
    log = np.zeros((300, len(NAMES)))
    log[:, IX["x"]], log[:, IX["y"]], log[:, IX["yaw"]] = xy[:, 0], xy[:, 1], h + E
    log[:, IX["roll"]], log[:, IX["vx"]], log[:, IX["ltr"]] = roll, V, L
    log[:, IX["steer"]], log[:, IX["s"]], log[:, IX["e_y"]] = St, S, d
    return log


class ModeSurface:
    """A liquid drawn from its centre-of-mass shift: the tank's first sloshing mode (half a sine across each axis) with the
    amplitudes that give that shift, clipped at the floor and lid with the volume kept. Closed mesh, faces inward as the
    marching-cubes FLIP meshes."""

    def __init__(self, tank, eps=0.004, nx=49, ny=41):
        self.L, self.W, self.H, self.D = (float(x) for x in tank)
        self.eps, self.nx, self.ny = eps, nx, ny
        xs = np.linspace(-self.L / 2 + eps, self.L / 2 - eps, nx)
        ys = np.linspace(-self.W / 2 + eps, self.W / 2 - eps, ny)
        self.GX, self.GY = np.meshgrid(xs, ys, indexing="ij")
        self.MX, self.MY = np.sin(np.pi * self.GX / self.L), np.sin(np.pi * self.GY / self.W)

    def heights(self, ax, ay):
        f = lambda c: np.clip(self.D + c + ax * self.MX + ay * self.MY, 0, self.H - self.eps).mean() - self.D
        c = brentq(f, -3 * self.H, 3 * self.H)
        return np.clip(self.D + c + ax * self.MX + ay * self.MY, self.eps, self.H - self.eps)

    def com(self, z):
        v = z.sum()
        return (self.GX * z).sum() / v, (self.GY * z).sum() / v

    def surface(self, dx, dy):
        g = np.array([dx / self.L, dy / self.W]) * np.pi**2 * self.D / 2   # unclipped: shift = 2 a A / (pi^2 D) on an axis of length a
        mag = np.hypot(dx, dy)
        if mag < 1e-5:
            return self.heights(0.0, 0.0)
        d = g / np.linalg.norm(g)
        fit = lambda m: np.hypot(*self.com(self.heights(*(m * d)))) - mag
        hi = np.linalg.norm(g)
        while fit(hi) < 0 and hi < 50:
            hi *= 1.5
        m = brentq(fit, 0.0, hi) if fit(hi) > 0 else hi
        return self.heights(*(m * d))

    def mesh(self, z):
        nx, ny, n = self.nx, self.ny, self.nx * self.ny
        top = np.stack([self.GX, self.GY, z], -1).reshape(-1, 3)
        bot = np.stack([self.GX, self.GY, np.full_like(z, self.eps)], -1).reshape(-1, 3)
        V = np.concatenate([top, bot])
        idx = np.arange(n).reshape(nx, ny)
        a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
        F = [np.stack([a, b, c], 1), np.stack([a, c, d], 1), np.stack([a + n, c + n, b + n], 1), np.stack([a + n, d + n, c + n], 1)]
        for ring in (idx[:, 0], idx[-1, :], idx[::-1, -1], idx[0, ::-1]):
            p, q = ring[:-1], ring[1:]
            F += [np.stack([p, p + n, q + n], 1), np.stack([p, q + n, q], 1)]
        return V.astype(np.float16), np.ascontiguousarray(np.concatenate(F)[:, ::-1]).astype(np.int32)

    def write(self, out_dir, shifts):
        """One mesh per 60 Hz frame from shifts [300, 2] (tank frame, m), as ``f{i:04d}_t00.npz``."""
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, (dx, dy) in enumerate(shifts):
            V, F = self.mesh(self.surface(dx, dy))
            np.savez_compressed(out_dir / f"f{i:04d}_t00.npz", v=V, f=F)
