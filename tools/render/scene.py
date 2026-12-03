"""Render a PLiMB capture in Isaac Sim (RTX path tracing): the trucks, their IBC totes and the FLIP liquid surfaces.

PLiMB itself runs on Isaac Lab's kit-less Newton backend and has no renderer. This script replays a capture
(``teaser_capture.py``: per-step truck poses of every world, FLIP particles meshed by ``mesh_liquid.py``) on a USD
stage in Isaac Sim 5.1 and writes one PNG per frame.

    CUDA_VISIBLE_DEVICES=1 $ISAACSIM/python.sh tools/render/scene.py SHOT OUT_DIR --capture CAPTURE.npz --meshes MESH_DIR
        [--res 1920x1080] [--spp 64] [--frames A,B] [--step 1] [--assets DIR]

SHOT: hero | bedcam | bullet | chase | still (see SHOTS below). The eleven worlds of the capture share one start state
and one road; the render lays them out on parallel lanes (Frenet offset from the road's centre line), sorted by peak
load-transfer ratio, and tints each liquid by that peak (red: above tau = 0.6). Illustrative only.
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("shot")
ap.add_argument("out")
ap.add_argument("--capture", required=True)
ap.add_argument("--meshes", required=True)
ap.add_argument("--assets", default=os.environ.get("PLIMB_RENDER_ASSETS", "assets_render"))
ap.add_argument("--res", default="1920x1080")
ap.add_argument("--spp", type=int, default=64)
ap.add_argument("--frames", default="")
ap.add_argument("--step", type=int, default=1)
ap.add_argument("--dome", type=float, default=1000.0)
ap.add_argument("--exposure", type=float, default=0.0, help="camera exposure offset (stops)")
ap.add_argument("--debug", default="", help="comma list: sun, repcam")
ap.add_argument("--tint", type=float, default=None, help="colour every liquid and trail as this peak LTR instead of its own (side-by-side comparisons)")
ap.add_argument("--realtime", action="store_true", help="RaytracedLighting instead of path tracing (previews)")
a = ap.parse_args()
W, H = (int(x) for x in a.res.split("x"))

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": W, "height": H, "anti_aliasing": 3})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.commands  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt  # noqa: E402

ASSETS = Path(a.assets)
DOME = a.dome
TEX = Path(a.out) / "_tex"
TEX.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------------------------- data
Z = np.load(a.capture)
LOG = Z["log"].astype(np.float64)          # [T, K, 20]: x y yaw roll pitch vx vy r ltr ... s ...
NAMES = list(Z["log_names"])
T, K = LOG.shape[:2]
DT = float(Z["step_dt"])
PATH = Z["path"][0].astype(np.float64)
LTR = np.abs(LOG[:, :, NAMES.index("ltr")])
PEAK = LTR.max(0)
TINT = PEAK if a.tint is None else np.full(K, a.tint)
TAU = 0.6
order = np.argsort(PEAK)                     # lane 0 = lowest peak LTR
LANE_W = 4.0
lane_of = np.empty(K, int)
lane_of[order] = np.arange(K)
lane_d = (K - 1) / 2 * LANE_W - lane_of * LANE_W   # + = left of the road (inside of the left-hand curve)

# dense centre line, extended straight backwards
seg = np.linalg.norm(np.diff(PATH, axis=0), axis=1)
s_path = np.r_[0, np.cumsum(seg)]
t0 = (PATH[1] - PATH[0]) / seg[0]
ds = 0.25
S_GRID = np.arange(-60.0, s_path[-1], ds)
CX = np.where(S_GRID[:, None] < 0, PATH[0] + S_GRID[:, None] * t0, 0)
inside = S_GRID >= 0
CX[inside] = np.stack([np.interp(S_GRID[inside], s_path, PATH[:, j]) for j in range(2)], -1)
# the road is a 1 m polyline: smooth it (Gaussian, sigma 2 m) so its tangent, and every lane offset from it, has no kinks
_r = int(3 * 2.0 / ds)
_k = np.exp(-0.5 * (np.arange(-_r, _r + 1) * ds / 2.0) ** 2)
_k /= _k.sum()
_pad = np.concatenate([CX[:1] - (np.arange(_r, 0, -1) * ds)[:, None] * t0, CX,
                       CX[-1:] + (np.arange(1, _r + 1) * ds)[:, None] * (CX[-1] - CX[-2]) / ds])
CX = np.stack([np.convolve(_pad[:, c], _k, mode="valid") for c in range(2)], -1)
TG = np.gradient(CX, axis=0)
TG /= np.linalg.norm(TG, axis=1, keepdims=True)
NM = np.stack([-TG[:, 1], TG[:, 0]], -1)


def frame_at(s):
    """Centre-line point, tangent and normal at arc length s, interpolated (not snapped to the grid)."""
    p = np.array([np.interp(s, S_GRID, CX[:, 0]), np.interp(s, S_GRID, CX[:, 1])])
    tg = np.array([np.interp(s, S_GRID, TG[:, 0]), np.interp(s, S_GRID, TG[:, 1])])
    tg /= np.linalg.norm(tg)
    return p, tg, np.array([-tg[1], tg[0]])


def frenet(xy):
    """Continuous (s, d) of a point: nearest grid point, then projected onto the local tangent."""
    i = int(np.argmin(np.sum((CX - xy) ** 2, axis=1)))
    s = S_GRID[i] + float(np.dot(xy - CX[i], TG[i]))
    for _ in range(2):
        p, tg, nm = frame_at(s)
        s += float(np.dot(xy - p, tg))
    p, tg, nm = frame_at(s)
    return s, float(np.dot(xy - p, nm))


def lane_pose(k, i):
    """World pose (x, y, yaw, roll, pitch) of truck k at step i, moved onto its lane."""
    x, y, yaw, roll, pitch = LOG[i, k, :5]
    s, d = frenet(np.array([x, y]))
    p, _, nm = frame_at(s)
    p = p + nm * (d + lane_d[k])
    return p[0], p[1], yaw, roll, pitch


POSE = np.array([[lane_pose(k, i) for k in range(K)] for i in range(T)])   # [T, K, 5]
SPIN = np.cumsum(LOG[:, :, NAMES.index("vx")] * DT, axis=0) / 0.38          # wheel angle [rad]

# ----------------------------------------------------------------------------------------------- stage
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
world = UsdGeom.Xform.Define(stage, "/World")
_mat_cache = {}


def material(name, mdl, **inputs):
    path = f"/World/Looks/{name}"
    if path in _mat_cache:
        return _mat_cache[path]
    omni.kit.commands.execute("CreateMdlMaterialPrim", mtl_url=f"{mdl}.mdl", mtl_name=mdl, mtl_path=path)
    sh = UsdShade.Shader(stage.GetPrimAtPath(f"{path}/Shader"))
    for k, v in inputs.items():
        if isinstance(v, bool):
            sh.CreateInput(k, Sdf.ValueTypeNames.Bool).Set(v)
        elif isinstance(v, (int, float)):
            sh.CreateInput(k, Sdf.ValueTypeNames.Float).Set(float(v))
        elif isinstance(v, str):
            sh.CreateInput(k, Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(v))
        elif len(v) == 2:
            sh.CreateInput(k, Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*v))
        else:
            sh.CreateInput(k, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*v))
    m = UsdShade.Material(stage.GetPrimAtPath(path))
    _mat_cache[path] = m
    return m


def bind(prim, m):
    UsdShade.MaterialBindingAPI.Apply(prim.GetPrim() if hasattr(prim, "GetPrim") else prim).Bind(
        m, UsdShade.Tokens.strongerThanDescendants)


def mesh_prim(path, v, f, n=None, st=None, mat=None):
    m = UsdGeom.Mesh.Define(stage, path)
    set_mesh(m, v, f, n)
    m.CreateSubdivisionSchemeAttr().Set("none")
    if st is not None:
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(st, np.float32)))
    if mat is not None:
        bind(m, mat)
    return m


def set_mesh(m, v, f, n=None):
    v = np.ascontiguousarray(v, np.float32)
    f = np.ascontiguousarray(f, np.int32)
    m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v))
    m.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(f), f.shape[1], np.int32)))
    m.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(f.reshape(-1)))
    if n is not None:
        m.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(n, np.float32)))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    lo, hi = v.min(0), v.max(0)
    m.GetExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*lo.tolist()), Gf.Vec3f(*hi.tolist())]))


def no_shadow(m):
    """Refractive bodies: the path tracer has no caustics, so their shadows would be black; RTX skips them with this primvar."""
    UsdGeom.PrimvarsAPI(m).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    return m


def vertex_normals(v, f):
    v = v.astype(np.float32)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for j in range(3):
        np.add.at(n, f[:, j], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def xform_prim(path):
    x = UsdGeom.Xform.Define(stage, path)
    op = x.AddTransformOp()
    return x, op


def mat4(R, t):
    # USD matrices act on row vectors: rows 0-2 are the rotated basis vectors, row 3 the translation.
    # (Gf.Matrix4d rows are returned by value, so the matrix must be built in one go.)
    R = np.asarray(R, float)
    t = [float(x) for x in t]
    return Gf.Matrix4d(R[0, 0], R[1, 0], R[2, 0], 0.0,
                       R[0, 1], R[1, 1], R[2, 1], 0.0,
                       R[0, 2], R[1, 2], R[2, 2], 0.0,
                       t[0], t[1], t[2], 1.0)


def rot(yaw=0.0, pitch=0.0, roll=0.0):
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


# ----------------------------------------------------------------------------------------------- geometry
def rounded_box(size, r, m=5, mid=2):
    """Box with rounded edges and corners: (v, f, n). size: full extents; r: radius."""
    a = np.asarray(size, float) / 2
    r = min(r, *(a * 0.999))

    def coords(ai):
        th = np.linspace(0, np.pi / 2, m)
        lo = -ai + r - r * np.cos(th)
        inner = np.linspace(-ai + r, ai - r, mid + 2)[1:-1] if ai - r > 1e-6 else np.array([])
        return np.unique(np.r_[lo, inner, -lo[::-1]].round(9))

    V, F, N = [], [], []
    cx = [coords(a[0]), coords(a[1]), coords(a[2])]
    for ax in range(3):
        for sgn in (-1, 1):
            u_ax, v_ax = [i for i in range(3) if i != ax]
            uu, vv = np.meshgrid(cx[u_ax], cx[v_ax], indexing="ij")
            p = np.zeros(uu.shape + (3,))
            p[..., ax] = sgn * a[ax]
            p[..., u_ax], p[..., v_ax] = uu, vv
            p = p.reshape(-1, 3)
            c = np.clip(p, -(a - r), a - r)
            d = p - c
            nrm = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
            q = c + r * nrm
            nu, nv = uu.shape
            idx = np.arange(nu * nv).reshape(nu, nv) + sum(len(x) for x in V)
            f = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
            # outward winding
            e1 = q[f[0, 1] - idx[0, 0]] - q[f[0, 0] - idx[0, 0]]
            e2 = q[f[0, 3] - idx[0, 0]] - q[f[0, 0] - idx[0, 0]]
            if np.dot(np.cross(e1, e2), nrm[0]) < 0:
                f = f[:, ::-1]
            V.append(q)
            N.append(nrm)
            F.append(f)
    return np.concatenate(V), np.concatenate(F), np.concatenate(N)


def tube(p0, p1, r, n=10):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    ax = p1 - p0
    L = np.linalg.norm(ax)
    ax /= L
    tmp = np.array([1.0, 0, 0]) if abs(ax[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(ax, tmp)
    u /= np.linalg.norm(u)
    w = np.cross(ax, u)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.cos(th)[:, None] * u + np.sin(th)[:, None] * w
    v = np.concatenate([p0 + r * ring, p1 + r * ring])
    i = np.arange(n)
    f = np.stack([i, (i + 1) % n, (i + 1) % n + n, i + n], -1)
    return v, f, np.concatenate([ring, ring])


def revolve(profile, n=48, axis=1):
    """Surface of revolution about the y axis: profile [(radius, y)], (v, f, n)."""
    pr = np.asarray(profile, float)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.stack([np.outer(np.cos(th), pr[:, 0]), np.tile(pr[:, 1], (n, 1)), np.outer(np.sin(th), pr[:, 0])], -1).reshape(-1, 3)
    m = len(pr)
    idx = np.arange(n * m).reshape(n, m)
    f = np.stack([idx, np.roll(idx, -1, 0), np.roll(np.roll(idx, -1, 0), -1, 1), np.roll(idx, -1, 1)], -1)[:, :-1].reshape(-1, 4)
    f = f[:, ::-1]
    tri = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    return V, tri, vertex_normals(V, tri)


def merge(parts):
    V, F, N, o = [], [], [], 0
    for v, f, n in parts:
        V.append(v)
        F.append(f + o)
        N.append(n)
        o += len(v)
    return np.concatenate(V), np.concatenate(F), np.concatenate(N)


def tris(f):
    return f if f.shape[1] == 3 else np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])


def place(vfn, c):
    v, f, n = vfn
    return v + np.asarray(c, float), f, n


# ----------------------------------------------------------------------------------------------- materials
A = {k: str(ASSETS / f"{k}_2k.jpg") for k in
     ["asphalt_02_diff", "asphalt_02_rough", "asphalt_02_nor", "sparse_grass_diff", "sparse_grass_rough", "sparse_grass_nor",
      "gravel_road_diff", "gravel_road_rough", "gravel_road_nor", "metal_plate_diff", "metal_plate_rough", "metal_plate_nor"]}


def pbr_tex(name, base, scale=(1, 1), tint=(1, 1, 1)):
    return material(name, "OmniPBR", diffuse_texture=A[f"{base}_diff"], reflectionroughness_texture=A[f"{base}_rough"],
                    reflection_roughness_texture_influence=1.0, normalmap_texture=A[f"{base}_nor"], texture_scale=scale,
                    diffuse_tint=tint)


M_ASPH = pbr_tex("Asphalt", "asphalt_02", (1, 1), (0.82, 0.82, 0.84))
M_GRASS = pbr_tex("Grass", "sparse_grass", (1, 1), (0.62, 0.95, 0.42))
M_GRAVEL = pbr_tex("Gravel", "gravel_road", (1, 1))
M_PLATE = pbr_tex("Plate", "metal_plate", (1, 1), (0.45, 0.47, 0.5))
M_PAINT_W = material("PaintWhite", "OmniPBR", diffuse_color_constant=(0.93, 0.93, 0.9), reflection_roughness_constant=0.55)
M_PAINT_Y = material("PaintYellow", "OmniPBR", diffuse_color_constant=(0.95, 0.72, 0.1), reflection_roughness_constant=0.55)
M_BODY = material("CarPaint", "OmniPBR_ClearCoat", diffuse_color_constant=(0.86, 0.87, 0.88), metallic_constant=0.25,
                  reflection_roughness_constant=0.35, enable_clearcoat=True, clearcoat_weight=1.0,
                  clearcoat_reflection_roughness=0.03)
M_TRIM = material("Trim", "OmniPBR", diffuse_color_constant=(0.035, 0.037, 0.04), reflection_roughness_constant=0.6)
M_TYRE = material("Tyre", "OmniPBR", diffuse_color_constant=(0.025, 0.025, 0.027), reflection_roughness_constant=0.85)
M_RIM = material("Rim", "OmniPBR", diffuse_color_constant=(0.75, 0.76, 0.78), metallic_constant=1.0, reflection_roughness_constant=0.22)
M_GLASS = material("CabGlass", "OmniGlass", glass_color=(0.32, 0.36, 0.4), glass_ior=1.5, frosting_roughness=0.0, thin_walled=True)
M_HEAD = material("Headlight", "OmniPBR", diffuse_color_constant=(1, 1, 1), enable_emission=True, emissive_color=(1.0, 0.92, 0.8),
                  emissive_intensity=3000.0)
M_TAIL = material("Taillight", "OmniPBR", diffuse_color_constant=(0.6, 0.02, 0.02), enable_emission=True, emissive_color=(1.0, 0.05, 0.03),
                  emissive_intensity=1500.0)
M_HDPE = material("HDPE", "OmniGlass", glass_color=(0.98, 0.98, 0.96), glass_ior=1.49, frosting_roughness=0.035, thin_walled=True)
M_CAGE = material("Galvanized", "OmniPBR", diffuse_color_constant=(0.72, 0.74, 0.76), metallic_constant=1.0, reflection_roughness_constant=0.38)
M_CONE = material("ConeOrange", "OmniPBR", diffuse_color_constant=(0.95, 0.28, 0.03), reflection_roughness_constant=0.5)
M_FOLIAGE = material("Foliage", "OmniPBR", diffuse_color_constant=(0.035, 0.085, 0.03), reflection_roughness_constant=0.95)
M_BARK = material("Bark", "OmniPBR", diffuse_color_constant=(0.18, 0.12, 0.08), reflection_roughness_constant=0.9)


def liquid_color(peak):
    """Safe plans: clear teal water. Beyond tau: a warning red that deepens with the peak."""
    if peak < TAU:
        w = (peak - PEAK.min()) / max(TAU - PEAK.min(), 1e-6)
        return tuple(np.array([0.10, 0.62, 0.78]) * (1 - w) + np.array([0.18, 0.55, 0.55]) * w)
    w = min((peak - TAU) / 0.3, 1.0)
    return tuple(np.array([0.95, 0.45, 0.08]) * (1 - w) + np.array([0.85, 0.08, 0.05]) * w)


def liquid_glass(peak):
    c = np.array(liquid_color(peak))
    return tuple(0.45 * c + 0.55 * np.array([1.0, 1.0, 1.0]) * (0.6 + 0.4 * c))


M_LIQ = [material(f"Liquid{k:02d}", "OmniGlass", glass_color=liquid_glass(TINT[k]), glass_ior=1.333, depth=1.1,
                  frosting_roughness=0.0, thin_walled=False) for k in range(K)]


def sticker(k):
    p = TEX / f"door_{k:02d}.png"
    if not p.exists():
        im = Image.new("RGB", (1024, 256), (219, 222, 224))
        d = ImageDraw.Draw(im)
        try:
            fb = ImageFont.truetype("DejaVuSans-Bold.ttf", 120)
            fs = ImageFont.truetype("DejaVuSans.ttf", 56)
        except OSError:
            fb = fs = ImageFont.load_default()
        d.text((40, 40), "PLiMB", fill=(30, 34, 40), font=fb)
        d.text((520, 70), f"world {k:02d}", fill=(70, 76, 84), font=fs)
        d.rectangle([40, 200, 984, 212], fill=liquid_color_rgb(k))
        im.save(p)
    return material(f"Door{k:02d}", "OmniPBR", diffuse_texture=str(p), reflection_roughness_constant=0.35)


def liquid_color_rgb(k):
    return tuple(int(255 * c) for c in liquid_color(TINT[k]))


# ----------------------------------------------------------------------------------------------- environment
def ribbon(d0, d1, s0, s1, z=0.0, uv=4.0, step=1.0):
    j0, j1 = np.searchsorted(S_GRID, [s0, s1])
    idx = np.arange(j0, min(j1, len(S_GRID) - 1), max(1, int(step / ds)))
    P = CX[idx]
    Nn = NM[idx]
    left = P + Nn * d1
    right = P + Nn * d0
    v = np.concatenate([np.c_[right, np.full(len(P), z)], np.c_[left, np.full(len(P), z)]])
    n = len(P)
    i = np.arange(n - 1)
    f = np.stack([i, i + 1, i + 1 + n, i + n], -1)
    st = np.concatenate([np.c_[np.full(n, d0), S_GRID[idx]], np.c_[np.full(n, d1), S_GRID[idx]]]) / uv
    nrm = np.tile([0, 0, 1.0], (2 * n, 1))
    return v, tris(f), nrm, st


def build_environment():
    half = (K * LANE_W) / 2
    v, f, n, st = ribbon(-half - 0.3, half + 0.3, -60, 240, 0.0, uv=6.0)
    mesh_prim("/World/Env/Pad", v, f, n, st, M_ASPH)
    for sgn, nm in ((1, "L"), (-1, "R")):
        d0, d1 = sorted((sgn * (half + 0.3), sgn * (half + 4.5)))
        v, f, n, st = ribbon(d0, d1, -60, 240, -0.01, uv=3.0)
        mesh_prim(f"/World/Env/Shoulder{nm}", v, f, n, st, M_GRAVEL)
    # lane paint: solid edges, dashed separators
    parts_w, parts_y = [], []
    for j in range(K + 1):
        d = half - j * LANE_W
        if j in (0, K):
            v, f, n, st = ribbon(d - 0.08, d + 0.08, -60, 240, 0.006, step=0.5)
            parts_y.append((v, f, n))
        else:
            for s0 in np.arange(-60, 240, 9.0):
                v, f, n, st = ribbon(d - 0.06, d + 0.06, s0, s0 + 3.0, 0.006, step=0.5)
                parts_w.append((v, f, n))
    # start line
    v, f, n, st = ribbon(-half, half, -1.0, -0.4, 0.006, step=0.25)
    parts_w.append((v, f, n))
    for nm, parts, m in (("PaintW", parts_w, M_PAINT_W), ("PaintY", parts_y, M_PAINT_Y)):
        v, f, n = merge(parts)
        mesh_prim(f"/World/Env/{nm}", v, f, n, None, m)
    # grass ground
    G = 1500.0
    c = CX[np.searchsorted(S_GRID, 60)]
    v = np.array([[c[0] - G, c[1] - G, -0.02], [c[0] + G, c[1] - G, -0.02], [c[0] + G, c[1] + G, -0.02], [c[0] - G, c[1] + G, -0.02]])
    st = v[:, :2] / 5.0
    mesh_prim("/World/Env/Ground", v, np.array([[0, 1, 2], [0, 2, 3]]), np.tile([0, 0, 1.0], (4, 1)), st, M_GRASS)
    # traffic cones along both edges
    cone_v, cone_f, cone_n = revolve([(0.0, 0.75), (0.035, 0.74), (0.17, 0.05), (0.17, 0.0)], n=24)
    base = rounded_box((0.42, 0.42, 0.04), 0.02)
    cones = []
    for s0 in np.arange(-20, 200, 12.0):
        j = np.searchsorted(S_GRID, s0)
        for sgn in (1, -1):
            p = CX[j] + NM[j] * sgn * (half + 1.2)
            # revolve() is about y: swap to z-up
            cv = cone_v[:, [0, 2, 1]] + [p[0], p[1], 0.0]
            cones.append((cv, cone_f[:, ::-1], cone_n[:, [0, 2, 1]]))
            bv, bf, bn = base
            cones.append((bv + [p[0], p[1], 0.02], tris(bf), bn))
    v, f, n = merge(cones)
    mesh_prim("/World/Env/Cones", v, f, n, None, M_CONE)
    # tree line: low-poly conifers on a ring around the track
    rng = np.random.default_rng(7)
    fol, trunk = [], []
    cv_, cf_, cn_ = revolve([(0.0, 1.0), (0.42, 0.45), (0.3, 0.45), (0.5, 0.0), (0.0, 0.0)], n=10)
    tv_, tf_, tn_ = revolve([(0.08, 0.0), (0.08, 1.0)], n=8)
    centre = CX[np.searchsorted(S_GRID, 50)]
    for _ in range(900):
        ang = rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(95, 420)
        p = centre + rad * np.array([np.cos(ang), np.sin(ang)])
        s_, d = frenet(p)
        if abs(d) < half + 25 and -60 < s_ < 240:
            continue
        h = rng.uniform(7, 16)
        w = h * rng.uniform(0.32, 0.45)
        fv = cv_[:, [0, 2, 1]] * [w, w, h] + [p[0], p[1], 0.15 * h]
        fol.append((fv, cf_[:, ::-1], cn_[:, [0, 2, 1]]))
        tv = tv_[:, [0, 2, 1]] * [1.6, 1.6, 0.2 * h] + [p[0], p[1], 0]
        trunk.append((tv, tf_[:, ::-1], tn_[:, [0, 2, 1]]))
    v, f, n = merge(fol)
    mesh_prim("/World/Env/Foliage", v, f, n, None, M_FOLIAGE)
    v, f, n = merge(trunk)
    mesh_prim("/World/Env/Trunks", v, f, n, None, M_BARK)
    # light: HDRI sky
    dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
    dome.CreateTextureFileAttr().Set(str(ASSETS / "sky_4k.hdr"))
    dome.CreateTextureFormatAttr().Set("latlong")
    dome.CreateIntensityAttr().Set(DOME)
    dome.CreateExposureAttr().Set(0.0)


# ----------------------------------------------------------------------------------------------- truck
TANK_O = np.array([-1.55, 0.0, 0.9])
TANK = (1.2, 1.0, 1.0)


def truck_parts():
    x0, x1, hw, fz, wh, t = -2.45, -0.65, 0.78, 0.9, 0.5, 0.08
    body = [
        place(rounded_box((3.2, 1.74, 0.6), 0.14, m=6), (0.95, 0.0, 0.72)),
        place(rounded_box((1.7, 1.66, 0.85), 0.16, m=6), (0.45, 0.0, 1.45)),
        place(rounded_box((x1 - x0, 1.74, 0.48), 0.06), ((x0 + x1) / 2, 0.0, 0.66)),
        place(rounded_box((x1 - x0 + 2 * t, 2 * (hw + t), t), 0.02), ((x0 + x1) / 2, 0.0, fz - t / 2)),
        place(rounded_box((t, 2 * (hw + t), wh), 0.03), (x1 + t / 2, 0.0, fz + wh / 2)),
        place(rounded_box((t, 2 * (hw + t), wh), 0.03), (x0 - t / 2, 0.0, fz + wh / 2)),
        place(rounded_box((x1 - x0, t, wh), 0.03), ((x0 + x1) / 2, hw + t / 2, fz + wh / 2)),
        place(rounded_box((x1 - x0, t, wh), 0.03), ((x0 + x1) / 2, -hw - t / 2, fz + wh / 2)),
    ]
    glass = [
        place(rounded_box((0.03, 1.5, 0.6), 0.04), (1.305, 0.0, 1.47)),
        place(rounded_box((1.3, 0.03, 0.48), 0.04), (0.42, 0.832, 1.52)),
        place(rounded_box((1.3, 0.03, 0.48), 0.04), (0.42, -0.832, 1.52)),
        place(rounded_box((0.03, 1.3, 0.4), 0.04), (-0.405, 0.0, 1.55)),
    ]
    trim = [
        place(rounded_box((0.16, 1.82, 0.24), 0.05), (2.56, 0.0, 0.5)),       # front bumper
        place(rounded_box((0.14, 1.8, 0.2), 0.05), (-2.55, 0.0, 0.48)),       # rear bumper
        place(rounded_box((0.03, 0.95, 0.24), 0.02), (2.552, 0.0, 0.78)),     # grille
        place(rounded_box((0.1, 0.18, 0.14), 0.03), (1.05, 0.93, 1.42)),      # mirrors
        place(rounded_box((0.1, 0.18, 0.14), 0.03), (1.05, -0.93, 1.42)),
        place(rounded_box((3.3, 1.78, 0.05), 0.02), (0.1, 0.0, 0.43)),        # sill
    ]
    head = [place(rounded_box((0.03, 0.3, 0.11), 0.03), (2.552, s * 0.62, 0.86)) for s in (1, -1)]
    tail = [place(rounded_box((0.03, 0.12, 0.3), 0.03), (-2.535, s * 0.8, 0.82)) for s in (1, -1)]
    return body, glass, trim, head, tail


def tote_parts():
    c = TANK_O + [0, 0, TANK[2] / 2]
    bottle = place(rounded_box((TANK[0] + 0.012, TANK[1] + 0.012, TANK[2] + 0.012), 0.035, m=5), c)
    L, Wd, Hh = TANK[0] / 2 + 0.03, TANK[1] / 2 + 0.03, TANK[2] + 0.03
    o = TANK_O
    tubes = []
    rr = 0.011
    for x in np.linspace(-L, L, 7):                       # verticals on the long sides
        for y in (-Wd, Wd):
            tubes.append(tube(o + [x, y, 0.02], o + [x, y, Hh], rr))
    for y in np.linspace(-Wd, Wd, 6):                     # verticals on the ends
        for x in (-L, L):
            tubes.append(tube(o + [x, y, 0.02], o + [x, y, Hh], rr))
    for z in np.linspace(0.06, Hh, 6):                    # horizontal rings
        corners = [o + [-L, -Wd, z], o + [L, -Wd, z], o + [L, Wd, z], o + [-L, Wd, z]]
        for i in range(4):
            tubes.append(tube(corners[i], corners[(i + 1) % 4], rr))
    for x in np.linspace(-L, L, 7)[1:-1]:                 # top bars
        tubes.append(tube(o + [x, -Wd, Hh], o + [x, Wd, Hh], rr))
    cage = merge([(v, tris(f), n) for v, f, n in tubes])
    frame = [place(rounded_box((2 * L + 0.04, 2 * Wd + 0.04, 0.06), 0.015), o + [0, 0, 0.03])]
    cap = place(rounded_box((0.2, 0.2, 0.06), 0.03), o + [0, 0, TANK[2] + 0.04])
    valve = place(rounded_box((0.1, 0.16, 0.12), 0.03), o + [TANK[0] / 2 + 0.06, 0, 0.1])
    return bottle, cage, frame, cap, valve


def wheel():
    tyre = revolve([(0.2, -0.14), (0.3, -0.142), (0.355, -0.135), (0.375, -0.11), (0.38, -0.06), (0.38, 0.06), (0.375, 0.11),
                    (0.355, 0.135), (0.3, 0.142), (0.2, 0.14)], n=56)
    rim = revolve([(0.0, 0.125), (0.05, 0.124), (0.08, 0.118), (0.2, 0.12), (0.215, 0.1), (0.215, -0.1), (0.0, -0.1)], n=40)
    spokes = [place(rounded_box((0.035, 0.03, 0.16), 0.01), (0, 0.128, 0)) for _ in range(6)]
    sp = []
    for i, (v, f, n) in enumerate(spokes):
        a_ = i * np.pi / 3
        R = np.array([[np.cos(a_), 0, np.sin(a_)], [0, 1, 0], [-np.sin(a_), 0, np.cos(a_)]])
        sp.append(((v - [0, 0, 0]) @ R.T + R @ [0, 0, 0.1], tris(f), n @ R.T))
    return tyre, merge([rim] + sp)


TRAILS = []


def build_trails():
    for k in range(K):
        col = liquid_color(TINT[k])
        m = material(f"Trail{k:02d}", "OmniPBR", diffuse_color_constant=col, enable_emission=True, emissive_color=col,
                     emissive_intensity=600.0, reflection_roughness_constant=0.6)
        tm = UsdGeom.Mesh.Define(stage, f"/World/Trail{k:02d}")
        tm.CreateSubdivisionSchemeAttr().Set("none")
        bind(tm, m)
        TRAILS.append(tm)


def update_trails(i, width=0.32, every=2):
    for k, tm in enumerate(TRAILS):
        idx = np.r_[np.arange(0, i + 1, every), i] if i > 0 else np.array([0, 0])
        P = POSE[idx, k, :2]
        yaw = POSE[idx, k, 2]
        rear = P - 2.6 * np.stack([np.cos(yaw), np.sin(yaw)], -1)        # trail leaves from the rear bumper
        nrm = np.stack([-np.sin(yaw), np.cos(yaw)], -1)
        fade = np.clip(np.linspace(0.25, 1.0, len(idx)), 0, 1)[:, None]
        L_ = rear + nrm * width / 2 * fade
        R_ = rear - nrm * width / 2 * fade
        n = len(idx)
        v = np.concatenate([np.c_[R_, np.full(n, 0.012)], np.c_[L_, np.full(n, 0.012)]])
        j = np.arange(n - 1)
        f = tris(np.stack([j, j + 1, j + 1 + n, j + n], -1))
        set_mesh(tm, v, f, np.tile([0, 0, 1.0], (2 * n, 1)))


HUBS = np.array([(1.6, 0.825, 0.38), (1.6, -0.825, 0.38), (-1.6, 0.825, 0.38), (-1.6, -0.825, 0.38)])
TRUCKS = []
LIQ = []


def build_trucks():
    body, glass, trim, head, tail = truck_parts()
    bottle, cage, frame, cap, valve = tote_parts()
    tyre, rim = wheel()
    groups = [("Body", body, M_BODY), ("Glass", glass, M_GLASS), ("Trim", trim, M_TRIM), ("Head", head, M_HEAD),
              ("Tail", tail, M_TAIL), ("Frame", frame + [cap, valve], M_PLATE)]
    for k in range(K):
        root = f"/World/Truck{k:02d}"
        x, op = xform_prim(root)
        bx, bop = xform_prim(f"{root}/Body")
        for nm, parts, m in groups:
            v, f, n = merge([(v_, tris(f_), n_) for v_, f_, n_ in parts])
            mesh_prim(f"{root}/Body/{nm}", v, f, n, None, m)
        mesh_prim(f"{root}/Body/Cage", *cage, None, M_CAGE)
        no_shadow(mesh_prim(f"{root}/Body/Bottle", bottle[0], tris(bottle[1]), bottle[2], None, M_HDPE))
        # door stickers
        dm = sticker(k)
        for sgn in (1, -1):
            yy = sgn * 0.8335
            xs = (0.0, 0.9) if sgn > 0 else (0.9, 0.0)
            v = np.array([[xs[0], yy + sgn * 0.002, 0.98], [xs[1], yy + sgn * 0.002, 0.98], [xs[1], yy + sgn * 0.002, 1.2],
                          [xs[0], yy + sgn * 0.002, 1.2]])
            st = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]) if sgn > 0 else np.array([[1, 0], [0, 0], [0, 1], [1, 1.0]])
            mesh_prim(f"{root}/Body/Door{'L' if sgn > 0 else 'R'}", v, np.array([[0, 1, 2], [0, 2, 3]]),
                      np.tile([0, sgn, 0.0], (4, 1)), st, dm)
        lx, _ = xform_prim(f"{root}/Body/Tank")
        UsdGeom.Xformable(lx).GetOrderedXformOps()[0].Set(mat4(np.eye(3), TANK_O))
        lm = UsdGeom.Mesh.Define(stage, f"{root}/Body/Tank/Liquid")
        lm.CreateSubdivisionSchemeAttr().Set("none")
        no_shadow(lm)
        bind(lm, M_LIQ[k])
        wheels = []
        for wi, hub in enumerate(HUBS):
            wx, wop = xform_prim(f"{root}/W{wi}")
            sgn = 1 if hub[1] > 0 else -1
            tv, tf, tn = tyre
            rv, rf, rn = rim
            fl = np.diag([1, sgn, 1.0])
            mesh_prim(f"{root}/W{wi}/Tyre", tv @ fl, tf if sgn > 0 else tf[:, ::-1], tn @ fl, None, M_TYRE)
            mesh_prim(f"{root}/W{wi}/Rim", rv @ fl, rf if sgn > 0 else rf[:, ::-1], rn @ fl, None, M_RIM)
            wheels.append(wop)
        TRUCKS.append((op, bop, wheels))
        LIQ.append(lm)


def body_R(i, k):
    x, y, yaw, roll, pitch = POSE[i, k]
    return rot(yaw, pitch, roll), np.array([x, y, 0.0])


def update_trucks(i):
    if TRAILS:
        update_trails(i)
    for k, (op, bop, wheels) in enumerate(TRUCKS):
        x, y, yaw, roll, pitch = POSE[i, k]
        op.Set(mat4(rot(yaw), [x, y, 0.0]))
        # body rolls and pitches about the ground point below the wheelbase midpoint (as in the paper's renders)
        bop.Set(mat4(rot(0.0, pitch, roll), [0, 0, 0]))
        steer = LOG[i, k, NAMES.index("steer")]
        for wi, wop in enumerate(wheels):
            hub = HUBS[wi]
            Rs = rot(steer * 0.6 if hub[0] > 0 else 0.0, SPIN[i, k], 0.0)
            wop.Set(mat4(Rs, hub))


_mesh_cache = {}


def update_liquid(i, ks=None):
    for k in (range(K) if ks is None else ks):
        fn = Path(a.meshes) / f"f{i:04d}_t{k:02d}.npz"
        z = np.load(fn)
        v, f = z["v"].astype(np.float32), z["f"]
        set_mesh(LIQ[k], v, f, vertex_normals(v, f))


# ----------------------------------------------------------------------------------------------- camera
cam = UsdGeom.Camera.Define(stage, "/World/Cam")
cam_op = cam.AddTransformOp()
# USD lens attributes are in tenths of a scene unit; the stage is in metres, so 1 mm = 0.01 here.
MM = 1.0   # Isaac clamps small focal lengths, so keep millimetre values (no depth of field below)
cam.CreateHorizontalApertureAttr().Set(36.0 * MM)
cam.CreateVerticalApertureAttr().Set(36.0 * MM * H / W)
cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 5000.0))


def look_at(eye, target, focal=35.0, fstop=0.0, focus=None, roll_deg=0.0):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    if roll_deg:
        c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
        r, u = c * r + s * u, -s * r + c * u
    R = np.stack([r, u, -f], 1)
    cam_op.Set(mat4(R, eye))
    cam.GetFocalLengthAttr().Set(float(focal) * MM)
    cam.GetFStopAttr().Set(0.0)
    cam.GetFocusDistanceAttr().Set(float(focus if focus else np.linalg.norm(target - eye)))


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def tank_world(i, k):
    R, t = body_R(i, k)
    return R @ (TANK_O + [0, 0, 0.45]) + t


KSTAR = int(order[-1])                     # the world with the highest peak LTR (outermost lane), for the close-ups
ISTAR = int(np.argmax(LTR[:, KSTAR]))


def _gauss_smooth(X, sigma):
    """Gaussian smoothing along time with edge padding (no scipy in Isaac's Python)."""
    r = int(3 * sigma)
    kern = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    kern /= kern.sum()
    Xp = np.concatenate([np.repeat(X[:1], r, 0), X, np.repeat(X[-1:], r, 0)])
    return np.stack([np.convolve(Xp[:, c], kern, mode="valid") for c in range(X.shape[1])], -1)


_HERO = None


def hero_path(n):
    """Crane move over the whole group, precomputed for every step and smoothed so the camera glides."""
    eyes, tgts = [], []
    for i in range(T):
        u = i / max(T - 1, 1)
        C = POSE[i, :, :2].mean(0)
        s, _ = frenet(C)
        _, tg2, nm2 = frame_at(s)
        tg, nm = np.r_[tg2, 0], np.r_[nm2, 0]
        C3 = np.r_[C, 1.0]
        w = smooth(u)
        eyes.append(C3 - tg * (16 + 14 * w) - nm * (2 + 30 * w) + [0, 0, 1.0 + 34 * w])
        tgts.append(C3 + tg * (6 + 8 * w) + nm * (2 * (1 - w)))
    return _gauss_smooth(np.array(eyes), 12.0), _gauss_smooth(np.array(tgts), 12.0)


def shot_hero(i, n):
    global _HERO
    if _HERO is None:
        _HERO = hero_path(n)
    w = smooth(i / max(T - 1, 1))
    look_at(_HERO[0][i], _HERO[1][i], focal=30 - 6 * w, fstop=0.0)


def shot_bedcam(i, n):
    """Camera bolted to the cab roof, looking back and down into the tote: the world swings, the liquid sloshes."""
    R, t = body_R(i, KSTAR)
    eye = R @ np.array([-0.15, 0.55, 2.75]) + t
    tgt = R @ (TANK_O + [-0.15, -0.1, 0.3]) + t
    look_at(eye, tgt, focal=17)


def shot_bullet(i, n):
    c = tank_world(ISTAR, KSTAR) - [0, 0, 0.1]
    yaw = POSE[ISTAR, KSTAR, 2]
    ang = yaw + math.pi * 0.85 + 2 * math.pi * (i / n)
    rad = 3.6 + 0.6 * math.sin(2 * math.pi * i / n)
    eye = c + [rad * math.cos(ang), rad * math.sin(ang), 1.0 + 0.6 * math.sin(math.pi * i / n)]
    look_at(eye, c, focal=50)


def shot_chase(i, n):
    x, y, yaw, roll, pitch = POSE[i, KSTAR]
    p = np.array([x, y, 0.0])
    f = np.array([math.cos(yaw), math.sin(yaw), 0])
    lft = np.array([-math.sin(yaw), math.cos(yaw), 0])
    u = i / max(n - 1, 1)
    side = -1.0                                   # outside of the left-hand curve, on the shoulder
    eye = p + f * (10 - 16 * u) + lft * side * (6.5 + 1.0 * math.sin(math.pi * u)) + [0, 0, 0.45]
    look_at(eye, p + [0, 0, 1.15] + f * 0.2, focal=24 + 10 * u)


def shot_rig(i, n):
    """A camera arm fixed to the truck's heading (not its roll): the world sweeps past, the truck leans, the liquid climbs."""
    x, y, yaw, roll, pitch = POSE[i, KSTAR]
    Ry = rot(yaw)
    p = np.array([x, y, 0.0])
    u = i / max(n - 1, 1)
    arm = np.array([-3.1 - 0.6 * u, -2.5 + 0.4 * u, 1.45 + 0.25 * math.sin(math.pi * u)])
    eye = Ry @ arm + p
    tgt = Ry @ (TANK_O + [0.15, 0, 0.42]) + p
    look_at(eye, tgt, focal=32)


def shot_still(i, n):
    shot_hero(n - 1, n)


SHOTS = {"hero": shot_hero, "bedcam": shot_bedcam, "bullet": shot_bullet, "chase": shot_chase, "rig": shot_rig, "still": shot_still}

# ----------------------------------------------------------------------------------------------- render
build_environment()
build_trucks()
build_trails()

s = carb.settings.get_settings()
if a.realtime:
    s.set("/rtx/rendermode", "RaytracedLighting")
else:
    s.set("/rtx/rendermode", "PathTracing")
    s.set("/rtx/pathtracing/spp", a.spp)
    s.set("/rtx/pathtracing/totalSpp", a.spp)
    s.set("/rtx/pathtracing/maxBounces", 10)
    s.set("/rtx/pathtracing/maxSpecularAndTransmissionBounces", 10)
    s.set("/rtx/pathtracing/optixDenoiser/enabled", True)
if a.exposure:
    cam.GetPrim().CreateAttribute("exposure", Sdf.ValueTypeNames.Float).Set(float(a.exposure))
s.set("/omni/replicator/captureOnPlay", False)

DBG = set(a.debug.split(",")) if a.debug else set()
if "nobottle" in DBG:
    for k in range(K):
        UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/Truck{k:02d}/Body/Bottle")).MakeInvisible()
if "sun" in DBG:
    sun = UsdLux.DistantLight.Define(stage, "/World/DebugSun")
    sun.CreateIntensityAttr().Set(3000.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-45, 20, 0))
if "repcam" in DBG:
    c0 = POSE[150, :, :2].mean(0)
    rc = rep.create.camera(position=(float(c0[0]) - 25, float(c0[1]) - 25, 15.0), look_at=(float(c0[0]), float(c0[1]), 0.5))
    rp = rep.create.render_product(rc, (W, H))
else:
    rp = rep.create.render_product("/World/Cam", (W, H))
writer = rep.WriterRegistry.get("BasicWriter")
writer.initialize(output_dir=a.out, rgb=True)

shot = SHOTS[a.shot]
if a.shot == "bullet":
    n_frames = 180
    frames = list(range(n_frames))
else:
    n_frames = T
    frames = list(range(0, T, a.step))
if a.frames:
    f0, f1 = (int(x) for x in a.frames.split(","))
    frames = [f for f in frames if f0 <= f <= f1]

print(f"[plimb] shot={a.shot} K={K} T={T} kstar={KSTAR} peak={PEAK[KSTAR]:.2f} istar={ISTAR} lanes={lane_of.tolist()}", flush=True)
if a.shot == "bullet":                     # a frozen moment of one world: hide the other ten
    for k in range(K):
        if k != KSTAR:
            UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/Truck{k:02d}")).MakeInvisible()
            UsdGeom.Imageable(TRAILS[k]).MakeInvisible()

# warm-up: compile shaders and fill caches on the first frame before anything is written
w0 = ISTAR if a.shot == "bullet" else (T - 1 if a.shot == "still" else frames[0])
update_trucks(w0)
update_liquid(w0)
shot(frames[0], n_frames)
for _ in range(4):
    rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
writer.attach([rp])
t_start = time.time()
static_done = False
for n_out, i in enumerate(frames):
    step = ISTAR if a.shot == "bullet" else (T - 1 if a.shot == "still" else i)
    if a.shot != "bullet" or not static_done:
        update_trucks(step)
        update_liquid(step)
        static_done = True
    shot(i, n_frames)
    rep.orchestrator.step(rt_subframes=1 if a.realtime else 2, delta_time=0.0, pause_timeline=True)
    if n_out % 10 == 0:
        el = time.time() - t_start
        print(f"[plimb] frame {n_out + 1}/{len(frames)} ({el / (n_out + 1):.2f} s/frame)", flush=True)
rep.orchestrator.wait_until_complete()
print(f"[plimb] done {len(frames)} frames in {time.time() - t_start:.0f}s -> {a.out}", flush=True)
app.close()
