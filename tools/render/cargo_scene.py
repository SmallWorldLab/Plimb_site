"""Render the construction-site cargo robots of ``cargo_robot.py`` in Isaac Sim (RTX path tracing): one robot per cargo (water,
heavy oil, soil), each with its open steel tub and its two-way coupled cargo (water and oil: PLiMB FLIP; soil: Newton's granular
MPM, ``cargo_soil.py``), on a gravel haul road through a site.

    CUDA_VISIBLE_DEVICES=1 $ISAACSIM/python.sh tools/render/cargo_scene.py OUT_DIR --capture ROUTE.npz --meshes MESH_DIR --assets DIR
        [--res 1920x1080] [--spp 64] [--frames A,B]

ROUTE.npz: ``cargo_robot.py`` output (one world per cargo, same route); MESH_DIR: ``mesh_liquid.py`` meshes of its particles
(``f{frame:04d}_t{world:02d}.npz``, tub frame: origin at the tub-floor centre). The worlds drive the same route in the simulator;
the render spreads them across display lanes (offset along the route's normal), as the truck renders do.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--capture", required=True)
ap.add_argument("--meshes", required=True)
ap.add_argument("--assets", default=os.environ.get("PLIMB_RENDER_ASSETS", "assets_render"))
ap.add_argument("--res", default="1920x1080")
ap.add_argument("--spp", type=int, default=64)
ap.add_argument("--frames", default="")
ap.add_argument("--dome", type=float, default=1000.0)
ap.add_argument("--lane", type=float, default=1.9, help="display lane spacing (m)")
ap.add_argument("--realtime", action="store_true")
ap.add_argument("--every", type=int, default=1, help="render every Nth frame (previews)")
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
TEX = Path(a.out) / "_tex"
TEX.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------------------------- data
Z = np.load(a.capture)
META = json.loads(str(Z["meta"]))
CARGOS = META["cargos"]
NW_ = len(CARGOS)
EVERY = int(META["capture_every"])
Q = Z["q"].astype(np.float64)                         # [K, W, 7] body (COM) pose after each 240 Hz step
QD = Z["qd"].astype(np.float64)
STEER = Z["steer"].astype(np.float64)
DT = float(META["dt"])
COM = np.array(META["com"])                           # [W, 3] COM in the robot frame
DECK = float(META["deck"])
TUB = META["tub"]
R_WHEEL = float(META["r_wheel"])
WHEELS = np.array(META["wheels"])
NF = int(META["n_frames"]) if "n_frames" in META else len(Z["particles"])
STEP = np.maximum(np.minimum(np.arange(NF) * EVERY, len(Q) - 1) - 1, 0)


def quat_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


ROT = np.array([[quat_R(Q[k, w, 3:]) for w in range(NW_)] for k in range(len(Q))])   # [K, W, 3, 3]
ORIG = Q[:, :, :3] - np.einsum("kwij,wj->kwi", ROT, COM)                              # robot-frame origin in the world
HEAD = np.arctan2(ROT[:, :, 1, 0], ROT[:, :, 0, 0])
VF = QD[:, :, 0] * np.cos(HEAD) + QD[:, :, 1] * np.sin(HEAD)
SPIN = np.cumsum(VF * DT, axis=0) / R_WHEEL

# display lanes: offset each world along the normal of the mean route (a dense, smoothed centre line)
CL = ORIG[:, :, :2].mean(1)
# centre line resampled every 5 cm along its own arc length (the parked robots' sub-mm jitter would flip its tangent), then smoothed
_s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(CL, axis=0), axis=1))]
_g = np.arange(0.0, _s[-1], 0.05)
CLs = np.stack([np.interp(_g, _s, CL[:, c]) for c in range(2)], -1)
_r = 20
_k = np.exp(-0.5 * (np.arange(-_r, _r + 1) / 8.0) ** 2)
_k /= _k.sum()
_pad = np.concatenate([np.repeat(CLs[:1], _r, 0), CLs, np.repeat(CLs[-1:], _r, 0)])
CLs = np.stack([np.convolve(_pad[:, c], _k, mode="valid") for c in range(2)], -1)
S_CL = np.r_[0, np.cumsum(np.linalg.norm(np.diff(CLs, axis=0), axis=1))]
TG = np.gradient(CLs, axis=0)
TG /= np.maximum(np.linalg.norm(TG, axis=1, keepdims=True), 1e-9)
ext = 40.0                                            # extend straight beyond both ends
CLs = np.concatenate([CLs[:1] - TG[:1] * np.linspace(ext, 0.05, 200)[:, None], CLs, CLs[-1:] + TG[-1:] * np.linspace(0.05, ext, 200)[:, None]])
S_CL = np.r_[np.linspace(-ext, -0.05, 200), S_CL, S_CL[-1] + np.linspace(0.05, ext, 200)]
TG = np.gradient(CLs, axis=0)
TG /= np.maximum(np.linalg.norm(TG, axis=1, keepdims=True), 1e-9)
NM = np.stack([-TG[:, 1], TG[:, 0]], -1)
LANE = (np.arange(NW_) - (NW_ - 1) / 2) * a.lane      # world 0 on the right of the route


def lane_shift(xy, w):
    i = int(np.argmin(((CLs - xy) ** 2).sum(1)))
    return NM[i] * -LANE[w]


# ----------------------------------------------------------------------------------------------- stage helpers (as scene.py)
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.Xform.Define(stage, "/World")
_mat = {}


def material(name, mdl, **inputs):
    path = f"/World/Looks/{name}"
    if path in _mat:
        return _mat[path]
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
    _mat[path] = m
    return m


def bind(prim, m):
    UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(m, UsdShade.Tokens.strongerThanDescendants)


def set_mesh(m, v, f, n=None):
    v = np.ascontiguousarray(v, np.float32)
    f = np.ascontiguousarray(f, np.int32)
    m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v))
    m.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(f), f.shape[1], np.int32)))
    m.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(f.reshape(-1)))
    if n is not None:
        m.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(n, np.float32)))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    m.GetExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*v.min(0).tolist()), Gf.Vec3f(*v.max(0).tolist())]))


def mesh_prim(path, v, f, n=None, st=None, mat=None):
    m = UsdGeom.Mesh.Define(stage, path)
    set_mesh(m, v, f, n)
    m.CreateSubdivisionSchemeAttr().Set("none")
    if st is not None:
        UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(st, np.float32)))
    if mat is not None:
        bind(m, mat)
    return m


def no_shadow(m):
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
    return x, x.AddTransformOp()


def mat4(R, t):
    R = np.asarray(R, float)
    t = [float(x) for x in t]
    return Gf.Matrix4d(R[0, 0], R[1, 0], R[2, 0], 0.0, R[0, 1], R[1, 1], R[2, 1], 0.0, R[0, 2], R[1, 2], R[2, 2], 0.0, t[0], t[1], t[2], 1.0)


def rot(yaw=0.0, pitch=0.0, roll=0.0):
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


def rounded_box(size, r, m=5, mid=2):
    a_ = np.asarray(size, float) / 2
    r = min(r, *(a_ * 0.999))

    def coords(ai):
        th = np.linspace(0, np.pi / 2, m)
        lo = -ai + r - r * np.cos(th)
        inner = np.linspace(-ai + r, ai - r, mid + 2)[1:-1] if ai - r > 1e-6 else np.array([])
        return np.unique(np.r_[lo, inner, -lo[::-1]].round(9))

    V, F, N = [], [], []
    cx = [coords(a_[0]), coords(a_[1]), coords(a_[2])]
    for ax in range(3):
        for sgn in (-1, 1):
            u_ax, v_ax = [i for i in range(3) if i != ax]
            uu, vv = np.meshgrid(cx[u_ax], cx[v_ax], indexing="ij")
            p = np.zeros(uu.shape + (3,))
            p[..., ax] = sgn * a_[ax]
            p[..., u_ax], p[..., v_ax] = uu, vv
            p = p.reshape(-1, 3)
            c = np.clip(p, -(a_ - r), a_ - r)
            d = p - c
            nrm = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
            q = c + r * nrm
            nu, nv = uu.shape
            idx = np.arange(nu * nv).reshape(nu, nv) + sum(len(x) for x in V)
            f = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
            e1 = q[f[0, 1] - idx[0, 0]] - q[f[0, 0] - idx[0, 0]]
            e2 = q[f[0, 3] - idx[0, 0]] - q[f[0, 0] - idx[0, 0]]
            if np.dot(np.cross(e1, e2), nrm[0]) < 0:
                f = f[:, ::-1]
            V.append(q)
            N.append(nrm)
            F.append(f)
    return np.concatenate(V), np.concatenate(F), np.concatenate(N)


def tube(p0, p1, r, n=12):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    ax = p1 - p0
    ax /= np.linalg.norm(ax)
    tmp = np.array([1.0, 0, 0]) if abs(ax[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(ax, tmp)
    u /= np.linalg.norm(u)
    w = np.cross(ax, u)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.cos(th)[:, None] * u + np.sin(th)[:, None] * w
    i = np.arange(n)
    return np.concatenate([p0 + r * ring, p1 + r * ring]), np.stack([i, (i + 1) % n, (i + 1) % n + n, i + n], -1), np.concatenate([ring, ring])


def revolve(profile, n=48):
    pr = np.asarray(profile, float)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.stack([np.outer(np.cos(th), pr[:, 0]), np.tile(pr[:, 1], (n, 1)), np.outer(np.sin(th), pr[:, 0])], -1).reshape(-1, 3)
    m = len(pr)
    idx = np.arange(n * m).reshape(n, m)
    f = np.stack([idx, np.roll(idx, -1, 0), np.roll(np.roll(idx, -1, 0), -1, 1), np.roll(idx, -1, 1)], -1)[:, :-1].reshape(-1, 4)[:, ::-1]
    tri = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    return V, tri, vertex_normals(V, tri)


def tris(f):
    return f if f.shape[1] == 3 else np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])


def merge(parts):
    V, F, N, o = [], [], [], 0
    for v, f, n in parts:
        V.append(v)
        F.append(tris(f) + o)
        N.append(n)
        o += len(v)
    return np.concatenate(V), np.concatenate(F), np.concatenate(N)


def place(vfn, c):
    v, f, n = vfn
    return v + np.asarray(c, float), f, n



# ----------------------------------------------------------------------------------------------- materials
A = {k: str(ASSETS / f"{k}_2k.jpg") for k in ["gravel_road_diff", "gravel_road_rough", "gravel_road_nor", "sparse_grass_diff",
                                               "sparse_grass_rough", "sparse_grass_nor", "metal_plate_diff", "metal_plate_rough",
                                               "metal_plate_nor", "asphalt_02_diff", "asphalt_02_rough", "asphalt_02_nor"]}


def pbr_tex(name, base, scale=(1, 1), tint=(1, 1, 1)):
    return material(name, "OmniPBR", diffuse_texture=A[f"{base}_diff"], reflectionroughness_texture=A[f"{base}_rough"],
                    reflection_roughness_texture_influence=1.0, normalmap_texture=A[f"{base}_nor"], texture_scale=scale, diffuse_tint=tint)


M_SITE = pbr_tex("SiteGravel", "gravel_road", (1, 1), (0.95, 0.88, 0.78))
M_HAUL = pbr_tex("HaulRoad", "gravel_road", (1, 1), (0.72, 0.62, 0.5))
M_DIRT = pbr_tex("Dirt", "gravel_road", (1, 1), (0.55, 0.42, 0.3))
M_GRASS = pbr_tex("Grass", "sparse_grass", (1, 1), (0.62, 0.95, 0.42))
M_STEEL = material("TubSteel", "OmniPBR", diffuse_color_constant=(0.55, 0.56, 0.57), metallic_constant=0.6, reflection_roughness_constant=0.45)
M_CONCRETE = material("Concrete", "OmniPBR", diffuse_color_constant=(0.62, 0.61, 0.58), reflection_roughness_constant=0.85)
M_YELLOW = material("SiteYellow", "OmniPBR_ClearCoat", diffuse_color_constant=(0.93, 0.62, 0.04), reflection_roughness_constant=0.4,
                    enable_clearcoat=True, clearcoat_weight=0.6, clearcoat_reflection_roughness=0.1)
M_TRIM = material("Trim", "OmniPBR", diffuse_color_constant=(0.04, 0.042, 0.045), reflection_roughness_constant=0.6)
M_TYRE = material("Tyre", "OmniPBR", diffuse_color_constant=(0.03, 0.03, 0.032), reflection_roughness_constant=0.9)
M_RIM = material("Rim", "OmniPBR", diffuse_color_constant=(0.2, 0.21, 0.22), metallic_constant=1.0, reflection_roughness_constant=0.35)
M_LED = material("Led", "OmniPBR", diffuse_color_constant=(1, 1, 1), enable_emission=True, emissive_color=(1.0, 0.95, 0.85), emissive_intensity=2500.0)
M_BEACON = material("Beacon", "OmniPBR", diffuse_color_constant=(1.0, 0.45, 0.0), enable_emission=True, emissive_color=(1.0, 0.45, 0.02),
                    emissive_intensity=1800.0)
M_CONE = material("ConeOrange", "OmniPBR", diffuse_color_constant=(0.95, 0.28, 0.03), reflection_roughness_constant=0.5)
M_WHITE = material("ReflWhite", "OmniPBR", diffuse_color_constant=(0.93, 0.93, 0.9), reflection_roughness_constant=0.5)
M_RED = material("BarrierRed", "OmniPBR", diffuse_color_constant=(0.75, 0.08, 0.05), reflection_roughness_constant=0.5)
M_BRICK = material("Brick", "OmniPBR", diffuse_color_constant=(0.55, 0.22, 0.13), reflection_roughness_constant=0.85)
M_WOOD = material("Pallet", "OmniPBR", diffuse_color_constant=(0.55, 0.42, 0.26), reflection_roughness_constant=0.8)
M_CONTAINER = material("Container", "OmniPBR", diffuse_color_constant=(0.12, 0.3, 0.45), reflection_roughness_constant=0.55, metallic_constant=0.3)
M_FENCE = material("Fence", "OmniPBR", diffuse_color_constant=(0.7, 0.72, 0.74), metallic_constant=1.0, reflection_roughness_constant=0.4)
M_FOLIAGE = material("Foliage", "OmniPBR", diffuse_color_constant=(0.035, 0.085, 0.03), reflection_roughness_constant=0.95)
M_BARK = material("Bark", "OmniPBR", diffuse_color_constant=(0.18, 0.12, 0.08), reflection_roughness_constant=0.9)
# cargo: water (murky site water, refractive), heavy oil (glossy near-black), soil (matte, gravelly earth: the gravel texture,
# darkened and tinted, projected from above)
M_CARGO = {
    "water": material("CargoWater", "OmniGlass", glass_color=(0.66, 0.8, 0.78), glass_ior=1.333, depth=0.6, frosting_roughness=0.0, thin_walled=False),
    "oil": material("CargoOil", "OmniPBR", diffuse_color_constant=(0.035, 0.022, 0.008), reflection_roughness_constant=0.06, specular_level=0.6),
    "soil": pbr_tex("CargoSoil", "gravel_road", (1, 1), (0.5, 0.36, 0.24)),
}
LABEL = {"water": "WATER", "oil": "HEAVY OIL", "soil": "SOIL"}


def sticker(w):
    c = CARGOS[w]
    p = TEX / f"tub_{c}.png"
    im = Image.new("RGB", (1024, 256), (240, 236, 226))
    d = ImageDraw.Draw(im)
    try:
        fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 112)
        fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 64)
    except OSError:
        fb = fs = ImageFont.load_default()
    d.text((40, 30), LABEL[c], fill=(25, 28, 32), font=fb)
    d.text((44, 172), f"{META['M'][w]:.0f} kg", fill=(70, 74, 80), font=fs)
    d.rectangle([0, 0, 1023, 255], outline=(25, 28, 32), width=10)
    im.save(p)
    return material(f"Tub_{c}", "OmniPBR", diffuse_texture=str(p), reflection_roughness_constant=0.5)


# ----------------------------------------------------------------------------------------------- environment
def quad(x0, x1, y0, y1, z, uv):
    v = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    return v, np.array([[0, 1, 2], [0, 2, 3]]), np.tile([0, 0, 1.0], (4, 1)), v[:, :2] / uv


def ribbon(d0, d1, z, uv, step=4):
    idx = np.arange(0, len(CLs), step)
    P, Nn = CLs[idx], NM[idx]
    left, right = P + Nn * d1, P + Nn * d0
    v = np.concatenate([np.c_[right, np.full(len(P), z)], np.c_[left, np.full(len(P), z)]])
    m = len(P)
    i = np.arange(m - 1)
    f = np.stack([i, i + 1, i + 1 + m, i + m], -1)
    st = np.concatenate([np.c_[np.full(m, d0), S_CL[idx]], np.c_[np.full(m, d1), S_CL[idx]]]) / uv
    return v, tris(f), np.tile([0, 0, 1.0], (2 * m, 1)), st


def mound(c, r, h, n=28, m=10):
    """A dirt pile: a smooth dome on the ground."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = np.linspace(0, 1, m)
    R_, T_ = np.meshgrid(rr, th, indexing="ij")
    jit = 1 + 0.08 * np.sin(3 * T_ + c[0]) + 0.05 * np.cos(5 * T_ + c[1])
    x = c[0] + r * R_ * np.cos(T_) * jit
    y = c[1] + r * R_ * np.sin(T_) * jit
    z = h * (1 - R_**2) ** 1.3
    v = np.stack([x, y, z], -1).reshape(-1, 3)
    idx = np.arange(m * n).reshape(m, n)
    f = np.stack([idx[:-1], idx[1:], np.roll(idx[1:], -1, 1), np.roll(idx[:-1], -1, 1)], -1).reshape(-1, 4)
    f = tris(f)
    return v, f, vertex_normals(v, f), v[:, :2] / 2.0


def barrier(p, yaw):
    """A concrete jersey barrier, 2 m long, with a red-white band."""
    prof = np.array([[-0.3, 0.0], [-0.3, 0.08], [-0.2, 0.25], [-0.08, 0.8], [0.08, 0.8], [0.2, 0.25], [0.3, 0.08], [0.3, 0.0]])
    L = 2.0
    v = np.concatenate([np.c_[np.full(len(prof), -L / 2), prof], np.c_[np.full(len(prof), L / 2), prof]])
    m = len(prof)
    i = np.arange(m - 1)
    f = [np.stack([i, i + m, i + 1 + m, i + 1], -1)]
    f.append(np.array([[0, 1, 2, 3], [0, 3, 4, 7], [4, 5, 6, 7]])[:, ::-1])
    f.append(np.array([[0, 1, 2, 3], [0, 3, 4, 7], [4, 5, 6, 7]]) + m)
    f = tris(np.concatenate(f))
    R = rot(yaw)
    v = v @ R.T + [p[0], p[1], 0]
    band = rounded_box((L + 0.004, 0.17, 0.12), 0.01)
    bv = band[0] @ R.T + [p[0], p[1], 0.62]
    return (v, f, vertex_normals(v, f)), (bv, tris(band[1]), band[2] @ R.T)


def build_environment():
    v, f, n, st = quad(-60, 60, -60, 60, -0.01, 3.0)
    mesh_prim("/World/Env/Site", v, f, n, st, M_SITE)
    v, f, n, st = ribbon(-3.4, 3.4, -0.003, 3.0)
    mesh_prim("/World/Env/HaulRoad", v, f, n, st, M_HAUL)
    G = 900.0
    v, f, n, st = quad(-G, G, -G, G, -0.03, 5.0)
    mesh_prim("/World/Env/Grass", v, f, n, st, M_GRASS)
    # barriers along the outside of the turn and the straights
    conc, bands = [], []
    for s in np.arange(-6, S_CL[-200] + 6, 2.15):
        i = int(np.argmin(np.abs(S_CL - s)))
        p = CLs[i] - NM[i] * 5.0
        yaw = math.atan2(TG[i, 1], TG[i, 0])
        c_, b_ = barrier(p, yaw)
        conc.append(c_)
        bands.append(b_)
    v, f, n = merge(conc)
    mesh_prim("/World/Env/Barriers", v, f, n, None, M_CONCRETE)
    v, f, n = merge(bands[::2])
    mesh_prim("/World/Env/BandsR", v, f, n, None, M_RED)
    v, f, n = merge(bands[1::2])
    mesh_prim("/World/Env/BandsW", v, f, n, None, M_WHITE)
    # cones on the inside of the route
    cv, cf, cn = revolve([(0.0, 0.7), (0.03, 0.69), (0.16, 0.05), (0.16, 0.0)], n=24)
    cones = []
    for s in np.arange(-4, S_CL[-200] + 4, 3.0):
        i = int(np.argmin(np.abs(S_CL - s)))
        p = CLs[i] + NM[i] * 4.6
        cones.append((cv[:, [0, 2, 1]] + [p[0], p[1], 0.0], cf[:, ::-1], cn[:, [0, 2, 1]]))
    v, f, n = merge(cones)
    mesh_prim("/World/Env/Cones", v, f, n, None, M_CONE)
    # dirt mounds, a brick pallet stack, a site container, a fence with trees beyond
    rng = np.random.default_rng(11)
    # dirt piles outside the turn's far side, kept 8 m or more from the route
    cands = [np.array(c) for c in ((-6.0, 9.0), (-3.0, 14.0), (12.0, -4.0), (16.0, 2.0), (-8.0, 15.0), (14.0, 8.0))]
    far = [c for c in cands if np.min(np.linalg.norm(CLs - c, axis=1)) > 8.0][:3]
    parts = [mound(c, r, h) for c, (r, h) in zip(far, ((3.2, 1.6), (2.4, 1.1), (2.8, 1.3)))]
    V, F, N_, ST, o = [], [], [], [], 0
    for v, f, n, st in parts:
        V.append(v)
        F.append(f + o)
        N_.append(n)
        ST.append(st)
        o += len(v)
    mesh_prim("/World/Env/Mounds", np.concatenate(V), np.concatenate(F), np.concatenate(N_), np.concatenate(ST), M_DIRT)
    pal, bricks = [], []
    for j, c in enumerate([(-4.0, -8.5), (-2.6, -8.5), (-3.3, -9.9)]):
        pal.append(place(rounded_box((1.2, 1.0, 0.14), 0.01), (c[0], c[1], 0.07)))
        for z in range(3 + (j % 2)):
            bricks.append(place(rounded_box((1.1, 0.95, 0.24), 0.01), (c[0], c[1], 0.14 + 0.12 + z * 0.25)))
    v, f, n = merge(pal)
    mesh_prim("/World/Env/Pallets", v, f, n, None, M_WOOD)
    v, f, n = merge(bricks)
    mesh_prim("/World/Env/Bricks", v, f, n, None, M_BRICK)
    end = CLs[-200]
    tg_end = TG[-200]
    nm_end = NM[-200]
    cpos = end + tg_end * 10.0 - nm_end * 7.0
    cyaw = math.atan2(tg_end[1], tg_end[0])
    v, f, n = rounded_box((6.06, 2.44, 2.59), 0.03)
    R = rot(cyaw)
    mesh_prim("/World/Env/Container", v @ R.T + [cpos[0], cpos[1], 1.295], tris(f), n @ R.T, None, M_CONTAINER)
    posts, rails = [], []
    for side in range(4):
        for t in np.arange(-34, 34, 2.5):
            p = [(t, -34), (34, t), (-t, 34), (-34, -t)][side]
            posts.append(tube([p[0], p[1], 0], [p[0], p[1], 2.0], 0.03, 8))
        a0 = [(-34, -34), (34, -34), (34, 34), (-34, 34)][side]
        a1 = [(34, -34), (34, 34), (-34, 34), (-34, -34)][side]
        for z in (0.1, 1.0, 1.95):
            rails.append(tube([a0[0], a0[1], z], [a1[0], a1[1], z], 0.02, 8))
    v, f, n = merge(posts + rails)
    mesh_prim("/World/Env/Fence", v, f, n, None, M_FENCE)
    fol, trunk = [], []
    fv_, ff_, fn_ = revolve([(0.0, 1.0), (0.42, 0.45), (0.3, 0.45), (0.5, 0.0), (0.0, 0.0)], n=10)
    tv_, tf_, tn_ = revolve([(0.08, 0.0), (0.08, 1.0)], n=8)
    for _ in range(700):
        p = rng.uniform([-200, -200], [200, 200])
        if np.abs(p).max() < 42:
            continue
        h = rng.uniform(7, 15)
        w = h * rng.uniform(0.32, 0.45)
        fol.append((fv_[:, [0, 2, 1]] * [w, w, h] + [p[0], p[1], 0.15 * h], ff_[:, ::-1], fn_[:, [0, 2, 1]]))
        trunk.append((tv_[:, [0, 2, 1]] * [1.6, 1.6, 0.2 * h] + [p[0], p[1], 0], tf_[:, ::-1], tn_[:, [0, 2, 1]]))
    for nm, parts_, m in (("Foliage", fol, M_FOLIAGE), ("Trunks", trunk, M_BARK)):
        v, f, n = merge(parts_)
        mesh_prim(f"/World/Env/{nm}", v, f, n, None, m)
    dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
    dome.CreateTextureFileAttr().Set(str(ASSETS / "sky_4k.hdr"))
    dome.CreateTextureFormatAttr().Set("latlong")
    dome.CreateIntensityAttr().Set(a.dome)


# ----------------------------------------------------------------------------------------------- cargo robot (robot frame: origin on the
# ground under the chassis centre, as in cargo_robot.py)
def wheel_meshes(r, w):
    lugs = []
    prof = [(0.55 * r, -w / 2), (0.86 * r, -w / 2 - 0.004), (0.97 * r, -w / 2 + 0.015), (r, -w / 2 + 0.04), (r, w / 2 - 0.04),
            (0.97 * r, w / 2 - 0.015), (0.86 * r, w / 2 + 0.004), (0.55 * r, w / 2)]
    tyre = revolve(prof, n=56)
    for j in range(24):                                                 # tread lugs, alternating
        th = 2 * np.pi * j / 24
        y0 = -w / 4 if j % 2 else w / 4
        lv, lf, ln = rounded_box((0.06, w * 0.42, 0.03), 0.008)
        Rl = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
        lugs.append(((lv + [0, y0, r + 0.008]) @ Rl.T, lf, ln @ Rl.T))
    rim = revolve([(0.0, w / 2 - 0.01), (0.56 * r, w / 2 - 0.01), (0.56 * r, -w / 2 + 0.01), (0.0, -w / 2 + 0.01)], n=36)
    hub = place(revolve([(0.0, 0.03), (0.12 * r, 0.03), (0.12 * r, -0.03), (0.0, -0.03)], n=16), (0, w / 2 - 0.01, 0))
    return merge([tyre] + lugs), merge([rim, hub])


def build_robot(w):
    root = f"/World/Robot{w}"
    _, op = xform_prim(root)
    ch = META["chassis"]
    sx, sy, sz = ch["size"]
    z0 = ch["z0"]
    yellow = [place(rounded_box((sx, sy, sz), 0.07), (0, 0, z0 + sz / 2)),
              place(rounded_box((0.1, 0.1, 0.62), 0.02), (0.62, 0.0, z0 + sz + 0.31)),          # sensor mast
              place(rounded_box((0.24, 0.34, 0.08), 0.02), (0.62, 0.0, z0 + sz + 0.62))]
    trim = [place(rounded_box((sx + 0.06, sy + 0.04, 0.08), 0.03), (0, 0, z0 + 0.05)),
            place(rounded_box((0.08, sy * 0.9, 0.12), 0.03), (sx / 2 + 0.03, 0, z0 + 0.12)),       # bumpers
            place(rounded_box((0.08, sy * 0.9, 0.12), 0.03), (-sx / 2 - 0.03, 0, z0 + 0.12))]
    for yy in (0.62, -0.62):                                                                    # wheel arches
        for xx in (0.55, -0.55):
            trim.append(place(rounded_box((0.7, 0.06, 0.1), 0.03), (xx, np.sign(yy) * (sy / 2 + 0.03), 0.62)))
    lv, lf, ln = revolve([(0.0, 0.045), (0.07, 0.045), (0.07, -0.045), (0.0, -0.045)], n=28)    # lidar puck
    trim.append((lv[:, [0, 2, 1]] + [0.62, 0.0, z0 + sz + 0.71], lf[:, ::-1], ln[:, [0, 2, 1]]))
    led = [place(rounded_box((0.014, 0.16, 0.06), 0.01), (sx / 2 + 0.002, y, z0 + 0.24)) for y in (-0.33, 0.33)]
    bv, bf, bn = revolve([(0.0, 0.06), (0.045, 0.06), (0.05, -0.0), (0.0, -0.0)], n=20)      # beacon
    beacon = [(bv[:, [0, 2, 1]] + [0.62, 0.12, z0 + sz + 0.66], bf[:, ::-1], bn[:, [0, 2, 1]])]
    for nm, parts, m in (("Yellow", yellow, M_YELLOW), ("Trim", trim, M_TRIM), ("Led", led, M_LED), ("Beacon", beacon, M_BEACON)):
        v, f, n = merge(parts)
        mesh_prim(f"{root}/{nm}", v, f, n, None, m)
    # open steel tub: four walls and a floor, 2 cm plate, with a top rim and vertical ribs
    L, Wd, Ht = TUB
    t = 0.02
    walls = [place(rounded_box((L + 2 * t, t, Ht), 0.004), (0, s * (Wd / 2 + t / 2), DECK + Ht / 2)) for s in (-1, 1)]
    walls += [place(rounded_box((t, Wd, Ht), 0.004), (s * (L / 2 + t / 2), 0, DECK + Ht / 2)) for s in (-1, 1)]
    walls.append(place(rounded_box((L + 2 * t, Wd + 2 * t, t), 0.004), (0, 0, DECK - t / 2)))
    rim = [place(rounded_box((L + 0.1, 0.05, 0.04), 0.01), (0, s * (Wd / 2 + 0.025), DECK + Ht)) for s in (-1, 1)]
    rim += [place(rounded_box((0.05, Wd + 0.1, 0.04), 0.01), (s * (L / 2 + 0.025), 0, DECK + Ht)) for s in (-1, 1)]
    for x in (-0.44, 0.44):
        rim += [place(rounded_box((0.04, 0.03, Ht), 0.008), (x, s * (Wd / 2 + t + 0.015), DECK + Ht / 2)) for s in (-1, 1)]
    v, f, n = merge(walls + rim)
    mesh_prim(f"{root}/Tub", v, f, n, None, M_STEEL)
    sm = sticker(w)
    for s in (1, -1):                                                   # cargo labels on both long sides, between the ribs
        yy = s * (Wd / 2 + t + 0.003)
        xs = (-0.38, 0.38) if s < 0 else (0.38, -0.38)
        v = np.array([[xs[0], yy, DECK + 0.13], [xs[1], yy, DECK + 0.13], [xs[1], yy, DECK + 0.32], [xs[0], yy, DECK + 0.32]])
        st = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
        mesh_prim(f"{root}/Label{'L' if s > 0 else 'R'}", v, np.array([[0, 1, 2], [0, 2, 3]]), np.tile([0, s, 0.0], (4, 1)), st, sm)
    _, lop = xform_prim(f"{root}/Cargo")
    lop.Set(mat4(np.eye(3), [0, 0, DECK]))
    lm = UsdGeom.Mesh.Define(stage, f"{root}/Cargo/Surface")
    lm.CreateSubdivisionSchemeAttr().Set("none")
    if CARGOS[w] == "water":
        no_shadow(lm)
    bind(lm, M_CARGO[CARGOS[w]])
    wheels = []
    (tv, tf, tn), (rv, rf, rn) = wheel_meshes(R_WHEEL, 0.22)
    for j, hub in enumerate(WHEELS):
        sgn = 1 if hub[1] > 0 else -1
        fl = np.diag([1, sgn, 1.0])
        _, sop = xform_prim(f"{root}/W{j}")
        _, wop = xform_prim(f"{root}/W{j}/Spin")
        mesh_prim(f"{root}/W{j}/Spin/Tyre", tv @ fl, tf if sgn > 0 else tf[:, ::-1], tn @ fl, None, M_TYRE)
        mesh_prim(f"{root}/W{j}/Spin/Rim", rv @ fl, rf if sgn > 0 else rf[:, ::-1], rn @ fl, None, M_RIM)
        wheels.append((sop, wop, np.array([hub[0], hub[1], R_WHEEL]), hub[0] > 0))
    return op, wheels, lm


# ----------------------------------------------------------------------------------------------- per frame
def update(fr, robots):
    k = int(STEP[fr])
    for w, (op, wheels, lm) in enumerate(robots):
        o = ORIG[k, w].copy()
        o[:2] += lane_shift(ORIG[k, w, :2], w)
        op.Set(mat4(ROT[k, w], o))
        for sop, wop, hub, steered in wheels:
            sop.Set(mat4(rot(STEER[k, w] if steered else 0.0), hub))
            ang = SPIN[k, w]
            wop.Set(mat4(np.array([[math.cos(ang), 0, math.sin(ang)], [0, 1, 0], [-math.sin(ang), 0, math.cos(ang)]]), [0, 0, 0]))
        z = np.load(Path(a.meshes) / f"f{fr:04d}_t{w:02d}.npz")
        v, f = z["v"].astype(np.float32), np.ascontiguousarray(z["f"][:, ::-1])   # marching cubes faces inward: reverse
        set_mesh(lm, v, f, vertex_normals(v, f))
        if CARGOS[w] == "soil":                                     # texture coordinates: top-down projection, ~0.35 m per tile
            UsdGeom.PrimvarsAPI(lm).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
                Vt.Vec2fArray.FromNumpy(np.ascontiguousarray((v[:, :2] + 0.3 * v[:, 2:3]) / 0.35, np.float32)))


# ----------------------------------------------------------------------------------------------- camera: high 3/4 view of the group,
# on its smoothed centre and heading, looking down into the tubs
cam = UsdGeom.Camera.Define(stage, "/World/Cam")
cam_op = cam.AddTransformOp()
cam.CreateHorizontalApertureAttr().Set(36.0)
cam.CreateVerticalApertureAttr().Set(36.0 * H / W)
cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 5000.0))


def gsmooth(x, sigma):
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    xp = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    return np.stack([np.convolve(xp[:, c], k, mode="valid") for c in range(x.shape[1])], -1)


CAM_P = gsmooth(CL, 240)
CAM_H = gsmooth(np.unwrap(HEAD.mean(1))[:, None], 300)[:, 0]


def look_at(eye, target, focal):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    cam_op.Set(mat4(np.stack([r, u, -f], 1), eye))
    cam.GetFocalLengthAttr().Set(float(focal))
    cam.GetFStopAttr().Set(0.0)


def shot(fr):
    k = int(STEP[fr])
    u = fr / max(NF - 1, 1)
    Rh = rot(CAM_H[k])
    p = np.r_[CAM_P[k], 0.0]
    arm = np.array([3.4 - 0.8 * u, -3.9 + 0.4 * u, 4.3])               # ahead and to the right, looking back down at the group
    look_at(Rh @ arm + p, Rh @ np.array([-0.3, 0.0, 0.6]) + p, 24.0)


# ----------------------------------------------------------------------------------------------- render
build_environment()
robots = [build_robot(w) for w in range(NW_)]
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
s.set("/omni/replicator/captureOnPlay", False)
rp = rep.create.render_product("/World/Cam", (W, H))
writer = rep.WriterRegistry.get("BasicWriter")
writer.initialize(output_dir=a.out, rgb=True)
frames = list(range(NF))
if a.frames:
    f0, f1 = (int(x) for x in a.frames.split(","))
    frames = [f for f in frames if f0 <= f <= f1]
frames = frames[::a.every]
print(f"[cargo] frames {len(frames)} cargos {CARGOS} lanes {LANE.tolist()}", flush=True)
update(frames[0], robots)
shot(frames[0])
for _ in range(4):
    rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
writer.attach([rp])
t0 = time.time()
for j, fr in enumerate(frames):
    update(fr, robots)
    shot(fr)
    rep.orchestrator.step(rt_subframes=1 if a.realtime else 2, delta_time=0.0, pause_timeline=True)
    if j % 20 == 0:
        print(f"[cargo] frame {j + 1}/{len(frames)} ({(time.time() - t0) / (j + 1):.2f} s/frame)", flush=True)
rep.orchestrator.wait_until_complete()
print(f"[cargo] done {len(frames)} frames in {time.time() - t0:.0f}s -> {a.out}", flush=True)
app.close()
