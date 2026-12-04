"""Render the wheeled delivery robot of ``robot_demo.py`` in Isaac Sim (RTX path tracing): the robot, its open water tank and the
two-way coupled FLIP liquid, on a paved path with a cone it swerves around.

    CUDA_VISIBLE_DEVICES=1 $ISAACSIM/python.sh tools/render/robot_scene.py OUT_DIR --capture ROUTE.npz --meshes MESH_DIR --assets DIR
        [--res 1920x1080] [--spp 64] [--frames A,B]

ROUTE.npz: ``robot_demo.py`` output (one world; body pose at 240 Hz, particles every ``capture_every`` steps); MESH_DIR:
``mesh_liquid.py`` meshes of its particles (``f{frame:04d}_t00.npz``, tank frame: origin at the tank-floor centre). The geometry
matches the simulated one: chassis, mast and deck, a 0.5 m tank on a 1.0 m deck, drive wheels at +-0.25 m, four casters.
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
ap.add_argument("--realtime", action="store_true")
ap.add_argument("--frost", type=float, default=0.01, help="tank wall frosting roughness")
ap.add_argument("--water", default="0.62,0.86,0.93", help="water glass colour")
ap.add_argument("--water-depth", type=float, default=1.1)
ap.add_argument("--flip", type=int, default=1, help="reverse the liquid meshes' winding (marching cubes faces inward)")
ap.add_argument("--side", type=float, default=1.0, help="camera side: 1 left of the robot (+y), -1 right")
a = ap.parse_args()
W, H = (int(x) for x in a.res.split("x"))

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": W, "height": H, "anti_aliasing": 3})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.commands  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt  # noqa: E402

ASSETS = Path(a.assets)

# ----------------------------------------------------------------------------------------------- data
Z = np.load(a.capture)
META = json.loads(str(Z["meta"]))
EVERY = int(META["capture_every"])
Q = Z["q"][:, 0].astype(np.float64)                  # [K, 7] body (COM) pose after each 240 Hz step: p, quat (x y z w)
QD = Z["qd"][:, 0].astype(np.float64)
DT = float(META["dt"])
COM = np.array(META["com"])
DECK = float(META["deck"])
TANK = META["tank"]
HALF_TRACK = float(META["half_track"])
NF = len(Z["particles"])
STEP = np.minimum(np.arange(NF) * EVERY, len(Q) - 1)   # frame f: particles taken before step f*EVERY, i.e. after step f*EVERY-1
STEP = np.maximum(STEP - 1, 0)
R_WHEEL, R_CASTER = 0.1, 0.045


def quat_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


ROT = np.array([quat_R(q[3:]) for q in Q])
HEAD = np.arctan2(ROT[:, 1, 0], ROT[:, 0, 0])
vf = (QD[:, 0] * np.cos(HEAD) + QD[:, 1] * np.sin(HEAD))
wz = QD[:, 5]
SPIN_L = np.cumsum((vf - wz * HALF_TRACK) * DT) / R_WHEEL
SPIN_R = np.cumsum((vf + wz * HALF_TRACK) * DT) / R_WHEEL
SPIN_C = np.cumsum(vf * DT) / R_CASTER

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
A = {k: str(ASSETS / f"{k}_2k.jpg") for k in ["asphalt_02_diff", "asphalt_02_rough", "asphalt_02_nor", "sparse_grass_diff",
                                               "sparse_grass_rough", "sparse_grass_nor", "metal_plate_diff", "metal_plate_rough",
                                               "metal_plate_nor"]}


def pbr_tex(name, base, scale=(1, 1), tint=(1, 1, 1)):
    return material(name, "OmniPBR", diffuse_texture=A[f"{base}_diff"], reflectionroughness_texture=A[f"{base}_rough"],
                    reflection_roughness_texture_influence=1.0, normalmap_texture=A[f"{base}_nor"], texture_scale=scale, diffuse_tint=tint)


M_ASPH = pbr_tex("Asphalt", "asphalt_02", (1, 1), (0.85, 0.85, 0.87))
M_GRASS = pbr_tex("Grass", "sparse_grass", (1, 1), (0.62, 0.95, 0.42))
M_PLATE = pbr_tex("Plate", "metal_plate", (1, 1), (0.45, 0.47, 0.5))
M_PAINT_W = material("PaintWhite", "OmniPBR", diffuse_color_constant=(0.93, 0.93, 0.9), reflection_roughness_constant=0.55)
M_BODY = material("RobotShell", "OmniPBR_ClearCoat", diffuse_color_constant=(0.88, 0.89, 0.9), metallic_constant=0.1,
                  reflection_roughness_constant=0.35, enable_clearcoat=True, clearcoat_weight=1.0, clearcoat_reflection_roughness=0.05)
M_ACCENT = material("Accent", "OmniPBR", diffuse_color_constant=(0.16, 0.47, 0.84), reflection_roughness_constant=0.4)
M_TRIM = material("Trim", "OmniPBR", diffuse_color_constant=(0.04, 0.042, 0.045), reflection_roughness_constant=0.6)
M_TYRE = material("Tyre", "OmniPBR", diffuse_color_constant=(0.025, 0.025, 0.027), reflection_roughness_constant=0.85)
M_RIM = material("Rim", "OmniPBR", diffuse_color_constant=(0.75, 0.76, 0.78), metallic_constant=1.0, reflection_roughness_constant=0.22)
M_LED = material("Led", "OmniPBR", diffuse_color_constant=(1, 1, 1), enable_emission=True, emissive_color=(0.75, 0.9, 1.0), emissive_intensity=2500.0)
M_TAIL = material("Taillight", "OmniPBR", diffuse_color_constant=(0.6, 0.02, 0.02), enable_emission=True, emissive_color=(1.0, 0.05, 0.03),
                  emissive_intensity=1500.0)
M_ACRYLIC = material("Acrylic", "OmniGlass", glass_color=(0.97, 0.98, 0.99), glass_ior=1.49, frosting_roughness=a.frost, thin_walled=True)
M_FRAME = material("Aluminium", "OmniPBR", diffuse_color_constant=(0.72, 0.74, 0.76), metallic_constant=1.0, reflection_roughness_constant=0.3)
M_CONE = material("ConeOrange", "OmniPBR", diffuse_color_constant=(0.95, 0.28, 0.03), reflection_roughness_constant=0.5)
M_LIQ = material("Water", "OmniGlass", glass_color=tuple(float(x) for x in a.water.split(",")), glass_ior=1.333, depth=a.water_depth,
                 frosting_roughness=0.0, thin_walled=False)
M_FOLIAGE = material("Foliage", "OmniPBR", diffuse_color_constant=(0.035, 0.085, 0.03), reflection_roughness_constant=0.95)
M_BARK = material("Bark", "OmniPBR", diffuse_color_constant=(0.18, 0.12, 0.08), reflection_roughness_constant=0.9)


# ----------------------------------------------------------------------------------------------- environment
X_END = float(Q[-1, 0])
i_peak = int(np.argmax(Q[:, 1]))
y_peak = float(Q[i_peak, 1])
CONE_XY = np.array([Q[i_peak, 0], y_peak - 0.28 - 0.17 - 0.08])   # beside the swerve's apex: the robot's lane, cleared by 8 cm


def quad(x0, x1, y0, y1, z, uv):
    v = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    return v, np.array([[0, 1, 2], [0, 2, 3]]), np.tile([0, 0, 1.0], (4, 1)), v[:, :2] / uv


def build_environment():
    v, f, n, st = quad(-30, 40, -2.0, 2.0, 0.0, 4.0)
    mesh_prim("/World/Env/Path", v, f, n, st, M_ASPH)
    parts = [quad(-30, 40, y - 0.05, y + 0.05, 0.004, 1)[:3] for y in (-1.9, 1.9)]
    for x0 in np.arange(-30, 40, 2.0):                                     # dashed centre guide
        parts.append(quad(x0, x0 + 0.8, -0.03, 0.03, 0.004, 1)[:3])
    v, f, n = merge(parts)
    mesh_prim("/World/Env/Paint", v, f, n, None, M_PAINT_W)
    G = 800.0
    v, f, n, st = quad(-G, G, -G, G, -0.02, 5.0)
    mesh_prim("/World/Env/Ground", v, f, n, st, M_GRASS)
    cv, cf, cn = revolve([(0.0, 0.55), (0.03, 0.54), (0.13, 0.05), (0.13, 0.0)], n=28)
    bv, bf, bn = rounded_box((0.34, 0.34, 0.035), 0.015)
    cones = [(cv[:, [0, 2, 1]] + [*CONE_XY, 0.03], cf[:, ::-1], cn[:, [0, 2, 1]]), (bv + [*CONE_XY, 0.0175], bf, bn)]
    for x in np.arange(-10, 30, 5.0):                                       # edge markers
        for y in (-2.4, 2.4):
            cones.append((cv[:, [0, 2, 1]] * [0.8, 0.8, 0.8] + [x, y, 0.03], cf[:, ::-1], cn[:, [0, 2, 1]]))
    v, f, n = merge(cones)
    mesh_prim("/World/Env/Cones", v, f, n, None, M_CONE)
    rng = np.random.default_rng(3)
    fol, trunk = [], []
    fv_, ff_, fn_ = revolve([(0.0, 1.0), (0.42, 0.45), (0.3, 0.45), (0.5, 0.0), (0.0, 0.0)], n=10)
    tv_, tf_, tn_ = revolve([(0.08, 0.0), (0.08, 1.0)], n=8)
    for _ in range(500):
        p = rng.uniform([-120, -120], [160, 120])
        if abs(p[1]) < 14 or rng.random() < 0.4 and abs(p[1]) < 30:
            continue
        h = rng.uniform(6, 14)
        w = h * rng.uniform(0.32, 0.45)
        fol.append((fv_[:, [0, 2, 1]] * [w, w, h] + [p[0], p[1], 0.15 * h], ff_[:, ::-1], fn_[:, [0, 2, 1]]))
        trunk.append((tv_[:, [0, 2, 1]] * [1.6, 1.6, 0.2 * h] + [p[0], p[1], 0], tf_[:, ::-1], tn_[:, [0, 2, 1]]))
    for nm, parts, m in (("Foliage", fol, M_FOLIAGE), ("Trunks", trunk, M_BARK)):
        v, f, n = merge(parts)
        mesh_prim(f"/World/Env/{nm}", v, f, n, None, m)
    dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
    dome.CreateTextureFileAttr().Set(str(ASSETS / "sky_4k.hdr"))
    dome.CreateTextureFormatAttr().Set("latlong")
    dome.CreateIntensityAttr().Set(a.dome)


# ----------------------------------------------------------------------------------------------- robot (robot frame: origin on the ground
# under the chassis centre, as in robot_demo.py)
def wheel_meshes(r, w):
    tyre = revolve([(0.62 * r, -w / 2), (0.9 * r, -w / 2 - 0.002), (r, -w / 2 + 0.01), (r, w / 2 - 0.01), (0.9 * r, w / 2 + 0.002), (0.62 * r, w / 2)], n=40)
    rim = revolve([(0.0, w / 2 - 0.004), (0.64 * r, w / 2 - 0.004), (0.64 * r, -w / 2 + 0.004), (0.0, -w / 2 + 0.004)], n=32)
    return tyre, rim


def build_robot():
    root, op = xform_prim("/World/Robot")
    tk = TANK
    shell = [place(rounded_box((0.8, 0.56, 0.25), 0.06), (0, 0, 0.08 + 0.125)),
             place(rounded_box((0.26, 0.26, 0.67), 0.04), (0, 0, 0.33 + 0.335)),
             place(rounded_box((0.62, 0.62, 0.04), 0.012), (0, 0, DECK - 0.02))]
    accent = [place(rounded_box((0.81, 0.565, 0.035), 0.015), (0, 0, 0.27))]
    lv, lf, ln = revolve([(0.0, 0.035), (0.055, 0.035), (0.055, -0.035), (0.0, -0.035)], n=28)   # lidar puck, about y -> z up
    trim = [place(rounded_box((0.82, 0.58, 0.06), 0.025), (0, 0, 0.1)),
            (lv[:, [0, 2, 1]] + [0.24, 0.0, 0.37], lf[:, ::-1], ln[:, [0, 2, 1]])]
    led = [place(rounded_box((0.012, 0.36, 0.03), 0.006), (0.402, 0, 0.22))]
    tail = [place(rounded_box((0.012, 0.12, 0.03), 0.006), (-0.402, y, 0.22)) for y in (-0.18, 0.18)]
    for nm, parts, m in (("Shell", shell, M_BODY), ("Accent", accent, M_ACCENT), ("Trim", trim, M_TRIM), ("Led", led, M_LED),
                         ("Tail", tail, M_TAIL)):
        v, f, n = merge(parts)
        mesh_prim(f"/World/Robot/{nm}", v, f, n, None, m)
    # open tank: acrylic walls and floor (a thin-walled box, top face removed), an aluminium rim and corner posts
    v, f, n = rounded_box((tk[0] + 0.012, tk[1] + 0.012, tk[2]), 0.01)
    keep = ~np.all(v[tris(f)][:, :, 2] > tk[2] / 2 - 1e-6, axis=1)
    no_shadow(mesh_prim("/World/Robot/Tank", v + [0, 0, DECK + tk[2] / 2], tris(f)[keep], n, None, M_ACRYLIC))
    L, Wd, z0, z1, rr = tk[0] / 2 + 0.008, tk[1] / 2 + 0.008, DECK, DECK + tk[2], 0.009
    cs = [(-L, -Wd), (L, -Wd), (L, Wd), (-L, Wd)]
    bars = [tube([*cs[i], z1], [*cs[(i + 1) % 4], z1], rr) for i in range(4)]
    bars += [tube([*c, z0], [*c, z1], rr) for c in cs]
    v, f, n = merge(bars)
    mesh_prim("/World/Robot/TankFrame", v, f, n, None, M_FRAME)
    lx, lop = xform_prim("/World/Robot/Liquid")
    lop.Set(mat4(np.eye(3), [0, 0, DECK]))
    lm = UsdGeom.Mesh.Define(stage, "/World/Robot/Liquid/Surface")
    lm.CreateSubdivisionSchemeAttr().Set("none")
    no_shadow(lm)
    bind(lm, M_LIQ)
    wheels = []
    (tv, tf, tn), (rv, rf, rn) = wheel_meshes(R_WHEEL, 0.05)
    for nm, y in (("WL", HALF_TRACK + 0.04), ("WR", -HALF_TRACK - 0.04)):
        _, wop = xform_prim(f"/World/Robot/{nm}")
        mesh_prim(f"/World/Robot/{nm}/Tyre", tv, tf, tn, None, M_TYRE)
        mesh_prim(f"/World/Robot/{nm}/Rim", rv, rf, rn, None, M_RIM)
        wheels.append((wop, np.array([0.0, y, R_WHEEL])))
    (tv, tf, tn), (rv, rf, rn) = wheel_meshes(R_CASTER, 0.03)
    for j, (x, y) in enumerate([(0.33, 0.22), (0.33, -0.22), (-0.33, 0.22), (-0.33, -0.22)]):
        _, wop = xform_prim(f"/World/Robot/C{j}")
        mesh_prim(f"/World/Robot/C{j}/Tyre", tv, tf, tn, None, M_TYRE)
        mesh_prim(f"/World/Robot/C{j}/Rim", rv, rf, rn, None, M_RIM)
        wheels.append((wop, np.array([x, y, R_CASTER])))
    return op, wheels, lm


# ----------------------------------------------------------------------------------------------- per frame
def robot_pose(k):
    """Robot-frame origin in the world: the body's COM sits at ``COM`` in the robot frame."""
    R = ROT[k]
    return R, Q[k, :3] - R @ COM


def update(fr, op, wheels, lm):
    k = int(STEP[fr])
    R, t = robot_pose(k)
    op.Set(mat4(R, t))
    for j, (wop, hub) in enumerate(wheels):
        ang = SPIN_L[k] if j == 0 else SPIN_R[k] if j == 1 else SPIN_C[k]
        Rw = np.array([[math.cos(ang), 0, math.sin(ang)], [0, 1, 0], [-math.sin(ang), 0, math.cos(ang)]])
        wop.Set(mat4(Rw, hub))                                      # the wheel meshes revolve about y, the axle
    z = np.load(Path(a.meshes) / f"f{fr:04d}_t00.npz")
    v, f = z["v"].astype(np.float32), z["f"]
    if a.flip:
        f = np.ascontiguousarray(f[:, ::-1])
    set_mesh(lm, v, f, vertex_normals(v, f))


# ----------------------------------------------------------------------------------------------- camera: a 3/4 rig on the robot's
# smoothed heading and position (the swerve turns the view gently, the body's own roll and pitch stay visible)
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


CAM_P = gsmooth(Q[:, :2], 240)
CAM_H = gsmooth(np.unwrap(HEAD)[:, None], 360)[:, 0]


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
    arm = np.array([-2.1 + 0.5 * u, a.side * (2.5 + 0.2 * u), 1.7])
    look_at(Rh @ arm + p, Rh @ np.array([0.3, 0.0, 0.72]) + p, 28.0)


# ----------------------------------------------------------------------------------------------- render
build_environment()
op, wheels, lm = build_robot()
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
print(f"[robot] frames {len(frames)} cone {CONE_XY.round(2)} apex y {y_peak:.2f} at x {Q[i_peak, 0]:.2f}", flush=True)
update(frames[0], op, wheels, lm)
shot(frames[0])
for _ in range(4):
    rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
writer.attach([rp])
t0 = time.time()
for j, fr in enumerate(frames):
    update(fr, op, wheels, lm)
    shot(fr)
    rep.orchestrator.step(rt_subframes=1 if a.realtime else 2, delta_time=0.0, pause_timeline=True)
    if j % 20 == 0:
        print(f"[robot] frame {j + 1}/{len(frames)} ({(time.time() - t0) / (j + 1):.2f} s/frame)", flush=True)
rep.orchestrator.wait_until_complete()
print(f"[robot] done {len(frames)} frames in {time.time() - t0:.0f}s -> {a.out}", flush=True)
app.close()
