"""Four-way inputs for one plan of one decision: the PLiMB FLIP reference, ours, the rigid-payload baseline and the Qi pendulum.

    ~/miniforge3/envs/pw/bin/python tools/render/compare_build4.py REF_CLONE.npz WM.npz RIGID.npz FRAC.npy MESH_REF OUT --plan 5

REF_CLONE.npz: the decision re-run with its scored start state (``run_plans_capture``; particles of the shown truck only, meshed into
MESH_REF as truck 0). WM.npz: ours and Q on the same rows (``wm_predict2.py``). RIGID.npz: the paper's rigid-cargo Newton runs
(``ref/response2/p10/rigid/p7_R.npz``, branched from the FLIP T0 state). Every side is a single-truck capture that ``scene.py`` renders.

  reference - the logged truck, FLIP surface.
  ours      - pose from the predicted series (``compare_lib.predicted_log``), liquid from the ROM state (first sloshing mode).
  Qi        - pose from the fast prior with Qi's pendulum as the liquid (the paper's Q arm: no learned correction), liquid from the
              pendulum's centre-of-mass shift ``mu l_p sin(theta)`` per axis, drawn the same way.
  rigid     - the logged Newton truck of the rigid run; the liquid is a rigid mass, drawn flat.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_lib import IX, NAMES, T60, ModeSurface, label_offsets, predicted_log

ap = argparse.ArgumentParser()
for x in ("ref", "wm", "rigid", "frac", "mesh_ref", "out"):
    ap.add_argument(x)
ap.add_argument("--plan", type=int, required=True, help="candidate number within the decision")
a = ap.parse_args()

OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
Z = np.load(a.ref, mmap_mode="r")
Kp = int(Z["Kp"])
LOG = np.array(Z["log"][Kp:Kp + 300]).astype(np.float64)
PATHS = np.array(Z["path"]).astype(np.float64)
TANK = np.array(Z["tank"]).astype(np.float64)
ids = list(np.array(Z["ids"]))
Wm = np.load(a.wm)
SN, PN = list(Wm["series_names"]), list(Wm["prior_names"])
k = int(np.where(Wm["cand"] == a.plan)[0][0])                       # batch position of the plan (first of duplicate rows)
run = int(Wm["ids"][k])
assert ids[k] == run
FRAC = np.load(a.frac)
surf = ModeSurface(TANK)
offs = label_offsets(LOG, PATHS)
c_k = float(np.delete(offs, k).mean())                                # the label's convention, from the other plans only
ref = LOG[:, k]
st = Wm["st"][k]
t10, t20 = np.arange(1, 51) * 0.1, np.arange(1, 101) * 0.05


def capture(name, log):
    np.savez(OUT / f"{name}.npz", ids=np.array([run]), log=log[:, None].astype(np.float32), log_names=np.array(NAMES),
             path=PATHS[k:k + 1].astype(np.float32), vref=np.array(Z["vref"][k:k + 1]), step_dt=1 / 60, load="slosh", tank=TANK)


# reference
capture("ref", ref)
md = OUT / "mesh_ref"
md.mkdir(exist_ok=True)
for i in range(300):
    dst = md / f"f{i:04d}_t00.npz"
    if not dst.exists():
        dst.symlink_to(Path(a.mesh_ref).resolve() / f"f{i:04d}_t00.npz")

# ours
ser, tr = Wm["series"][k], Wm["traj"][k]
ours = predicted_log(ref[0, :2], ref[1, :2], PATHS[k], c_k, t10, ser[:, SN.index("s")], ser[:, SN.index("e_y")], ser[:, SN.index("roll")],
                     ser[:, SN.index("v")], np.r_[ref[0, IX["ltr"]], Wm["ltr"][k]][1:], st, t20, tr[:, PN.index("e_psi")], tr[:, PN.index("steer")])
ours[0, IX["ltr"]] = ref[0, IX["ltr"]]
capture("ours", ours)
from compare_lib import spline  # noqa: E402
q = spline(np.r_[0, t20], np.r_[[Wm["modal0"][k][:2]], tr[:, [PN.index("q0"), PN.index("q1")]]], T60)
shift_ours = q * FRAC[None, :2]
surf.write(OUT / "mesh_ours", shift_ours)

# Qi pendulum (the prior's own series; its trajectory gives heading error and steering)
qs = Wm["q_series"][k]
qi = predicted_log(ref[0, :2], ref[1, :2], PATHS[k], c_k, t10, qs[:, SN.index("s")], qs[:, SN.index("e_y")], qs[:, SN.index("roll")],
                   qs[:, SN.index("v")], Wm["q_ltr"][k], st)
capture("qi", qi)
shift_qi = spline(np.r_[0, t20], np.r_[[Wm["q_shift0"][k]], Wm["q_shift"][k]], T60)
surf.write(OUT / "mesh_qi", shift_qi)

# rigid payload: the paper's Newton run, liquid frozen
R = np.load(a.rigid, mmap_mode="r")
rpos = list(np.array(R["ids"])).index(run)
meta = json.loads(str(R["meta"]))
rl = np.array(R["log"][:300, rpos]).astype(np.float64)
print("rigid run meta:", {x: meta.get(x) for x in ("load", "Kp", "branch", "suite")}, "start gap to reference (m):",
      round(float(np.linalg.norm(rl[0, :2] - ref[0, :2])), 3))
capture("rigid", rl)
surf.write(OUT / "mesh_rigid", np.zeros((300, 2)))

shift_ref = np.array([np.array(Z["particles"][i, 0]).astype(np.float32).mean(0)[:2] for i in range(300)])
np.savez(OUT / "curves.npz", t=T60, ltr_ref=ref[:, IX["ltr"]], ltr_ours=ours[:, IX["ltr"]], ltr_qi=qi[:, IX["ltr"]], ltr_rigid=rl[:, IX["ltr"]],
         shift_ref=shift_ref, shift_ours=shift_ours, shift_qi=shift_qi, shift_rigid=np.zeros((300, 2)), run=run, plan=a.plan)
for n, lg in (("ref", ref), ("ours", ours), ("qi", qi), ("rigid", rl)):
    print(f"{n:6s} peak |LTR| {np.abs(lg[:, IX['ltr']]).max():.3f}  end gap to reference {np.linalg.norm(lg[-1, :2] - ref[-1, :2]):.2f} m")
