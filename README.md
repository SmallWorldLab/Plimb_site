# PLiMB project page

Academic project page for:

> **Knowing What You Carry: Scalable Physics-Anchored World Models for Robotic Planning with Liquid Payloads**

PLiMB (Parallel Liquid–MultiBody) is the paper's GPU-parallel simulator that couples a FLIP liquid two-way with many multibody vehicles. Adapted from the Small World Lab [SceneFactory-3D page](https://github.com/SmallWorldLab/Scenefactory_3D_site) (itself from SIREN-Bench, muSync-GS and the [Nerfies template](https://github.com/nerfies/nerfies.github.io)). The accent is the paper figures' "ours" blue.

## Local preview

```bash
cd plimb-site
python3 -m http.server 8000
```

## Publication status

- The paper is on arXiv (2611.28387): the Paper button opens the PDF, the arXiv button the abstract page, and the BibTeX carries the eprint.
- Code: not released yet. The page says so and shows no repository links.
- `<meta name="robots" content="noindex, nofollow">` is set. See [CONTENT_CHECKLIST.md](CONTENT_CHECKLIST.md) before publication.

## Sections

| Anchor | Content |
|---|---|
| `#abstract` | Abstract + paper Fig. 1 |
| `#plimb` | Simulator: four mechanism cards, tank/validation strip, positioning table |
| `#renders` | Two Isaac Sim renders of a PLiMB run (arm camera, frozen moment) |
| `#model` | Response model figure, ROM equation and figure |
| `#results` | Setup figure, Table 1 + scatter, rigid payload, Table 2 + example, scaling figure + P14 table |
| `#scope` | Planned release and limitations |
| `#BibTeX` | Placeholder citation |

## Renders

PLiMB runs headless (Isaac Lab's kit-less Newton backend), so the renders replay a PLiMB capture in Isaac Sim's RTX path tracer. Provenance in [ASSET_SOURCES.md](ASSET_SOURCES.md).

```bash
# 1. simulate: 11 candidate plans of one decision group, every particle every step (~4 GB)
cd ~/Github/astraexplore-fluid-data
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. ~/Github/astraexplore/.venv-lab/bin/python scripts/plan_response/p7/p7_run.py \
  figs/teaser_capture $DATA/group46_restore_60hz.npz --group-ids 339,340,341,342,343,344,345,346,347,348,349 \
  --follow -1 --every 1 --restore --device cuda:0

# 2. liquid surfaces (env with scipy + scikit-image, e.g. miniforge env `pw`)
cd ~/Github/plimb-site
~/miniforge3/envs/pw/bin/python tools/render/mesh_liquid.py $DATA/group46_restore_60hz.npz $DATA/mesh_g46s --h 0.008 --sigma 0.016

# 3. render (Isaac Sim 5.1 standalone); SHOT = hero | rig | bullet  (also chase, bedcam, still)
CUDA_VISIBLE_DEVICES=1 $ISAACSIM/python.sh tools/render/scene.py hero $DATA/renders/final_hero \
  --capture $DATA/group46_restore_60hz.npz --meshes $DATA/mesh_g46s --res 1920x1080 --spp 64 --assets $DATA/assets

# 4. encode
tools/render/encode.sh $DATA/renders/final_hero assets/videos/hero.mp4 assets/images/cover.jpg 299
```

`--assets` holds the Poly Haven sky and textures listed in ASSET_SOURCES.md. Rendering notes: USD camera lens values are in
tenths of a scene unit and Isaac clamps small focal lengths, so the script keeps millimetre values and renders without depth of
field; refractive bodies (liquid, tote) carry `primvars:doNotCastShadows`, because the path tracer has no caustics and would
otherwise paint the bed black beneath them.

## Side-by-side: world model vs. reference (`#compare`)

Teaser decision group (p7 runs 339–349), plans 0 and 9.

1. Reference with the scored start state: `scripts/plan_response/figs/run_plans_capture.py` in `astraexplore-fluid-data` (a copy of `run_plans.py` that also saves particles; not committed there), run as
   `p7_run.py figs/run_plans_capture ref_clone.npz --load slosh --ids ids.npy --clone src.npy --suite p7` (all 11 cloned from run 339 at T0). Reproduces the scored peak LTRs within 0.003.
2. World model (arm C, five members, fidelity 0) on the same rows of `p7/t_flip.npz`: series, LTR, prior trajectory (ROM state).
3. `tools/render/mesh_liquid.py ref_clone.npz mesh_ref --trucks 0,9`, then `tools/render/compare_build.py` (single-truck captures for both sides, the model's liquid as the tank's first sloshing mode).
4. `scene.py rig ... --res 960x720 --tint 0.3` per side, `tools/render/compare_compose.py` (renders, the LTR curves with their peaks, and the verdict against τ), `encode.sh`.

### Four-way: ours vs. baselines (`#compare`, third video)

Decision chosen by a stated rule (see the caption): standard tank, tau 0.6, calibrated P11/P13 decision rule; among decisions where the
rigid-payload (R) and Qi-pendulum (Q) planners pick the same avoidably unsafe plan and ours picks the reference's best safe plan, the
largest calibrated margin by which ours flags that plan -> p7/28, plan 5 (run 191). The rule reproduces Table 1 (R 9, Q 22, ours 0).
Reference re-run as above (`CAPTURE_FOLLOW=5`), ours and Q from `p7/t_flip.npz` (Q = the fast prior with `QiPendulum`, as P11),
R from `ref/response2/p10/rigid/p7_R.npz`. `tools/render/compare_build4.py`, `scene.py rig --res 960x720 --tint 0.3` per side,
`tools/render/compare_compose4.py --scored ref=0.634,ours=0.694,rigid=0.573,qi=0.540`.

## Delivery robot (`#robot`)

The same FLIP tank and coupling kernels (`k_tank_kinematics3d`, `k_momentum_wrench3d`) on a wheeled robot instead of a truck:
`scripts/fluid_data/robot_demo.py` in `astraexplore-fluid-data` (not committed there). One Newton rigid body carries the frozen
liquid; the FLIP liquid adds the slosh load. Compliant, friction-limited contacts (two mid drive wheels, four casters, hull corners)
and a differential-drive controller are written in the script. Runs in the `isaaclab-newton-demo` env.

```bash
# coupled and frozen (rigid payload), stiff wheels, 1 m/s, swerve 0.55 rad over 1.8 s, brake 2.5 m/s^2
PYTHONPATH=. python scripts/fluid_data/robot_demo.py route_momentum.npz --manoeuvre swerve --stiff 6 --speeds 1.0 --psi0 0.55 \
  --period 1.8 --brake 2.5 --coupling momentum --seconds 9.5
PYTHONPATH=. python scripts/fluid_data/robot_demo.py route_none.npz ... --coupling none --capture-every 1000
tools/render/mesh_liquid.py route_momentum.npz mesh --sigma 0.024
$ISAACSIM/python.sh tools/render/robot_scene.py r --capture route_momentum.npz --meshes mesh --assets $DATA/assets --res 1920x1080 --spp 64
tools/render/robot_compose.py r route_momentum.npz route_none.npz c && tools/render/encode.sh c assets/videos/robot.mp4 assets/images/robot.jpg 250
```

Peak |left-right load transfer|: 0.95 coupled vs. 0.74 frozen. `robot_scene.py` reverses the marching-cubes winding (`--flip 1`):
seen through a clear tank, the inward-facing faces render the water black.
