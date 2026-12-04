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

## Cargo robots (`#cargo`)

The same FLIP tank and coupling kernels (`k_tank_kinematics3d`, `k_momentum_wrench3d`) on construction-site cargo robots instead of
trucks: `scripts/fluid_data/cargo_robot.py` in `astraexplore-fluid-data` (not committed there). One world per liquid cargo (water
1000 kg/m^3, 1e-6 m^2/s; heavy oil 900, 2e-3), same robot and route. Each robot is one Newton rigid body carrying its frozen cargo; the
FLIP cargo adds the slosh load. Tyres (front pair steered, all driven) and hull corners are compliant, friction-limited contacts written
in the script. Runs in the `isaaclab-newton-demo` env.

Soil is granular, so it is not PLiMB: `scripts/fluid_data/cargo_soil.py` runs the same robot, tyres, controller and route with a heaped
load of soil (1600 kg/m^3, friction 0.7, 407 kg) on Newton's `SolverImplicitMPM` (voxel 0.033 m, 120 Hz). The tub walls and floor are
collider boxes on the robot body; the MPM step sees the robot as a kinematic collider (`collider_velocity_mode="backward"`; "forward"
leaked grains through the moving floor). The load on the robot is the soil's momentum balance over each MPM step, as the FLIP tank
does it, averaged over 0.1 s: the per-step load is grid-scale contact noise of about +-1.3 kN that more solver iterations do not
reduce (the solver's collider-impulse readout gave spurious loads on a moving collider). About 2% of the grains pass through the tub
walls by the end and are not drawn. The soil run is merged with worlds 0 and 1 of the liquid run into `cargo3.npz` for the render.

```bash
PYTHONPATH=. python scripts/fluid_data/cargo_robot.py route.npz --seconds 12 --turn 3.5      # 2 m/s, 90-degree turn, 3 m/s^2 stop
PYTHONPATH=. python scripts/fluid_data/cargo_soil.py soil.npz --seconds 12 --turn 3.5
tools/render/mesh_liquid.py route.npz mesh --sigma 0.024 && tools/render/mesh_liquid.py soil.npz mesh_soil --sigma 0.016
# cargo3.npz: q, qd, steer, ltr, liquid_com of route.npz worlds 0,1 + soil.npz; mesh3/: worlds t00, t01 from mesh/, t02 = mesh_soil/ t00
$ISAACSIM/python.sh tools/render/cargo_scene.py r --capture cargo3.npz --meshes mesh3 --assets $DATA/assets --res 1920x1080 --spp 64
tools/render/cargo_compose.py r cargo3.npz c && tools/render/encode.sh c assets/videos/cargo.mp4 assets/images/cargo.jpg 400
```

Two seconds after the stop the liquid's centre of mass still sways by 2.4 cm RMS (water), 1.1 cm (oil). The soil shifts 2.7 cm
over the route and stays there: it yields, it does not slosh.
`cargo_scene.py` reverses the marching-cubes winding: inward faces render refractive water black and opaque cargo unlit.
