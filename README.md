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

- The paper is not public yet: the Paper button is disabled and the BibTeX is a placeholder `@misc`.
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
