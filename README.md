# MVP project: primitive decomposition from 3DGS

Code for my (Yaxuan's) part of the project: the SuperFlex baseline on Gaussian centres,
the attribute analysis, track 3 (Gaussian-aware fitting losses / refinement) and the two
extensions (part consistency on ShapeNet-Part, scenes on SceneSplat-7K).

Still in progress. The object experiments on `core_test` are done, `part_test` and the
scene runs are only partly through, so some sections of `docs/report.md` are empty.

## Layout

```
gsdecomp/     the package (data loading, alignment, carving, refinement, metrics)
scripts/      entry points, one per experiment / table / figure
splits/       object and scene ids for every subset, with the alignment transforms
patches/      one-line fix for superflex on new torch
docs/         report draft
brief/        project brief + our proposal
outputs/      logs, per-object metrics, tuning runs (no predictions, see below)
```

## Setup

```
pip install -r requirements.txt
bash scripts/setup_third_party.sh
```

The second line clones SuperFlex (and the other repos we looked at) into `third_party/` at
the commits I used and applies the patch. I ran everything with torch 2.15 / CUDA 13.4 on an
RTX 5090, about 9 GB of GPU memory at peak.

SuperFlex weights go into `checkpoints/<name>/{ckpt.pt,config.yaml}`. Either run
`scripts/download_checkpoints.sh` from their repo and move the folders, or grab them one by one:

| name | link |
|---|---|
| `superflex` | https://drive.google.com/drive/folders/1Ospu8mFz4kEQf5a6pnOOx87z-xWR6kQe |
| `unsup_robust` | https://drive.google.com/drive/folders/1bw-HHwQYKC62uUHF9t8QVdx_XVibESQb |
| `robust` | https://drive.google.com/drive/folders/1cHbtZLToQRontte6CyzvQpL5IHUqk-x4 |
| `base` | https://drive.google.com/drive/folders/1yz4rwho0rsQGb5pEQcPIucZUjohOlfBN |

Only `superflex` and `unsup_robust` are needed for the main results, the other two are for
the encoder ablations.

## Data

Nothing is checked in, my local copy is 11 GB and that is already a small slice of each
source. Everything lands in `dataset/`.

| what | where | size of the full thing |
|---|---|---|
| ShapeSplat (pretrained 3DGS of ShapeNet) | https://huggingface.co/datasets/ShapeSplats/shapenet_3dgs_preprocessed | 110 GB |
| ShapeNet from Occupancy Networks (GT surface + occupancy) | https://s3.eu-central-1.amazonaws.com/avg-projects/occupancy_networks/data/dataset_small_v1.1.zip | 73 GB |
| ShapeNet-Part (`..._v0_normal.zip`) | https://huggingface.co/datasets/ShapeSplats/sharing | 2.8 GB unpacked |
| SceneSplat-7K metadata | https://huggingface.co/datasets/GaussianWorld/scene_splat_7k | |
| SceneSplat-7K scenes | `GaussianWorld/{scannet,replica,scannetpp_v2,arkitscenes,3rscan,hypersim,matterport3d_scene}_mcmc_3dgs` on HF | |
| Replica GT meshes (from NICE-SLAM) | https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip | |

You don't have to download the big archives. The loaders read single objects out of the
remote zips with range requests, so

```
python scripts/build_object_subsets.py
python scripts/build_scene_subset.py
```

fetch just the objects/scenes listed in `splits/`. The HF datasets are gated: accept the terms
on each dataset page and `huggingface-cli login` first. ShapeNet-Part is the one exception,
download that zip by hand and unpack it to `dataset/shapenet_part/partanno_v0_normal/`.

Two things that cost me time: this ShapeSplat release has no sofa category and only 511
tables, and the HF hub rate-limits at 5000 file resolves per 5 minutes, so don't run a
`snapshot_download` next to the object downloads.

## Running

```
python scripts/selfcheck.py                 # quick sanity test, no data needed
python scripts/run_objects.py --subset core_test --names ff_centres_fps gs_refine
python scripts/run_scenes.py  --subset scene_replica_gt --methods pc_baseline gs_refine
python scripts/make_report.py               # tables -> outputs/report/tables.md
```

`scripts/run_all_objects.sh` and `scripts/run_all_scenes.sh` are the full queues. They
`source /venv/main/bin/activate` at the top, change that for your machine. Finished variants
are skipped when you rerun. All variant names are defined in `gsdecomp/variants.py` (objects)
and `scripts/run_scenes.py` (scenes).

## Results so far

`core_test`, 300 objects, 25 per category, against the de-dilated reference (see section 1 of
the report for why the reference needs correcting):

| variant | IoU | CD | F | #prim | s / object |
|---|---|---|---|---|---|
| SuperFlex on Gaussian centres (`ff_centres_fps`) | 0.597 | 1.710 | 0.373 | 5.04 | 0.63 |
| + Gaussian-aware refinement (`gs_refine`) | 0.699 | 1.504 | 0.462 | 5.03 | 2.17 |
| point-cloud refinement, surface loss only (`pc_refine_surface_twosided`) | 0.355 | 3.385 | 0.242 | 5.04 | 2.25 |
| oracle: refine with GT occupancy (`oracle_occ`) | 0.834 | 1.319 | 0.545 | 5.03 | 1.92 |
| oracle: GT points in, GT occupancy refine (`oracle_full`) | 0.844 | 1.246 | 0.554 | 4.79 | 1.35 |

Per-object numbers are in `outputs/objects/<subset>/<variant>/metrics.csv`, the raw logs in
`outputs/logs/`. Hyper-parameter sweeps on `core_val` are under `outputs/tuning/`.

The predicted primitives (`pred.npz`, ~27 MB per variant) and the alignment / reference caches
(~2 GB) are not in the repo. They come back if you rerun, or ask me and I'll send them.

## Not done yet

- `part_test`: only the baseline has run.
- scenes: tuning on a few Replica scenes only, no full run.
- the Chamfer term (`w_cd`) in `gsdecomp/refine.py` and the low-memory `build_reference` in
  `gsdecomp/scene_eval.py` were written last and haven't been run end to end.
