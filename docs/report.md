# Gaussian-aware primitive fitting for pretrained 3DGS — report on Yaxuan's part

*Machine Visual Perception project "Learning Structural Decomposition from 3D Gaussian
Splatting".  This document covers the items assigned to Yaxuan in the proposal: the baseline
and the attribute analysis (done individually by every member), track 3 (Gaussian-aware fitting
losses / refinement), extension 1 (structural consistency) and extension 2 (scenes).*

Every number below is produced by the scripts in `scripts/` and can be regenerated; raw
per-object / per-scene results are in `outputs/`, the complete tables in
`outputs/report/tables.md`.

<!-- SUMMARY -->

## 1. Data

### 1.1 Objects: ShapeSplat with source geometry and part labels

| what | source | how it is used |
|---|---|---|
| pretrained 3DGS | ShapeSplat (`ShapeSplats/shapenet_3dgs_preprocessed`; on average 24.8k Gaussians per object) | the only input of every method |
| source geometry | Occupancy-Networks ShapeNet (100k surface points + normals, 100k occupancy-labelled points per object) — the data SuperFlex is trained and evaluated on | evaluation only (and the "oracle" upper bounds) |
| part labels | ShapeNet-Part (`shapenetcore_partanno_segmentation_benchmark_v0_normal`, ~2.5k labelled CAD-surface points per object), the annotation behind ShapeSplat-Part | evaluation only |

Three subsets were built with `scripts/build_object_subsets.py` (seeded, reproducible; ids and
frame transforms are stored in `splits/`):

| subset | objects | composition | purpose |
|---|---:|---|---|
| `core_val` | 48 | 4 per category, Occupancy-Networks **val** split | all hyper-parameter choices |
| `core_test` | 300 | 25 per category, Occupancy-Networks **test** split (never seen by SuperFlex) | baseline, track 3, ablations |
| `part_test` | 420 | 5 categories seen by SuperFlex (airplane, car, chair, lamp, table; 40 each, test split) + 11 categories it never saw (bag, cap, earphone, guitar, knife, laptop, motorbike, mug, pistol, rocket, skateboard; 20 each) | extension 1 |

The 12 categories of the core sets are the SuperFlex categories minus *sofa*, which this
ShapeSplat release does not contain (its *table* archive also holds only 511 of ~8.4k tables).
For the five shared categories the first 25 `part_test` objects are the `core_test` objects.

**Bringing the three sources into one frame.**  ShapeSplat lives in the z-up frame of the
normalised ShapeNetCore-v2 model, the reference in the y-up ShapeNet-v1 frame with a per-object
scale, ShapeNet-Part in the v1 frame.  `gsdecomp/align.py` registers them per object: one of
the 24 axis-aligned rotations (always `(x, y, z) -> (x, z, -y)`), isotropic scale and
translation.  Quality control rejects objects whose registration residual is too large
(16 of 760 candidates; the next candidate of the seeded shuffle takes their place).

**The reference is dilated — and we correct for it.**  A plain similarity fit systematically
returned scales 1–4 % above the value implied by the dataset metadata.  The cause: the
Occupancy-Networks meshes were made watertight by TSDF fusion of depth maps that had been pushed
1.5 voxels towards the camera, so the reference surface is an *outward offset* of the CAD
surface the Gaussians were fitted to.  Fitting the point-to-plane model
`n·y = s (n·Rx) + n·t + δ` instead (scale *and* offset δ) gives scales that agree with the
metadata to ~0.3 % and measures the offset directly:

* reference vs. exact CAD-surface samples (ShapeNet-Part points, 167 clean fits):
  **δ = 0.0042** (median; IQR 0.0037–0.0050; 0.0041–0.0050 per category) in units of the
  object's largest extent;
* reference vs. opaque Gaussian centres: 0.0099 — the centres sit a further **0.005 inside**
  the surface (Section 3).

An offset of 0.4 % sounds small, but thin structures dominate ShapeNet: for a typical table the
dilated solid has 2–3× the volume of the true one.  We therefore report every object-level
metric against **two references**: the *de-dilated* reference (surface samples moved inwards
by δ = 0.0045, occupancy eroded by δ; this is the geometry the 3DGS actually represents) and
the *raw* reference exactly as SuperFlex uses it.  Conclusions hold under both; the de-dilated
one is the primary one because a method that merely inflates its primitives would be rewarded
by the raw reference.

### 1.2 Scenes: a stratified subset of SceneSplat-7K

`scripts/build_scene_subset.py` selects **20 complete scenes** (extension 2, criterion 1):

* **source strata, proportional to SceneSplat-7K** — ScanNet 6, ARKitScenes 5, ScanNet++ v2 4,
  3RScan 2, Hypersim 2, Replica 1 (population shares 33/26/18/13/9/0.4 %);
* **within a source, spread over size and complexity** — scenes closest to stratified targets
  in (rank of floor area, rank of the number of points of the source reconstruction);
* scenes in the worst 5 % of their source by PSNR are skipped.

The subset matches the population it was drawn from (4,914 scenes of the six sources):

| descriptor | population (10 / 25 / 50 / 75 / 90 %) | subset (10 / 25 / 50 / 75 / 90 %) | KS statistic | p |
|---|---|---|---:|---:|
| floor area of the bounding box (m²) | 21 / 32 / 48 / 75 / 132 | 25 / 34 / 50 / 81 / 94 | 0.10 | 0.98 |
| bounding-box volume (m³) | 69 / 109 / 183 / 302 / 589 | 91 / 117 / 182 / 222 / 450 | 0.16 | 0.63 |
| training frames | 131 / 219 / 342 / 503 / 1,042 | 155 / 262 / 354 / 708 / 940 | 0.13 | 0.85 |
| points of the source reconstruction | 26k / 48k / 338k / 956k / 1,647k | 35k / 50k / 465k / 1,121k / 1,384k | 0.13 | 0.85 |
| area covered by the camera path (m²) | 1.2 / 2.9 / 7.3 / 15.8 / 41.1 | 2.5 / 4.3 / 8.4 / 16.4 / 39.6 | 0.15 | 0.71 |

Scenes: ScanNet `scene0261_00`, `0298_00`, `0280_01`, `0714_00`, `0794_00`, `0004_00` (23–93 m²);
ARKitScenes `47333778`, `47332320`, `42444891`, `42923226`, `47429854` (27–78 m²); ScanNet++
`67d702f2e8`, `e3ad7115db`, `2e74812d00`, `0e900bcc5c` (21–90 m²); 3RScan `531cff02…`,
`75c259b9…`; Hypersim `ai_006_008`, `ai_030_009`; Replica `frl_apartment_0`.  Each scene has
1.0–3.0 M Gaussians.

Excluded with reason: Matterport3D (whole buildings, 12.7 M Gaussians / 2.8 GB per scene —
beyond a single 32 GB GPU run of the full-scene renderer) and ScanNet++ v1 (the same physical
scenes as v2).  A second set, `scene_replica_gt` (4 Replica rooms), is used because Replica is
the one source with a public ground-truth mesh.

## 2. Baseline: SuperFlex on Gaussian centres

The baseline takes the Gaussian centres, reduces them to 4096 points with farthest point
sampling and runs the released SuperFlex model (16 slots of superquadrics with tapering and
bending; `ff_centres_fps`).  Metrics follow the SuperFlex evaluation code: Chamfer-L1 and
F-score between 4096 points sampled on the primitives and 4096 reference points, IoU between
the union of primitives and the reference occupancy on 100k points, number of primitives.

<!-- BASELINE -->

## 3. What do the Gaussian attributes encode?

`scripts/analyze_attributes.py`, 120 `core_test` objects (10 per category) and 157 `part_test`
objects; distances are in units of the object's largest extent.

**Positions.**  The centres are a biased, uneven sampling of the surface.

* Only 30 % of the Gaussians are opaque (α > 0.5); 22 % have α < 0.1.
* Opaque centres lie a median 0.0069 from the surface and *inside* it (median signed
  distance −0.0062): a splat is a blob (median scales 0.0126 / 0.0071 / 0.0042) that touches
  the surface from within, not a surfel on it.
* 4096 centres describe the surface worse than 4096 uniform surface samples: Chamfer distance
  to the reference 0.0171 (FPS) / 0.0181 (random) vs. 0.0078; 19 % (FPS) / 32 % (random) of the
  surface is further than 0.02 from any sampled centre, vs. 6 %.  The spacing of the centres is
  far from uniform (coefficient of variation 0.74 vs. 0.53 for random surface samples): flat,
  textureless regions are covered by few large splats.

**Opacity** is a reliability cue: transparent Gaussians (α < 0.1) are 3.6× further from the
surface than opaque ones (median 0.0248 vs. 0.0069; Spearman ρ(opacity, distance) = −0.41) —
many are initialisation points that were never observed.  Dropping them improves the centre
cloud (Chamfer 0.0171 → 0.0149).

**Covariance — extent.**  Sampling points *on the splats* (uniformly inside the footprint where
a splat's own alpha exceeds 0.3) instead of at the centres gives the most uniform cloud
(spacing CV 0.11) and the best coverage (85 % vs. 81 %); footprint size correlates with the
local spacing of the centres (ρ = 0.27), i.e. large splats sit where centres are sparse.
In SceneSplat scenes this effect is extreme (Section 6).

**Covariance — orientation.**  The shortest axis is a usable but noisy normal: median angular
error 28.7°, against 40.0° for normals estimated by PCA from 16 neighbouring centres (the
shortest axis is better for 61 % of the Gaussians).  It is *not* a precise normal, because
ShapeSplat's Gaussians are not flat (median planarity 1 − s3/s2 = 0.36).

**Appearance and part boundaries.**  Local discontinuities are weak detectors of ShapeNet-Part
boundaries (AUROC, 0.5 = chance): colour 0.565, covariance-normal discontinuity 0.621,
PCA-normal discontinuity 0.604, curvature 0.576, splat size 0.518, opacity 0.473.  Adding the
Gaussian cues to the position-only cues raises the AUROC from 0.597 to 0.626; the part label
explains only 10 % of the colour variance.  Gaussian attributes carry *some* boundary
information beyond positions, but little.

**Opacity + covariance through rendering: free space.**  The strongest signal is none of the
per-Gaussian attributes but what they jointly define — the rendering.  Labelling 3D points as
free / occupied by rendering the asset from virtual cameras (Section 4) reproduces the
occupancy of the source geometry with IoU 0.749 (precision 0.82, recall 0.90).  Without
opacity (all splats opaque) the IoU drops to 0.680 (precision 0.70: transparent junk becomes
solid); without covariance (centres rendered as balls, best radius) to 0.24–0.40, because a
point cloud has holes wherever the centres are sparse.

![attribute analysis](../outputs/analysis/attributes_geometry.png)

**Consequence for the method.**  The attributes do not make individual points much more
informative (normals and colours are weak), but together they turn an unordered set of points
into a *volumetric* description with known free space.  That is exactly what the SuperFlex
refinement is missing when no source mesh is available.

## 4. Track 3: Gaussian-aware fitting losses / refinement

### 4.1 Why the SuperFlex refinement cannot be applied as is

SuperFlex refines a prediction by minimising, over all primitive parameters,

    L = −log IoU(primitives, occupancy) + L_sdf(surface points) + L_bbox + L_overlap .

The IoU term compares the soft occupancy of the union of primitives with the occupancy of the
*watertight source mesh* at 100k labelled points.  A pretrained 3DGS has no such labels — and
without the term the refinement fails (Section 5: the surface term alone lets primitives grow
until they swallow the points).

### 4.2 Free space from virtual cameras (`gsdecomp/carving.py`)

1. **Virtual cameras.**  96 pinhole cameras on a sphere around the asset, elevations from −15°
   to 90°.  No training image or pose is used.  (ShapeSplat objects were captured from above
   the equator; their undersides were never observed, so cameras far below would look *into*
   them.)
2. **Transmittance test.**  Each view is rasterised once with `gsplat`, with 256 channels:
   channel *k* accumulates the alpha-compositing weights of all splats in front of depth slice
   *k*.  The opacity accumulated between the camera and any 3D point is then a lookup.  A point
   is *visible* from a view if that opacity — evaluated a margin of 0.012 behind the point,
   because the centres sit ~0.005 inside the surface — is below 0.5.
3. **Voting.**  A point seen from at least two views is free; everything else is occupied.

100k uniform query points in the padded bounding cube get these labels and replace the
ground-truth occupancy in the IoU term.  This is where covariance (splat footprints) and
opacity (compositing) enter; the appearance is not needed.  Cost: 0.2 s per object.

### 4.3 Losses (`gsdecomp/refine.py`)

| term | supervision | attributes used |
|---|---|---|
| `L_iou` | pseudo-occupancy carved from virtual views | position, covariance, opacity |
| `L_sdf` | union SDF at 4096 surface samples (centres, or samples on the splat footprints) | position (+ covariance, opacity) |
| `L_normal` (optional) | the normal of the nearest primitive, obtained by finite differences of its SDF, should be parallel to the splat's shortest axis; weighted by planarity | covariance orientation |
| `L_app` (optional) | colour variance inside every primitive under a soft point-to-primitive assignment | appearance (SH DC colour) |
| `L_bbox`, `L_overlap` | unchanged SuperFlex regularisers | — |

The optimiser is SuperFlex's (same parameterisation and learning rates, Adam, 1000 iterations,
best iterate kept, primitives owning ≤ 5 surface samples pruned), wrapped in a subclass of its
`SuperQOptimization`.  Three upstream issues are fixed on the way, all invisible on unit-cube
ShapeNet objects and all fatal for metric scenes:

* the optimiser normalises its input with `2·max|x|` computed *before* subtracting the mean, so
  a 1.5 m scene segment at x = 6 m is shrunk ten-fold and every constant of the loss (learning
  rates, temperatures, truncations) is ten times too large — the refinement then destroys the
  fit (this cost us the first rounds of scene experiments; `RefineConfig.recenter`);
* the bending curvature is a 1/length quantity that is not rescaled when leaving the normalised
  frame;
* rotations are re-projected onto SO(3) before the optimiser's `det = 1` assertion.

`scripts/selfcheck.py` verifies that the refinement is equivariant to a similarity transform
and independent of where the object sits.

Hyper-parameters chosen on `core_val`: margin 0.012 (IoU 0.659 / 0.675 / 0.679 / **0.682** /
0.682 for margins 0 / 0.004 / 0.008 / 0.012 / 0.016); everything else at the SuperFlex
defaults — other surface weights (0.5, 2), inside slopes (0.1) and the footprint-sampled input
changed the validation IoU by less than 0.005.

<!-- RESULTS -->
