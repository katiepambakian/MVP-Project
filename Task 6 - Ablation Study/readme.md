# Task 4.3: Gaussian-aware primitive fitting (refinement with carved free space)

**L335 Machine Visual Perception · group project · Supervisor: Hakan Aktas (hea39)**
Task 6 ablation runs· Status as of 20 November 2026

---

## 1. The question

**Task 4 (from the brief):**
> Propose and implement a Gaussian-aware primitive decomposition method that directly predicts assemblies of superquadrics or SuperFrusta from existing 3DGS representations. Possible approaches include:
> 1. extending the SuperFlex point-cloud encoder to incorporate Gaussian-specific geometric attributes;
> 2. using pretrained Gaussian representation features from ShapeSplat/Gaussian-MAE or SceneSplat to improve geometric decomposition;
> 3. **introducing Gaussian-aware primitive fitting losses or refinement, using local covariance information and geometric consistency to guide primitive prediction.**

**We chose approach 3 (task 4.3).** Approach 4.2 (Gaussian-MAE features) gave no gain over fine-tuning alone, while 4.3 gave a large, consistent gain.

**In one sentence:** SuperFlex's own refinement needs to know which space is solid, which a splat doesn't tell you directly. So we render the splat from virtual cameras, carve out the empty space, and refine SuperFlex's primitives against that.

---

## 2. Datasets

| Dataset | What it gives us | Used for |
|---|---|---|
| [ShapeSplat](https://huggingface.co/datasets/ShapeSplats/shapenet_3dgs_preprocessed) (`ShapeSplats/shapenet_3dgs_preprocessed`, gated) | Pretrained 3DGS of ShapeNet objects, on average about 24.8k Gaussians per object (position, scale, rotation, opacity, colour) | **The only input** to every method |
| [Occupancy Networks ShapeNet](https://s3.eu-central-1.amazonaws.com/avg-projects/occupancy_networks/data/dataset_small_v1.1.zip) | The true shape of each object: 100k surface points with normals, plus 100k points in space labelled inside/outside | **Evaluation only** (and the "upper bound" runs) |
| ShapeNet-Part (`..._v0_normal`) | Part labels (e.g. leg, seat, back) | Evaluation only, part-consistency extension (task 7) |
| SceneSplat-7K + Replica meshes | Splats of whole indoor rooms, plus true meshes for Replica | Scene extension (task 7) |

All three object datasets come from the same original **ShapeNet** models, processed by different groups.

**Categories:** the 12 ShapeNet categories SuperFlex was trained on, minus *sofa*: airplane, bench, cabinet, car, chair, display, lamp, loudspeaker, rifle, table, telephone, watercraft. Sofa is missing because this ShapeSplat release has no sofa category.

**Aligning the sources.** ShapeSplat and Occupancy Networks use different coordinate frames. `gsdecomp/align.py` registers each object with one of 24 axis-aligned rotations, plus a scale and a translation. Objects that don't line up well are rejected (16 of 760 candidates) and replaced.

**The reference is slightly "puffed up".** The Occupancy Networks meshes were made watertight in a way that pushes the surface outward by about **0.4%** of the object's size (δ = 0.0045). We therefore score against two references:
- **corrected** ("de-dilated"): the reference moved back inwards by δ. This is the **primary** reference, because otherwise a method that just inflates its primitives would be rewarded;
- **raw**: the reference exactly as SuperFlex uses it.

Conclusions hold under both.

---

## 3. Splits

All object lists, including the alignment transform for every object, are fixed in `splits/` and built with a seed by `scripts/build_object_subsets.py`.

| Split | Objects | Composition | Used for |
|---|---|---|---|
| `core_val` | 48 | 4 per category, Occupancy Networks **val** split | Setup checks and **all hyper-parameter choices** |
| `core_test` | 300 | 25 per category, Occupancy Networks **test** split (never seen by SuperFlex) | Main results |
| `core_test`, 10 per category | 120 | First 10 per category of `core_test` | Task 6 ablation |
| `part_test` | 420 | 5 categories SuperFlex saw (40 each) + 11 it never saw (20 each), with part labels | Part-consistency extension |
| `scene_subset` / `scene_replica_gt` | 20 / 4 rooms | Stratified SceneSplat-7K rooms / Replica rooms with true meshes | Scene extension |

---

## 4. What stayed frozen

- **SuperFlex's weights.** We use the released pretrained checkpoint (`superflex`, code at commit `15b63b2`). Nothing is trained or fine-tuned.
- **The splats.** We use ShapeSplat's pretrained Gaussians exactly as released, with no re-fitting.
- **No images or camera poses.** The original training photos and cameras are never used.
- **SuperFlex's optimiser.** Same parameterisation, learning rates and regularisers as SuperFlex's own test-time refinement.
- **The number of primitives.** Refinement reshapes the blocks; it doesn't add any. Near-empty blocks may be pruned.

---

## 5. What changed

### 5.1 The problem
SuperFlex can refine its first guess at test time by minimising

```
L = −log IoU(primitives, occupancy) + L_sdf + L_bbox + L_overlap
```

The IoU term needs **occupancy**: which points in space are inside the object. SuperFlex takes that from the watertight ground-truth mesh, which a pretrained 3DGS asset doesn't have. Without the IoU term the refinement fails: primitives drift into thin shells (see the "surface term only" row in section 7).

### 5.2 Our fix: carve free space from renders (`gsdecomp/carving.py`)
1. **Virtual cameras.** Place 96 pinhole cameras on a dome around the object, at elevations from −15° to 90°. Most ShapeSplat objects were captured from above, so cameras far below would look *into* them.
2. **Transmittance test.** Render each view once with `gsplat`, tracking how much opacity has built up along each pixel's ray at 256 depth slices. A 3D point is *visible* from a view if the opacity accumulated in front of it is below 0.5. This is checked at a margin of 0.012 behind the point, because Gaussian centres sit about 0.005 *inside* the true surface.
3. **Voting.** A point seen by at least **2 views** is labelled **empty**. Everything else is **solid**.
4. These labels, on 100k query points around the object, **replace the ground-truth occupancy** in the IoU term.

This is where the Gaussian attributes enter:
- **covariance** (each splat's size and shape) decides how much of the screen it covers;
- **opacity** decides how much light it blocks.



### 5.3 The refinement (`gsdecomp/refine.py`)
A subclass of SuperFlex's `SuperQOptimization`: Adam for 1,000 steps, keeping the best step. Primitives that own 5 or fewer surface samples are pruned.

| Loss term | Supervision | Gaussian attributes used | In main method? |
|---|---|---|---|
| `L_iou` | Carved occupancy | position, covariance, opacity | yes |
| `L_sdf` | Surface samples (the Gaussian centres) | position | yes |
| `L_bbox`, `L_overlap` | SuperFlex's regularisers | none | yes |
| `L_normal` | Primitive normals parallel to each splat's shortest axis | covariance orientation | optional (ablation) |
| `L_app` | Low colour variance inside each primitive | appearance (colour) | optional (ablation) |

**Hyper-parameters** were chosen on `core_val` only. The one sensitive setting is the carving margin; IoU plateaus from 0.008, so 0.012 was chosen. Loss weights changed validation IoU by less than 0.005.


## Evaluation

Following SuperFlex's evaluation code, against the **corrected** reference:

| Metric | Measures | Better |
|---|---|---|
| IoU | Volume overlap with the true shape, on 100k labelled points | higher |
| Chamfer-L1 (×100) | Average gap between primitive surfaces and the true surface, 4,096 points each way | lower |
| F-score | Share of surface points that are nearly right | higher |
| #Prim | Number of primitives kept | fewer, if accuracy holds |
| s / object | Run time | lower |

Comparisons between methods are paired, object by object: mean difference, objects improved, and a Wilcoxon signed-rank test.

---

## Results so far

### Main result: `core_test`, 300 objects

| Method | IoU ↑ | Chamfer ×100 ↓ | F-score ↑ | #Prim | s / object |
|---|---|---|---|---|---|
| SuperFlex on Gaussian centres (baseline) | 0.597 | 1.710 | 0.373 | 5.04 | 0.63 |
| + refinement, surface term only (control) | 0.355 | 3.385 | 0.242 | 5.04 | 2.25 |
| **+ Gaussian-aware refinement (ours)** | **0.699** | **1.504** | **0.462** | 5.03 | 2.17 |
| Upper bound: refine with **true** occupancy | 0.834 | 1.319 | 0.545 | 5.03 | 1.92 |

**What this shows:**
- **Ours against the baseline:** IoU +0.102 (95% CI 0.092–0.112), better on **266 of 300** objects (89%), Wilcoxon p ≈ 10⁻⁴¹. F-score and Chamfer improve too, with the same number of primitives.
- **All 12 categories improve.** Chair gains most (+0.16) and bench least (+0.03).
- **The control collapses** to 0.355. So the gain comes from the carved free space, not from simply running more optimisation.
- **The upper bound** (0.834) uses the true occupancy instead of carving. We close about 40% of the gap between the baseline and it. Better carving is the main room left for improvement.
- **Under the raw reference** the conclusion is the same: IoU 0.588 → 0.715.
- Timings were measured on a shared RTX 5090, with peak GPU memory about 8.5 GB.

### Task 6 ablation so far: which Gaussian attributes matter?
120 objects (10 per category from `core_test`), run on Colab. "Positions only" means the cameras see each Gaussian as a small solid ball: real position, but no real size or shape, and no transparency.

| Version | Covariance | Opacity | IoU ↑ | Chamfer ×100 ↓ | F-score ↑ |
|---|---|---|---|---|---|
| No refinement (baseline) | – | – | 0.597 | 1.72 | 0.390 |
| Refinement, positions only | no | no | 0.540 | 2.04 | 0.205 |
| + opacity | no | yes | 0.566 | 1.92 | 0.249 |
| + covariance | yes | no | 0.634 | 1.69 | 0.372 |
| **Full method** | yes | yes | **0.705** | **1.47** | **0.485** |

| Step (paired, 120 objects) | IoU change | Objects better | p-value |
|---|---|---|---|
| Positions only vs no refinement | −0.057 | 40 / 120 | 6×10⁻⁶ |
| + opacity (vs positions only) | +0.027 | 105 / 120 | 3×10⁻¹⁵ |
| + covariance (vs positions only) | +0.095 | 106 / 120 | 2×10⁻¹⁷ |
| Full vs positions + covariance | +0.070 | 106 / 120 | 7×10⁻¹⁹ |
| Full vs positions only | +0.165 | 119 / 120 | 2×10⁻²¹ |

**What it means:**
- **Refinement with positions only is worse than no refinement.** Rendered as plain balls, the splat has holes, so the cameras see straight through solid parts and the primitives shrink.
- **Covariance matters most.** Real splat sizes close those holes.
- **Opacity helps most together with covariance.** It adds +0.027 on its own, but +0.070 on top of covariance, because large but transparent "junk" splats stop blocking the cameras.

This answers the project's research question: **the Gaussians' covariance and opacity, not just their positions, are what make the method work.** Our full-method run also reproduces Yaxuan's numbers on the same 120 objects (IoU 0.705 for both).

### 7.3 Extensions (task 7), early results
- **Part consistency**, on the 125 `core_test` objects with ShapeNet-Part labels: majority mIoU 0.675 → 0.698 (+0.024, 95% CI 0.015–0.034), boundary F1 0.381 → 0.410. Small but significant.
- **Scenes**, on one ScanNet room only so far. The room is split into planes and object segments, and SuperFlex runs on each segment.
  - Gaussian-aware pipeline: Chamfer 4.0 cm, F-score 0.77, 546 primitives.
  - Plain point-cloud pipeline: 6.3 cm, 0.65, 646 primitives.
  - The refinement doesn't help at scene level yet: 4.6 cm with it, against 4.0 cm without.

---

## 8. Still to do

**Compute note:** a refinement version takes about 2 s per object on an RTX 5090, but about 20 s on a Colab GPU. The remaining 17 ablation versions take roughly 2 hours on the 5090, against about 11 hours on Colab.

---

## 9. How to run

```bash
pip install -r requirements.txt
bash scripts/setup_third_party.sh            # SuperFlex @ 15b63b2 + compile patch
# checkpoints -> checkpoints/<name>/{ckpt.pt,config.yaml}
huggingface-cli login                        # ShapeSplat is gated
python scripts/build_object_subsets.py       # fetches only the objects listed in splits/
python scripts/selfcheck.py                  # every line should say PASS

# main result
python scripts/run_objects.py --subset core_test --names ff_centres_fps gs_refine pc_refine_surface_twosided oracle_occ oracle_full
# task 6 ablation (120 objects)
python scripts/run_objects.py --subset core_test --limit-per-category 10 --names CORE_ABLATION
# tables -> outputs/report/tables.md
python scripts/make_report.py
```

- Per-object results are saved to `outputs/objects/<subset>/<variant>/metrics.csv`.
- Every variant name is defined in `gsdecomp/variants.py`.
- To run on Colab without changing the code, use `L335_task6_ablation.ipynb`. It drives the same functions and saves results to Google Drive.

| Variant name | Meaning |
|---|---|
| `ff_centres_fps` | Baseline: SuperFlex on 4,096 FPS-sampled Gaussian centres |
| `gs_refine` | Our method |
| `pc_refine_surface_twosided` | Control: refinement with the surface term only |
| `oracle_occ` | Upper bound: refinement with true occupancy |
| `oracle_full` | True surface points in + true occupancy |
| `abl_attr_position` / `_pos_opacity` / `_pos_cov` | Attribute ablation (section 7.2) |
