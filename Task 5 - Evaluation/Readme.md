# L335 Task 5: Evaluation of the Gaussian-aware refinement

Group project: *Learning Structural Primitive Decomposition from 3D Gaussian Splatting*  


Notebook: `L335 task5 evaluation.ipynb` (runs on a **CPU** Colab runtime, no GPU needed)

---

## 1. The task

> Evaluate the proposed method against point-cloud-based decomposition baselines on
> ShapeSplat, measuring reconstruction accuracy (Chamfer distance, IoU), representation
> compactness (number of primitives), and computational efficiency. Investigate whether
> processing the full Gaussian representation improves decomposition compared to using
> Gaussian centers alone or point clouds sampled from the original geometry.

Group additions:
1. Case study: look into the dataset and the raw samples.
2. Why some objects get bad results, and on what type of data.

---

## 2. Background: what is being compared

### SuperFlex (the starting point)
SuperFlex is a pretrained network that takes a 3D point cloud (4,096 points) and, in one
forward pass, predicts up to 16 **superquadrics**: rounded box-like "blocks", each with
size, roundness, position, rotation, tapering and bending. Blocks with an existence score
above 0.5 are kept. We use the released checkpoint (commit `15b63b2`) and **never
retrain it**: its weights stay frozen in every experiment.

### Baseline: plain SuperFlex on Gaussian centres (`ff_centres_fps`)
The normal point-cloud approach. Take the 3D Gaussian Splat of an object, keep only the
centre (position) of each Gaussian, pick 4,096 of them with farthest-point sampling, and
run SuperFlex once. The opacity, size, shape and colour of each Gaussian are thrown away.

### Baseline refinement: point-cloud refinement (`pc_refine_surface_twosided`)
SuperFlex's own test-time refinement, driven only by the point cloud: after the first
guess, the block parameters are optimised so that the block surfaces and the points
match each other (a two-sided surface distance). It still sees only points, so it cannot
tell the inside of an object from the outside.

### Our method: Gaussian-aware refinement (`gs_refine`, task 4.3)
Uses the **full** Gaussians, not just their centres:
1. Start from SuperFlex's first guess on the Gaussian centres (same as the baseline).
2. Render the splat from **96 virtual cameras** (elevations from −15° to 90°).
3. **Carve space**: a point counts as empty if at least 2 cameras see through it
   (transmittance-based, margin 0.012, threshold 0.5). This gives a solid/empty map
   of the object, built from each Gaussian's position, size/shape (covariance) and opacity.
4. **Refine** the blocks for 1,000 Adam steps to match that map. The loss is
   −log IoU with the carved occupancy, plus surface, bounding-box and overlap terms.

### Upper bound: refinement with the true occupancy (`oracle_occ`)
The same refinement, but using the **true** inside/outside labels in place of the carved
map. It shows the best this refinement could do with perfect carving.

### Input variants (second half of the question)
| Version | Input to SuperFlex | Refined? |
|---|---|---|
| Centres (`ff_centres`) | Gaussian centres only | no |
| Footprint (`ff_footprint`) | points spread over each Gaussian's full size and shape | no |
| Clean points (`ff_reference`) | points sampled on the **true** surface (original geometry) | no |
| Ours (`C_carve_m0.012`) | Gaussian centres + Gaussian-aware refinement | yes |

---

## 3. Data, objects and measures

**Splats:** ShapeSplat (`ShapeSplats/shapenet_3dgs_preprocessed`), 3D Gaussian Splats of
ShapeNet objects.

**Ground truth:** the ShapeNet data prepared for Occupancy Networks (only the data, not the
network): `points.npz` (points labelled inside/outside, used for IoU) and `pointcloud.npz`
(surface points, used for Chamfer and F-score).

**Objects:**
| Set | Objects | Used for |
|---|---|---|
| `core_test` | 300 (25 from each of 12 categories) | main comparison (Part 1) |
| `core_val` | 48 | input variants (Part 2) |
| 120-object subset | 10 per category from `core_test` (task 6 subset) | inputs check (Part 3), case study (Part 4) |

**Measures:**
| Measure | Meaning | Better |
|---|---|---|
| IoU | overlap between the blocks and the true solid shape | higher |
| Chamfer ×100 | average gap between block surfaces and the true surface | lower |
| F-score | share of the surface that is nearly right | higher |
| primitives | number of blocks kept (compactness) | fewer |
| seconds per object | time (efficiency) | lower |

**Statistics:** every comparison is object by object (paired). We use the Wilcoxon
signed-rank test (p < 0.05 means the difference is real, not luck) and Spearman
correlation for the case study.

**Nothing is retrained or re-run in task 5.** Every method had already been run and saved
one row of scores per object (`metrics.csv`). The notebook reads and compares those files,
and opens the raw splats for the case study.

---

## 4. How to run it

### 4.1 Get access (one time)
1. I share my Google Drive folder **`L335`** 
2. In Google Drive, open **Shared with me**, right-click `L335`, choose
   **Organise → Add shortcut**, and put the shortcut in **My Drive**.
   (A folder that is only "Shared with me" is not visible to Colab.)
3. Check that it contains:
   ```
   L335/
   ├── MVP-Project.zip                    # group repo, includes 4.3 saved results
   ├── task6_results/core_test_n10/       # task 6 runs (120 objects)
   │   ├── ff_centres_fps/   metrics.csv, pred.npz
   │   ├── gs_refine/        metrics.csv, pred.npz
   │   └── abl_attr_position/ metrics.csv
   └── task6_dataset/                     # splats + ground truth of the 120 objects
   ```

### 4.2 Open and set up the notebook
1. Open `L335 task5 evaluation.ipynb` in Google Colab.
2. Runtime → Change runtime type → **CPU**.
3. In the first code cell (settings), check the paths:
   ```python
   DRIVE = "/content/drive/MyDrive/L335"        # change if your shortcut has another name/place
   OUT = DRIVE + "/task5_results <add name so that you dont overwrite my results"      # where tables and pictures are saved
   ```
   

### 4.3 Run
Runtime → **Run all**. Allow Google Drive access when asked.  
Setup installs two small packages (`plyfile`, `trimesh`) and downloads SuperFlex's code
from GitHub, which is only used to draw the blocks. 

### 4.4 What the notebook does
| Part | What it does | Saved to `OUT` |
|---|---|---|
| 0 | Settings, Drive, unzip repo, imports, helper functions | – |
| 1 | Ours vs baselines on 300 objects: scores, paired tests, per category, timing | `table1_main_300.csv`, `table2_per_category.csv`, `fig1_per_category.png` |
| 2 | Centres vs footprint vs clean points vs ours (48 objects) | `table3_inputs_48.csv` |
| 3 | Centres-only vs full-Gaussian refinement (120 objects) | `table4_subset_120.csv` |
| 4 | Case study: raw-data measures, correlations, categories, pictures of 4 objects | `raw_data_120.csv`, `table5_categories_raw_data.csv`, `fig2_what_goes_with_low_iou.png`, `case_*.png` |

Comparisons print as sentences, for example:
```
Ours vs Baseline on iou:
   average 0.705 vs 0.597 | A better on 108 of 120 objects | p = 1.5e-18 -> a REAL difference
```

---

## 5. Results

### 5.1 Ours vs point-cloud baselines (300 test objects)
| Version | IoU ↑ | Chamfer ×100 ↓ | F-score ↑ | Blocks | s / object |
|---|---|---|---|---|---|
| Baseline (centres) | 0.597 | 1.710 | 0.373 | 5.04 | 0.63 |
| Point-cloud refinement | 0.355 | 3.385 | 0.242 | 5.04 | 2.25 |
| **Ours** | **0.699** | **1.504** | **0.462** | 5.03 | 2.17 |
| Upper bound (true occupancy) | 0.834 | 1.319 | 0.545 | 5.03 | 1.92 |

| Paired comparison | Change | Objects better | p |
|---|---|---|---|
| Ours vs baseline · IoU | +0.102 | 266 / 300 | 5×10⁻⁴¹ |
| Ours vs baseline · Chamfer ×100 | −0.207 | 231 / 300 | 2×10⁻²⁶ |
| Ours vs baseline · F-score | +0.089 | 255 / 300 | 2×10⁻³⁴ |
| Ours vs point-cloud refinement · IoU | +0.344 | 296 / 300 | 8×10⁻⁵¹ |
| Upper bound vs ours · IoU | +0.135 | 297 / 300 | 8×10⁻⁵¹ |

- **Accuracy:** ours is better on all three measures and in **all 12 categories**.
  The largest gain is chair (+0.163) and the smallest is bench (+0.026).
- **Compactness:** unchanged, about 5 blocks per object.
- **Point-cloud refinement makes results worse:** with points only it can't tell inside
  from outside. So the gain comes from the Gaussian rendering, not from refinement itself.
- **Room left:** the upper bound is 0.135 IoU higher, which is lost to errors in the carved map.

**Efficiency (RTX 5090, per object):**
| Step | Baseline | Ours |
|---|---|---|
| Pick 4,096 input points | 0.628 s | 0.688 s |
| SuperFlex first guess | 0.003 s | 0.001 s |
| Carve space with cameras | – | 0.226 s |
| Refinement (1,000 steps) | – | 1.258 s |
| **Total** | **0.631 s** | **2.173 s** |
| Peak GPU memory | 2.2 GB | 8.5 GB |

Ours is about 3.5× slower and refinement is 58% of its time. Task 6 showed that 100 steps
gives IoU 0.700 vs 0.705, so the cost can be cut. On a Colab GPU the method took
about 20 s per object.

### 5.2 Full Gaussians vs centres vs clean points
**48 validation objects:**
| Input | Refined? | IoU ↑ | Chamfer ×100 ↓ | F-score ↑ |
|---|---|---|---|---|
| Gaussian centres | no | 0.587 | 1.540 | 0.418 |
| Footprint (full Gaussians as points) | no | 0.582 | 1.508 | 0.436 |
| Clean points from the true shape | no | 0.687 | 1.279 | 0.471 |
| Ours: centres + Gaussian-aware refinement | yes | 0.685 | 1.335 | 0.505 |

| Paired IoU comparison | Better | p | Verdict |
|---|---|---|---|
| Footprint vs centres | 27 / 48 | 0.65 | no real difference |
| Clean points vs centres | 44 / 48 | 1×10⁻¹¹ | real: +0.100 |
| Ours vs clean points | 31 / 48 | 0.22 | no real difference |

**120 objects, both refined:** centres only (Gaussians as small balls) 0.540 vs full
Gaussians 0.705. Full Gaussians are better on 119 / 120 objects (p = 2×10⁻²¹).

**Answer:** noisy splat centres cost about 0.10 IoU compared with clean points from the
original geometry. Feeding the full Gaussians to SuperFlex **as more input points does
not help**. Using them **through rendering and carving does**: ours matches clean points
from the true shape. *(Caveat: the 48 validation objects were also used to choose the
carving margin, so ours may be slightly optimistic here.)*

### 5.3 Case study: which objects score badly, and why (120 objects)
Measured on the raw splats and ground truth: number of Gaussians, faint Gaussians
(opacity < 0.1), Gaussians > 2% from the true surface, true surface with no Gaussian
nearby, and solidity (share of the bounding box inside the object).

| Measure | Link with our IoU | Link with gain from refinement |
|---|---|---|
| Number of Gaussians | −0.20 (p 0.03) | −0.31 (p 0.0007) |
| Faint Gaussians | none (p 0.4) | none (p 0.1) |
| Solidity | +0.37 (p 3×10⁻⁵) | none (p 0.2) |
| Gaussians away from surface | +0.80 (p 2×10⁻²⁷) | +0.35 |
| Surface not covered | +0.41 (p 3×10⁻⁶) | +0.28 |

**Caveat:** the last two measures were meant to detect floaters and holes, but they rise
with solidity (correlations 0.57 and 0.90). In bulky objects many Gaussians sit *inside*
the object, away from the surface. So they mostly measure "this object is bulky", not splat
quality.

**Findings:**
1. **Thin, open objects score lowest.** By our IoU the bottom four categories are bench
   0.563, table 0.620, lamp 0.644 and chair 0.645. They fill only 1–5% of their box, so a
   small error is a large share of the volume. 7 of the 8 worst objects are benches,
   chairs, a lamp, a table or a cabinet.
2. **Detailed objects gain least.** Objects with more Gaussians (e.g. benches with slats)
   improve less: about 5 blocks can't show many small parts.
3. **Faint Gaussians don't matter.**

**Individual objects (picked automatically):**
| Case | Object | IoU baseline → ours | What happened |
|---|---|---|---|
| Biggest improvement | cabinet | 0.474 → 0.852 | The first guess leaves gaps; carving shows the solid body and the blocks grow to fill it |
| Typical | telephone | 0.828 → 0.938 | One block, fitted more tightly |
| Helped least | two-shelf table | 0.571 → 0.401 | The bottom-shelf block swells into a thick slab: from outside, the gap between thin shelves looks solid |
| Worst | car | 0.281 → 0.258 | The blocks look right, but every method scores badly and other cars score about 0.8. The ground-truth file is probably faulty (unconfirmed) |

---

## 6. Conclusions
1. **The Gaussian-aware refinement beats point-cloud decomposition**: IoU 0.597 → 0.699
   on 300 objects, with better Chamfer and F-score, the same number of primitives, and
   about 3.5× the time.
2. **The full Gaussian representation helps only through rendering**, not as extra input
   points. It closes the gap between splat centres and clean geometry.
3. **It fails mainly on thin and highly detailed objects**: thin stacked parts get
   over-filled, and many small parts are too many for about 5 blocks.
4. **Some failures are the data**: the worst car looks like a faulty ground-truth shape.

## 7. Limitations
- Timings come from one GPU (RTX 5090). Colab is slower.
- The 48-object input comparison shares objects with the tuning of the carving margin.
- The case study uses 10 objects per category.
- The car's ground truth has not been checked yet.
- Two raw-data measures are confounded with solidity (see 5.3).
