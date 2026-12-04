# Learning Structural Primitive Decomposition from 3D Gaussian Splatting

**L335 Machine Visual Perception · group project · Supervisor: Hakan Aktas (hea39)**

We take objects that are already stored as 3D Gaussian Splats (3DGS) and describe each one with a few simple solid shapes (superquadrics), for example one slab for a seat and four cylinders for the legs. We do this without the original photos and without retraining the splats.

**Research question:** do the extra attributes each Gaussian carries (size, orientation, opacity, colour) help build better shapes than using the Gaussian centres as plain points?

---

## SuperFlex

[SuperFlex](https://arxiv.org/abs/2607.01015) ([code](https://github.com/GabrielTavernini/superflex)) is the method we build on.

- **Input:** a point cloud of 4,096 points.
- **Output:** a small set of superquadrics. Each one can also bend and taper, so it is described by 19 numbers. Each also gets an "exists" score, and we keep it if the score is above 0.5.
- **How it works:** a point encoder (PVCNN) describes each point; a transformer decoder turns those descriptions into the shapes. It runs in one pass, about 0.02 s per object.
- **Trained on:** clean points sampled from ShapeNet meshes, never on splats.

**How we use it**
- **Task 2:** pretrained SuperFlex is our baseline. We feed it Gaussian centres.
- **Task 4:** SuperFlex is the model each approach modifies.


**Installing (Colab)**
```bash
git clone https://github.com/GabrielTavernini/superflex.git && cd superflex
pip install omegaconf hydra-core plyfile trimesh gdown h5py torch_geometric huggingface_hub scikit-image
pip install -e . --no-deps
gdown --folder 1Ospu8mFz4kEQf5a6pnOOx87z-xWR6kQe -O checkpoints/superflex
```

**Known problems**
- **Don't use `requirements.txt`.** Its `torch-cluster` won't build, and it isn't needed.
- **PVCNN import error.** Replace the compiled voxel functions with the plain-PyTorch versions in our notebooks, then restart the session.
- **No GPU.** Run the CPU-mode cell in our notebooks.

---

## Data

- **Splats:** [ShapeSplat ModelNet_Splats](https://huggingface.co/datasets/ShapeSplats/ModelNet_Splats) on Hugging Face. You need to request access and use a token.
- **True shapes:** [ModelNet40](http://modelnet.cs.princeton.edu/ModelNet40.zip) meshes.
- **Test set:** the first 70 ModelNet40 test chairs. We use the same chairs for every task.
- **Alignment:** splats and meshes are in different coordinate frames, so we align each pair first:
  1. remove floaters;
  2. try the 48 possible axis flips and swaps;
  3. refine with rigid ICP.

---

## Evaluation methods

All methods are scored the same way, against the true ModelNet mesh:

| Metric | What it measures | Better |
|---|---|---|
| **IoU** | How well the shapes fill the object's volume | Higher |
| **Chamfer distance (L1, L2)** | Average gap between predicted and true surfaces | Lower |
| **F-score @ 1%** | Share of the surface that is nearly right | Higher |
| **Number of primitives** | How compact the result is | Fewer (if accuracy holds) |
| **Time per object** | Efficiency | Lower |

**Comparing two methods:** we check, chair by chair, which method wins. Then a Wilcoxon signed-rank test tells us whether the difference is real (p < 0.05) or could be luck.

---

## Tasks and what we look for

### Task 1: Literature 
**Goal:** understand 3DGS, primitive decomposition (SuperDec, SuperFlex, ResFit) and the hybrid Gaussian–primitive methods (GaussianBlock, PartGS, BrepGaussian, ShapeSplat, SceneSplat).

**What we look for:** the gap. Existing hybrid methods learn primitives from photos during reconstruction. None works on a splat that already exists.

### Task 2: Baseline 
**Goal:** run pretrained SuperFlex on Gaussian centres from ShapeSplat.

**What we look for:** how much worse splats are than clean points, and where they lose.

**Result:** IoU is 0.41 from splats against 0.58 from clean mesh points. Surface accuracy is close. **Splats mainly lose volume.**

### Task 3: What do Gaussian attributes tell us? 
**Goal:** check whether size, orientation, opacity and colour carry geometric information beyond position.

**What we look for:** better surface normals, a signal for trustworthy versus stray Gaussians, and hints of where one part ends and the next begins.

**Result:**
- **Orientation:** a Gaussian's thinnest axis gives better normals than the centres alone (23.7° error against 35.7°).
- **Opacity:** a good trust signal. 40% of very transparent Gaussians lie off the surface.
- **Part boundaries:** inconclusive, because we need real part labels.

### Task 4: Gaussian-aware decomposition: three approaches
**Goal:** make SuperFlex use Gaussian information. Each of us tried one approach.

| Approach | Idea | Status |
|---|---|---|
| **4.1** | Feed Gaussian attributes into SuperFlex's point encoder | Explored |
| **4.2** | Add features from a pretrained Gaussian network (Gaussian-MAE) | Done: **no gain** over the fine-tuned control (IoU 0.515 vs 0.517, p = 0.91) |
| **4.3** | **Gaussian-aware loss / refinement** | **Selected** |

* Code, data links and results so far for 4.3 (and the task 7 extensions) are described in [README_task4_3.md](README_task4_3.md).
* Code, data and links to development notebooks for part 4.1 can be found on the gaussian_encoder branch [Link](https://github.com/katiepambakian/MVP-Project/tree/gaussian-aware-encoder/gaussian_encoder)

**What we look for:** a method that beats the **fine-tuned control**, not just pretrained SuperFlex. Fine-tuning alone already raises IoU from 0.41 to 0.52.

**Why 4.3:** task 3's clearest signals were orientation (normals) and opacity (trust). Both fit naturally into the loss:
- weight each Gaussian by its opacity;
- reward shape surfaces whose normals agree with the Gaussians' normals.

4.3 also targets a side effect of fine-tuning: shapes get "fatter", and F-score drops from 0.49 to 0.35.

### Task 5: Evaluation
**Goal:** compare our 4.3 method against the baselines on ShapeSplat.

**What we look for:** does the full Gaussian representation beat centres alone, and how close does it get to clean mesh points? We compare five rows:
1. mesh points;
2. all centres;
3. opaque centres only;
4. the fine-tuned control;
5. ours.

All five use the metrics above, and we may add more categories than chairs.

### Task 6: Ablation
**Goal:** find out which parts of our method matter.

**What we look for:** the effect of each Gaussian attribute (position, covariance, orientation, opacity, colour) switched on and off, and of using the loss during training versus only as refinement at test time. Each variant is compared against the control.

### Task 7: Optional
**Goal:** check structural consistency with part labels (ShapeNet-Part), or extend to full scenes (SceneSplat-7K).

**What we look for:** whether each predicted shape covers one real part, such as a leg or the seat. This would also settle task 3's open boundary question.

---

## References
[3DGS](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [ShapeSplat / Gaussian-MAE](https://github.com/qimaqi/ShapeSplat-Gaussian_MAE) · [SuperDec](https://arxiv.org/abs/2504.00992) · [SuperFlex](https://arxiv.org/abs/2607.01015) · [ResFit](https://bardofcodes.github.io/superfit/) · [GaussianBlock](https://arxiv.org/abs/2410.01535) · [PartGS](https://arxiv.org/abs/2408.10789) · [BrepGaussian](https://arxiv.org/abs/2602.21105) · [SceneSplat](https://github.com/unique1i/SceneSplat)
