# Task 7 - Extensions (part consistency, scenes)

## Part consistency

```
python scripts/eval_parts.py                              # ShapeNet-Part, 420 objects
```

## Scenes

```
python scripts/eval_scenes.py --subset scene_subset       # 20 scenes
python scripts/eval_scenes.py --subset scene_replica_gt   # 4 Replica scenes with ground-truth meshes
```

## Results

```
python scripts/extensions_report.py                       # tables for both
```

Results are written to `outputs/`.
