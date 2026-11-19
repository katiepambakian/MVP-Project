from __future__ import annotations

import json
import os

import numpy as np

from . import paths

ROOT = os.path.join(paths.SHAPENET_PART, "partanno_v0_normal")

CATEGORIES = {
    "02691156": "Airplane",
    "02773838": "Bag",
    "02954340": "Cap",
    "02958343": "Car",
    "03001627": "Chair",
    "03261776": "Earphone",
    "03467517": "Guitar",
    "03624134": "Knife",
    "03636649": "Lamp",
    "03642806": "Laptop",
    "03790512": "Motorbike",
    "03797390": "Mug",
    "03948459": "Pistol",
    "04099429": "Rocket",
    "04225987": "Skateboard",
    "04379243": "Table",
}

SEG_CLASSES = {
    "Earphone": [16, 17, 18],
    "Motorbike": [30, 31, 32, 33, 34, 35],
    "Rocket": [41, 42, 43],
    "Car": [8, 9, 10, 11],
    "Laptop": [28, 29],
    "Cap": [6, 7],
    "Skateboard": [44, 45, 46],
    "Mug": [36, 37],
    "Guitar": [19, 20, 21],
    "Bag": [4, 5],
    "Lamp": [24, 25, 26, 27],
    "Table": [47, 48, 49],
    "Airplane": [0, 1, 2, 3],
    "Pistol": [38, 39, 40],
    "Chair": [12, 13, 14, 15],
    "Knife": [22, 23],
}


def list_objects(cat: str) -> list:
    d = os.path.join(ROOT, "shape_data", cat)
    return sorted(f[:-4] for f in os.listdir(d) if f.endswith(".txt"))


def split_pairs(split: str) -> list:
    with open(os.path.join(ROOT, "train_test_split", f"shuffled_{split}_file_list.json")) as f:
        items = json.load(f)
    return [tuple(p.split("/")[-2:]) for p in items]


def load(cat: str, obj: str) -> dict:
    a = np.loadtxt(os.path.join(ROOT, "shape_data", cat, obj + ".txt"), dtype=np.float32)
    return {
        "points": a[:, :3].copy(),
        "normals": a[:, 3:6].copy(),
        "labels": a[:, 6].astype(np.int64),
    }
