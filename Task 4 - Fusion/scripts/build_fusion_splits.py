#!/usr/bin/env python
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsfusion import SPLITS

N_DEV = 30


def split_file(name):
    return os.path.join(SPLITS, name + ".json")


def main():
    with open(split_file("fusion_train")) as f:
        small = json.load(f)
    with open(split_file("fusion_train_300")) as f:
        large = json.load(f)

    in_small = set()
    for r in small["objects"]:
        in_small.add((r["cat"], r["obj"]))

    cats = []
    for r in large["objects"]:
        if r["cat"] not in cats:
            cats.append(r["cat"])

    rng = random.Random(0)
    dev = []
    more = []

    for c in cats:
        extra = []
        for r in large["objects"]:
            if r["cat"] == c and (r["cat"], r["obj"]) not in in_small:
                extra.append(r)

        rng.shuffle(extra)
        dev += extra[:N_DEV]
        more += extra[N_DEV:]

    dev_meta = dict(large["meta"])
    dev_meta["note"] = ("fusion dev set: 30 objects per category from the OccNet train split, "
                        "disjoint from fusion_train / fusion_train_big, core_val and core_test")

    big_meta = dict(large["meta"])
    big_meta["note"] = ("fusion_train (1200) plus the remaining registered train-split "
                        "objects (fusion_train_300 minus fusion_dev)")

    out = {
        "fusion_dev": {"meta": dev_meta, "objects": dev},
        "fusion_train_big": {"meta": big_meta, "objects": small["objects"] + more},
    }

    for name, d in out.items():
        with open(split_file(name), "w") as f:
            json.dump(d, f)
        print(name, len(d["objects"]), "objects")


if __name__ == "__main__":
    main()
