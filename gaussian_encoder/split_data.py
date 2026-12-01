
import json
from pathlib import Path

import numpy as np


def split_samples(samples, split_path, *, n_test=40, seed=42):
    """Return training and test samples, reusing the saved object IDs."""
    by_id = {sample["object_id"]: sample for sample in samples}
    if len(by_id) != len(samples):
        raise ValueError("Samples contain duplicate object IDs.")

    split_path = Path(split_path)
    if split_path.exists():
        split = json.loads(split_path.read_text())
    else:
        if not 0 < n_test < len(by_id):
            raise ValueError("n_test must leave at least one training sample.")

        ids = np.random.default_rng(seed).permutation(sorted(by_id)).tolist()
        split = {"seed": seed, "train_ids": ids[n_test:], "test_ids": ids[:n_test]}

        split_path.parent.mkdir(parents=True, exist_ok=True)
        with split_path.open("x") as file:
            json.dump(split, file, indent=2)

    train_ids, test_ids = split["train_ids"], split["test_ids"]
    all_ids = train_ids + test_ids
    if not train_ids or not test_ids or len(set(all_ids)) != len(all_ids):
        raise ValueError("The split must contain nonempty, disjoint sets of unique IDs.")

    missing_ids = set(all_ids) - by_id.keys()
    if missing_ids:
        raise ValueError(f"Samples are missing IDs from the saved split: {sorted(missing_ids)}")

    return [by_id[i] for i in train_ids], [by_id[i] for i in test_ids]
