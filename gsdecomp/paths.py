import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET = os.path.join(ROOT, "dataset")
THIRD_PARTY = os.path.join(ROOT, "third_party")
CHECKPOINTS = os.path.join(ROOT, "checkpoints")
OUTPUTS = os.path.join(ROOT, "outputs")
SPLITS = os.path.join(ROOT, "splits")

SHAPESPLAT = os.path.join(DATASET, "shapesplat")
OCCNET = os.path.join(DATASET, "shapenet_occnet")
OCCNET_ZIP_URL = (
    "https://s3.eu-central-1.amazonaws.com/avg-projects/occupancy_networks/data/dataset_small_v1.1.zip"
)
OCCNET_ZIP_INDEX = os.path.join(OCCNET, "zip_index.json")
SHAPENET_PART = os.path.join(DATASET, "shapenet_part")

SCENESPLAT = os.path.join(DATASET, "scenesplat7k")
SCENESPLAT_META = os.path.join(SCENESPLAT, "meta")

SUPERFLEX_REPO = os.path.join(THIRD_PARTY, "superflex")


def superflex_ckpt(name: str = "superflex") -> str:
    return os.path.join(CHECKPOINTS, name)


def ensure(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path
