import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(HERE)

sys.path.insert(0, REPO)

SPLITS = os.path.join(HERE, "splits")
OUTPUTS = os.path.join(HERE, "outputs")

CACHE = os.path.join(OUTPUTS, "cache")
RUNS = os.path.join(OUTPUTS, "runs")
EVAL = os.path.join(OUTPUTS, "eval")
MESHES = os.path.join(OUTPUTS, "meshes")
