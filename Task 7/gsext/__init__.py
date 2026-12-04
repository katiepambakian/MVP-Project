import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(HERE)

sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Task 4 - Fusion"))

OUTPUTS = os.path.join(HERE, "outputs")

CACHE = os.path.join(OUTPUTS, "cache")
EVAL = os.path.join(OUTPUTS, "eval")
