#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
source /venv/main/bin/activate
mkdir -p outputs/logs

run() {
    python scripts/run_objects.py "${@:2}" 2>&1 \
        | grep -v -E '^\s*$|FutureWarning|warnings.warn|TRITON|warn_once' \
        > "outputs/logs/$1.txt"
}

run core_test_main      --subset core_test --names ff_centres_fps gs_refine pc_refine_surface_twosided oracle_occ oracle_full
run part_test_main      --subset part_test --names ff_centres_fps gs_refine

run core_test_baseline  --subset core_test --groups baseline
run core_test_track3    --subset core_test --groups track3

run core_test_ablation  --subset core_test --limit-per-category 10 --names CORE_ABLATION
run part_test_ablation  --subset part_test --limit-per-category 10 --names PART_SET
