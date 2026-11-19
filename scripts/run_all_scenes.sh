#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
source /venv/main/bin/activate
mkdir -p outputs/logs

F='^\s*$|FutureWarning|warnings.warn|TRITON|warn_once'

run() {
    python scripts/run_scenes.py "${@:2}" 2>&1 \
        | grep --line-buffered -v -E "$F" \
        > "outputs/logs/$1.txt"
}

MAIN="pc_baseline pc_baseline_robust gs_partition_ff gs_input_ff gs_refine"
ABL="abl_surface_only abl_centres_input abl_iou_objective abl_one_sided abl_app abl_attr_position pc_refine_surface enc_unsup_robust_refine enc_base_ff enc_base_refine"

run scenes_replica_gt           --subset scene_replica_gt --methods $MAIN
run scenes_subset               --subset scene_subset     --methods $MAIN

run scenes_replica_gt_ablation  --subset scene_replica_gt --methods $ABL
run scenes_subset_ablation      --subset scene_subset --methods $ABL \
    --scenes scene0298_00 47332320 e3ad7115db 531cff02-0021-28f6-8deb-a71f6c628346 ai_006_008

run scenes_partition_noverify   --subset scene_replica_gt --no-verify --tag _noverify \
    --methods gs_partition_ff gs_input_ff gs_refine
run scenes_partition_gsnormals  --subset scene_replica_gt --partition-normals --tag _gsnormals \
    --methods gs_partition_ff gs_refine
