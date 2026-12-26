#!/usr/bin/env bash
# Tanks&Temples Barn(外部环绕小型建筑)全自动流水线:
#   抽帧(每3帧取1) → 质量门控(缩到1400px) → COLMAP九步重建 → 评估报告
# 用法: nohup bash scripts/run_tt_barn.sh > logs/barn_pipeline.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
SRC=data/tt_barn/raw/Barn

mkdir -p data/tt_barn/src_sub
i=0
for f in $(ls "$SRC" | sort); do
  i=$((i+1))
  if [ $((i % 3)) -eq 0 ]; then cp "$SRC/$f" data/tt_barn/src_sub/; fi
done
echo "SUBSAMPLED=$(ls data/tt_barn/src_sub | wc -l) $(date +%T)"

.venv/Scripts/python.exe scripts/1prepare_dataset.py \
  --src data/tt_barn/src_sub --dst data/tt_barn/images \
  --max_size 1400 --report data/tt_barn/quality.md
echo "PREPARE_DONE $(date +%T)"

.venv/Scripts/python.exe scripts/2reconstruct.py \
  --image_path data/tt_barn/images --workspace workspace/barn
echo "RECONSTRUCT_DONE $(date +%T)"

.venv/Scripts/python.exe scripts/3evaluate_model.py \
  --workspace workspace/barn --out outputs/barn_eval.md
echo "PIPELINE_DONE $(date +%T)"
