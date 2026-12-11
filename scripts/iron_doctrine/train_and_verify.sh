#!/usr/bin/env bash
set -euo pipefail

BRO_HEADLESS="${BRO_HEADLESS:-/home/j/projects/bro/build-release/bro-headless}"
DISTILL_BIN="${DISTILL_BIN:-/home/j/projects/brolm/build_vk/tools/brolm_distill_slivers}"
TEACHER_DIR="${TEACHER_DIR:-/home/j/projects/brolm/weights/Qwen4-35B-A3B}"
OUT_DIR="/home/j/projects/brolm/weights/iron_doctrine"
DATA_DIR="${OUT_DIR}/data"
SCRIPT_DIR="/home/j/projects/brolm/scripts/iron_doctrine"
APP_HOST="${APP_HOST:-/home/j/projects/broworkshop/demos/dom-lab}"

echo "=== [1/3] Generating Iron Doctrine 6-sliver datasets ==="
"${BRO_HEADLESS}" --no-gpu --grant files "${APP_HOST}" "${SCRIPT_DIR}/gen_doctrine_data.js"

echo "=== [2/3] Distilling 6 Qwen4-projected micro-reflex slivers on Vulkan ==="
"${DISTILL_BIN}" \
  --teacher "${TEACHER_DIR}" \
  --data-dir "${DATA_DIR}" \
  --out-dir "${OUT_DIR}" \
  --models "d0_gate:3,d2_command+copy:4,d1_quartermaster+copy:4,d1_vanguard+copy:4,d1_scorer:2,d3_critic:2" \
  --oov-ids "${DATA_DIR}/oov_ids.json" \
  --shortlist 4096 \
  --seq 384 \
  --epochs 32 \
  --batch 16 \
  --anchor-samples 6 \
  --lr 1.4e-3 \
  --copy-next \
  --reuse-init

echo "=== [3/3] Verifying all 6 slivers + SMT + OOV copy + varlen scoreCandidates + GPU ReflexTrainer ==="
"${BRO_HEADLESS}" --grant files "${APP_HOST}" "${SCRIPT_DIR}/verify_iron_doctrine.js"
