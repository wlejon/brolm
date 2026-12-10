#!/usr/bin/env bash
# Runs the live 5-window concurrent BRO_CONTROL evaluation for the unconstrained
# 3-level closed-loop neural desktop hierarchy (zero 35B LLM loaded at runtime).
set -euo pipefail

BRO_HEADLESS="${BRO_HEADLESS:-/home/j/projects/bro/build-release/bro-headless}"
EVAL_JS="/home/j/projects/brolm/scripts/hierarchy/eval_live_synthesis.js"
WEIGHTS_DIR="${1:-/home/j/projects/brolm/weights/hierarchy}"
OUT_JSONL="${2:-/tmp/bro_3lvl_eval.jsonl}"

TMP_HOST=$(mktemp -d /tmp/bro_3lvl_host_XXXXXX)
mkdir -p "$TMP_HOST/cfg" "$TMP_HOST/data"
cleanup() { rm -rf "$TMP_HOST"; }
trap cleanup EXIT

CFG_JSON=$(python3 -c 'import json,sys; print(json.dumps({"weightsDir": sys.argv[1], "outJsonl": sys.argv[2]}))' "$WEIGHTS_DIR" "$OUT_JSONL")

BRO_EVAL_CFG="$CFG_JSON" \
XDG_CONFIG_HOME="$TMP_HOST/cfg" \
XDG_DATA_HOME="$TMP_HOST/data" \
XDG_CACHE_HOME="${XDG_CACHE_HOME:-/home/j/.cache}" \
  "$BRO_HEADLESS" --grant files,spawn "/home/j/projects/helmapps/calculator" "$EVAL_JS"
