#!/usr/bin/env bash
# Runs the sustained 500-tick live 5-window chaos & endurance stress test (7 micro-models in 1 GPU process).
set -euo pipefail

BRO_HEADLESS="${BRO_HEADLESS:-/home/j/projects/bro/build-release/bro-headless}"
EVAL_JS="/home/j/projects/brolm/scripts/hierarchy/eval_endurance_stream.js"
OUT_JSONL="${1:-/tmp/bro_endurance_wave6.jsonl}"
TOTAL_TICKS="${2:-500}"

TMP_HOST=$(mktemp -d /tmp/bro_endurance_host_XXXXXX)
mkdir -p "$TMP_HOST/cfg" "$TMP_HOST/data"
cleanup() { rm -rf "$TMP_HOST"; }
trap cleanup EXIT

CFG_JSON=$(python3 -c 'import json,sys; print(json.dumps({"outJsonl": sys.argv[1], "totalTicks": int(sys.argv[2])}))' "$OUT_JSONL" "$TOTAL_TICKS")

BRO_ENDURANCE_CFG="$CFG_JSON" \
XDG_CONFIG_HOME="$TMP_HOST/cfg" \
XDG_DATA_HOME="$TMP_HOST/data" \
XDG_CACHE_HOME="${XDG_CACHE_HOME:-/home/j/.cache}" \
  "$BRO_HEADLESS" --grant files,spawn "/home/j/projects/helmapps/calculator" "$EVAL_JS"
