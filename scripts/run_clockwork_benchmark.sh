#!/usr/bin/env bash
# Runs the live GPU 4-configuration ablation (Suite A), Fault-Injection Self-Healing (Suite B),
# and 4-Sliver Cross-App Chained Pipelines (Suite C) on real helmapps inside bro-headless.
set -euo pipefail

BRO_HEADLESS="${BRO_HEADLESS:-/home/j/projects/bro/build-release/bro-headless}"
EVAL_JS="/home/j/projects/brolm/scripts/eval_clockwork_helmapps.js"
SLIVER_DIR="${1:-/home/j/projects/brolm/weights/slivers}"
OUT_JSONL="${2:-/tmp/bro_sliver_eval_results.jsonl}"
rm -f "$OUT_JSONL"

run_one() {
  local app="$1"; shift
  local tmp="/tmp/bro_sliver_ep_$$_$RANDOM"
  mkdir -p "$tmp/cfg" "$tmp/data"
  local args_json
  args_json=$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$@")
  local line
  line=$(BRO_EVAL_ARGS="$args_json" XDG_CONFIG_HOME="$tmp/cfg" XDG_DATA_HOME="$tmp/data" XDG_CACHE_HOME="/home/j/.cache" \
    "$BRO_HEADLESS" --grant files "/home/j/projects/helmapps/$app" "$EVAL_JS" 2>&1 \
    | sed -n 's/.*RESULT_JSON://p' | tail -n 1)
  rm -rf "$tmp"
  if [ -n "$line" ]; then
    echo "$line" >> "$OUT_JSONL"
  fi
  echo "$line"
}

echo "=== SUITE A: 25 Held-Out Live Multi-Step Workflows x 4 Ablation Configs ==="
for cfg in open mono two clockwork; do
  pass=0; tot=0
  for app in calculator charmap clock colorpicker texteditor; do
    for idx in 0 1 2 3 4; do
      res=$(run_one "$app" single "$app" "$idx" "$cfg" "$SLIVER_DIR")
      tot=$((tot + 1))
      if echo "$res" | grep -q '"pass":true'; then pass=$((pass + 1)); fi
    done
  done
  echo "  [Suite A | $cfg] $pass / $tot"
done

echo "=== SUITE B: 10 Fault-Injected Self-Healing Runs (two vs clockwork) ==="
for cfg in two clockwork; do
  pass=0; tot=0
  for app in calculator charmap clock colorpicker texteditor; do
    for idx in 0 1; do
      res=$(run_one "$app" fault "$app" "$idx" "$cfg" "$SLIVER_DIR")
      tot=$((tot + 1))
      if echo "$res" | grep -q '"pass":true'; then pass=$((pass + 1)); fi
    done
  done
  echo "  [Suite B | $cfg] $pass / $tot"
done

echo "=== SUITE C: 5 Cross-App Chained Pipelines (4x 3L Slivers: router -> plan/act/critic -> stage2) ==="
ROUTER_OUT=$(run_one calculator router "$SLIVER_DIR")
python3 - "$ROUTER_OUT" "$BRO_HEADLESS" "$EVAL_JS" "$SLIVER_DIR" "$OUT_JSONL" << 'PYEOF'
import json, os, shutil, subprocess, sys, tempfile

router_rows = json.loads(sys.argv[1])
bro_bin, eval_js, sliver_dir, out_jsonl = sys.argv[2:6]
app_map = {
    'helm.calculator': 'calculator',
    'helm.charmap': 'charmap',
    'helm.clock': 'clock',
    'helm.colorpicker': 'colorpicker',
    'helm.texteditor': 'texteditor',
}

def run_stage(app_id, goal, carry, cid, st_num):
    app = app_map.get(app_id)
    if not app:
        return {'pass': False, 'error': f'unknown app {app_id}', 'extracted': '', 'modelMs': 0, 'sliverCalls': 0}
    tmp = tempfile.mkdtemp(prefix='bro_sliver_cross_')
    os.makedirs(os.path.join(tmp, 'cfg'), exist_ok=True)
    os.makedirs(os.path.join(tmp, 'data'), exist_ok=True)
    env = dict(os.environ, XDG_CONFIG_HOME=os.path.join(tmp, 'cfg'),
               XDG_DATA_HOME=os.path.join(tmp, 'data'), XDG_CACHE_HOME='/home/j/.cache',
               BRO_EVAL_ARGS=json.dumps(['stage', app, goal, carry, sliver_dir, cid, str(st_num)]))
    cmd = [bro_bin, '--grant', 'files', f'/home/j/projects/helmapps/{app}', eval_js]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    shutil.rmtree(tmp, ignore_errors=True)
    for line in reversed((p.stdout + '\n' + p.stderr).splitlines()):
        if 'RESULT_JSON:' in line:
            return json.loads(line.split('RESULT_JSON:', 1)[1])
    return {'pass': False, 'error': 'no RESULT_JSON', 'extracted': '', 'modelMs': 0, 'sliverCalls': 0}

def split_clauses(full_goal, pr, carry):
    parts = full_goal.split(', then ', 1)
    if len(parts) < 2:
        parts = full_goal.split(' then ', 1)
    g1 = parts[0].strip()
    g2_raw = parts[1].strip() if len(parts) > 1 else full_goal
    tag = pr.get('carryTag', 'none')
    if pr.get('app2') == 'helm.texteditor' and tag != 'none':
        lit = tag + carry
        if pr.get('stage2Replace'):
            g2 = f'Write "{lit}", replace "Accent" with "Primary", and close Find'
        else:
            g2 = f'Write "{lit}" and toggle Word Wrap'
    else:
        g2 = g2_raw.replace('{CARRY}', carry)
    return g1, g2

cross_pass = 0
for row in router_rows:
    pr = row.get('parsed') or {}
    g1, _ = split_clauses(row['goal'], pr, '')
    s1 = run_stage(pr.get('app1', ''), g1, '', row['id'], 1)
    carry = s1.get('extracted', '')
    _, g2 = split_clauses(row['goal'], pr, carry)
    s2 = run_stage(pr.get('app2', ''), g2, carry, row['id'], 2) if pr.get('app2', 'none') != 'none' else {'pass': False}
    ok = bool(s1.get('pass') and s2.get('pass'))
    if ok:
        cross_pass += 1
    tot_ms = row.get('ms', 0) + s1.get('modelMs', 0) + s2.get('modelMs', 0)
    tot_calls = 1 + s1.get('sliverCalls', 0) + s2.get('sliverCalls', 0)
    rec = {'mode': 'cross', 'id': row['id'], 'pass': ok, 's1_pass': s1.get('pass'), 's2_pass': s2.get('pass'),
           'carry': carry, 'modelMs': tot_ms, 'sliverCalls': tot_calls, 'router': pr, 's1': s1, 's2': s2}
    with open(out_jsonl, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    print(f"  [Suite C | {row['id']}] pass={ok} (s1={s1.get('pass')} carry={carry!r} -> s2={s2.get('pass')}) | {tot_calls} calls in {tot_ms:.1f} ms")
print(f"  [Suite C TOTAL] {cross_pass} / {len(router_rows)}")
PYEOF
