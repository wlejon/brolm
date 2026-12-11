// build_r0_seed_corpus.js — Generates strictly Regime-0-ONLY seed training & validation
// JSONL files (using ONLY the disjoint `seed` entity pool) for our 3 base slivers:
//   - circuit_gate (2L)
//   - circuit_extract (6L+copy+next)
//   - circuit_critic (4L)
// Regimes 1..4 are NEVER touched here — they are learned purely online via
// Qwen4-35B-A3B + ReflexTrainer during live autonomous execution.

'use strict';

const fs = require('fs');
const path = require('path');
const { canonicalDecisionJson } = require('/home/j/projects/brolm/scripts/self_compile/smt_contracts.js');
const { generateRegimeDataset } = require('/home/j/projects/brolm/scripts/self_compile/stream_regimes.js');
const { formatGatePrompt, formatExtractPrompt, formatCriticPrompt, formatSpacedDecisionJson } = require('/home/j/projects/brolm/scripts/self_compile/prompts.js');

const OUT_DIR = '/home/j/projects/brolm/weights/self_compile/data';

function writeJsonl(filePath, rows) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const lines = rows.map(r => JSON.stringify({ prompt: r.prompt, json: r.json }));
  fs.writeFileSync(filePath, lines.join('\n') + '\n', 'utf-8');
}

function makeHardNegative(row, idx) {
  const g = row.gold;
  const mPeer = /PEER:\s*([a-z0-9-]+)/i.exec(row.text);
  const mNode = /NODE:\s*([a-z0-9-]+)/i.exec(row.text);
  const node = mNode ? mNode[1] : 'aurora-gw-01';
  const peer = (mPeer && mPeer[1] !== 'none') ? mPeer[1] : 'none';
  const v = idx % 4;

  if (g.act === 'ignore') {
    if (v === 0) return { target: node, backup: 'none', act: 'log', pct: 0, sev: 1 };
    if (v === 1) return { target: node, backup: 'none', act: 'throttle', pct: 50, sev: 2 };
    return { target: node, backup: peer !== 'none' ? peer : 'none', act: peer !== 'none' ? 'failover' : 'isolate', pct: 100, sev: 3 };
  }
  if (g.act === 'log') {
    if (v === 0) return { target: 'none', backup: 'none', act: 'ignore', pct: 0, sev: 0 };
    if (v === 1 && peer !== 'none') return { target: node, backup: peer, act: 'failover', pct: 100, sev: 3 };
    return { target: node, backup: 'none', act: 'throttle', pct: 50, sev: 2 };
  }
  if (g.act === 'throttle' && g.pct === 50) {
    if (v === 0) return { target: 'none', backup: 'none', act: 'ignore', pct: 0, sev: 0 };
    if (v === 1 && peer !== 'none') return { target: node, backup: peer, act: 'failover', pct: 100, sev: 3 };
    if (v === 2) return { target: node, backup: 'none', act: 'throttle', pct: 75, sev: 2 };
    return { target: node, backup: 'none', act: 'log', pct: 0, sev: 1 };
  }
  if (g.act === 'throttle' && g.pct === 75) {
    if (v === 0 && peer !== 'none') return { target: node, backup: peer, act: 'failover', pct: 100, sev: 3 };
    if (v === 1) return { target: node, backup: 'none', act: 'throttle', pct: 50, sev: 2 };
    return { target: node, backup: 'none', act: 'isolate', pct: 100, sev: 3 };
  }
  if (g.act === 'failover') {
    if (v === 0) return { target: g.target, backup: 'none', act: 'isolate', pct: 100, sev: 3 };
    if (v === 1) return { target: g.target, backup: 'none', act: 'throttle', pct: 75, sev: 2 };
    if (v === 2) return { target: g.target, backup: 'none', act: 'log', pct: 0, sev: 1 };
    return { target: 'none', backup: 'none', act: 'ignore', pct: 0, sev: 0 };
  }
  // isolate
  if (v === 0) return { target: g.target, backup: 'none', act: 'throttle', pct: 75, sev: 2 };
  if (v === 1) return { target: g.target, backup: 'none', act: 'log', pct: 0, sev: 1 };
  return { target: 'none', backup: 'none', act: 'ignore', pct: 0, sev: 0 };
}

function buildSplit(count, seed) {
  const r0 = generateRegimeDataset(0, count, 'seed', seed);
  const gate = [], extract = [], critic = [];
  for (let i = 0; i < r0.length; i++) {
    const row = r0[i];
    gate.push({ prompt: formatGatePrompt(row.text), json: row.gateGold });
    extract.push({ prompt: formatExtractPrompt(row.text), json: formatSpacedDecisionJson(row.gold) });
    critic.push({ prompt: formatCriticPrompt(row.text, row.goldJson), json: '{"ok":true}' });
    const neg = canonicalDecisionJson(makeHardNegative(row, i));
    if (neg !== row.goldJson) {
      critic.push({ prompt: formatCriticPrompt(row.text, neg), json: '{"ok":false}' });
    }
  }
  return { gate, extract, critic };
}

function main() {
  const tr = buildSplit(640, 1001);
  const va = buildSplit(72, 2002);

  writeJsonl(path.join(OUT_DIR, 'circuit_gate_train.jsonl'), tr.gate);
  writeJsonl(path.join(OUT_DIR, 'circuit_gate_val.jsonl'), va.gate);
  writeJsonl(path.join(OUT_DIR, 'circuit_extract_train.jsonl'), tr.extract);
  writeJsonl(path.join(OUT_DIR, 'circuit_extract_val.jsonl'), va.extract);
  writeJsonl(path.join(OUT_DIR, 'circuit_critic_train.jsonl'), tr.critic);
  writeJsonl(path.join(OUT_DIR, 'circuit_critic_val.jsonl'), va.critic);

  console.log(`[build_r0_seed_corpus] Wrote Regime-0-only seed JSONL to ${OUT_DIR}:`);
  console.log(`  gate:    train=${tr.gate.length} val=${va.gate.length}`);
  console.log(`  extract: train=${tr.extract.length} val=${va.extract.length}`);
  console.log(`  critic:  train=${tr.critic.length} val=${va.critic.length}`);
}

main();
