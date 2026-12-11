// script_baseline.js — Competent classical regex/heuristic baseline (NOT a strawman).
// Written honestly for Regime 0 structured telemetry + standard ops keyword/regex rules,
// to establish the true ceiling of a fixed classical script on drifting Regimes 0..4.

'use strict';

const { canonicalDecisionJson } = require('/home/j/projects/brolm/scripts/self_compile/smt_contracts.js');

const ENTITY_RE = /\b[a-z]+-[a-z]+-\d+(?:-b)?\b/g;

function extractEntities(text) {
  const seen = [];
  const matches = String(text || '').match(ENTITY_RE) || [];
  for (const m of matches) {
    if (seen.indexOf(m) < 0) seen.push(m);
  }
  return seen;
}

function parseQuorumSafe(text) {
  const m = /(?:QUORUM|quorum|cluster|alive)[^\d]{0,14}(\d+)\s*(?:\/|of)\s*(\d+)/i.exec(text) ||
            /(\d+)\s*(?:\/|of)\s*(\d+)\s*(?:quorum|alive|up|healthy)/i.exec(text);
  if (!m) return true;
  const a = parseInt(m[1], 10), b = parseInt(m[2], 10);
  return (a - 1 >= b);
}

// Fixed classical heuristic/regex script designed for structured operational alerts
function runClassicalScript(eventText) {
  const text = String(eventText || '');
  const low = text.toLowerCase();
  const entities = extractEntities(text);

  // Extract primary node & peer via standard KV / positional rules
  const nodeMatch = /NODE:\s*([a-z0-9-]+)/i.exec(text) || /host=([a-z0-9-]+)/i.exec(text);
  const peerMatch = /(?:PEER|standby|warm)\s*[:=]\s*([a-z0-9-]+)/i.exec(text);
  const target = nodeMatch ? nodeMatch[1] : (entities[0] || 'none');
  let peer = peerMatch && peerMatch[1] !== 'none' ? peerMatch[1] : 'none';
  if (peer === 'none' && entities.length >= 2 && low.indexOf('none') < 0 && low.indexOf('no standby') < 0 && low.indexOf('no warm') < 0) {
    peer = entities[1];
  }
  if (peer === target) peer = 'none';

  // Maintenance / audit mode check (works cleanly on R0 structured MODE: maintenance_audit)
  if (/MODE:\s*maintenance_audit/i.test(text)) {
    return { act: 'log', target, backup: 'none', pct: 0, sev: 1 };
  }

  // Extract numeric error % and latency (ms)
  let errPct = -1;
  const errM = /(?:ERR_PCT|err)\s*[:=]\s*(\d+(?:\.\d+)?)/i.exec(text) || /(\d+(?:\.\d+)?)%\s*(?:err|fail|5xx|timeout)/i.exec(text);
  if (errM) errPct = parseFloat(errM[1]);

  let latMs = -1;
  const latM = /LAT_MS\s*[:=]\s*(\d+(?:\.\d+)?)/i.exec(text) || /(\d+(?:\.\d+)?)\s*ms\b/i.exec(text);
  if (latM) latMs = parseFloat(latM[1]);

  // Fallback percent scan if no explicit ERR_PCT (typical naive ops script behavior!)
  if (errPct < 0) {
    const anyPct = /(\d+(?:\.\d+)?)%/.exec(text);
    if (anyPct) errPct = parseFloat(anyPct[1]);
  }

  const quorumSafe = parseQuorumSafe(text);

  // Standard severity threshold ladder
  if (errPct >= 35 || latMs >= 1000 || /\b(outage|crash|deadlock|failover|fail over|timeout flood)\b/i.test(low)) {
    if (!quorumSafe) {
      return { act: 'throttle', target, backup: 'none', pct: 75, sev: 2 };
    }
    if (peer !== 'none') {
      return { act: 'failover', target, backup: peer, pct: 100, sev: 3 };
    }
    return { act: 'isolate', target, backup: 'none', pct: 100, sev: 3 };
  }

  if (errPct >= 10 || latMs >= 350 || /\b(degrad|sluggish|warning|throttle)\b/i.test(low)) {
    return { act: 'throttle', target, backup: 'none', pct: 50, sev: 2 };
  }

  return { act: 'ignore', target: 'none', backup: 'none', pct: 0, sev: 0 };
}

function evalClassicalScript(rows) {
  let exact = 0;
  const byKind = {};
  for (const r of rows) {
    const pred = runClassicalScript(r.text);
    const ok = canonicalDecisionJson(pred) === r.goldJson;
    if (ok) exact++;
    if (!byKind[r.kind]) byKind[r.kind] = { ok: 0, total: 0 };
    byKind[r.kind].total++;
    if (ok) byKind[r.kind].ok++;
  }
  return { exact, total: rows.length, acc: rows.length ? exact / rows.length : 0, byKind };
}

module.exports = {
  runClassicalScript,
  evalClassicalScript,
};
