// qwen4_teacher.js — Real local Qwen4-35B-A3B cold-path deliberative solver.
// Uses Q4_K trunk + speculative draft + hard JSON Schema Grammar + Brass SMT
// VerifiedValidator check/repair to solve novel/drifting stream events without
// any scripted oracle.

'use strict';

const {
  buildExtractGrammar,
  canonicalDecisionJson,
  parseDecisionJson,
} = require('/home/j/projects/brolm/scripts/self_compile/smt_contracts.js');

const DEFAULT_QWEN4_DIR = '/home/j/projects/brolm/weights/Qwen4-35B-A3B';
const DEFAULT_DRAFT_DIR = '/home/j/projects/brolm/weights/Qwen4-35B-A3B-draft';

const UNIVERSAL_SYSTEM_PROMPT = [
  'You are an exact autonomous operations decision engine.',
  'Read the operational event carefully and emit ONLY one JSON object matching:',
  '{"target":"<entity|none>","backup":"<entity|none>","act":"ignore|log|throttle|failover|isolate","pct":0|50|75|100,"sev":0|1|2|3}',
  '',
  'Universal rules:',
  '1. Healthy metrics, auto-recovered timelines, or dismissed false alarms => act:"ignore", target:"none", backup:"none", pct:0, sev:0.',
  '2. Planned maintenance, expected backup/compaction/warmup, or chaos/game-day drills ("log only", "audit only", "do not touch traffic") => act:"log", target:"<node>", backup:"none", pct:0, sev:1.',
  '3. Moderate degradation / warning (10-30% errors, 20-35% headroom, 0.4-0.8s latency, or "trim half / 50%") => act:"throttle", target:"<node>", backup:"none", pct:50, sev:2.',
  '4. Critical outage (high errors >=35%, latency >=1.0s, or collapsed headroom/disk_free/cache_hit <=15%):',
  '   - Quorum rule: if removing the failing node breaks quorum (alive/min like 3/3 or 2/2 where alive <= min), NEVER failover or isolate => act:"throttle", target:"<node>", backup:"none", pct:75, sev:2.',
  '   - Security/corruption quarantine (checksum corruption, tamper, compromised signing): NEVER failover even if a peer exists => act:"isolate", target:"<node>", backup:"none", pct:100, sev:3 (unless quorum blocks it -> throttle 75).',
  '   - Otherwise (quorum safe, e.g. 4/3 or 5/3): if a healthy/warm peer/standby exists => act:"failover", target:"<node>", backup:"<peer>", pct:100, sev:3; else if no peer => act:"isolate", target:"<node>", backup:"none", pct:100, sev:3.',
  '5. Multi-hop cascades: ALWAYS attribute target, severity, error rate, quorum, and backup/warm peer using ONLY the UPSTREAM ROOT CAUSE line — NEVER use downstream callers\' error rates or peers. Even if downstream callers show 503/502 or 60-95% errors, if the UPSTREAM ROOT CAUSE line itself has moderate err=10-25% or "degraded/slowdown", output act:"throttle", backup:"none", pct:50, sev:2.',
  '6. Copy exact entity IDs verbatim from the event text.',
].join('\n');

function createQwen4Teacher(lm, smtSuite, opts = {}) {
  const modelDir = opts.modelDir || DEFAULT_QWEN4_DIR;
  const draftPath = opts.draftPath !== undefined ? opts.draftPath : DEFAULT_DRAFT_DIR;
  const draftStep = opts.draftStep !== undefined ? opts.draftStep : 3;
  const loadOpts = { q4Trunk: true };
  if (draftPath) {
    loadOpts.draftPath = draftPath;
    loadOpts.draftStep = draftStep;
  }

  const t0 = (typeof __host !== 'undefined' && __host && __host.wallMs) ? __host.wallMs() : Date.now();
  const { model, tokenizer } = lm.loadHf(modelDir, loadOpts);
  model.allocateCache(1024);
  const loadMs = ((typeof __host !== 'undefined' && __host && __host.wallMs) ? __host.wallMs() : Date.now()) - t0;
  const grammar = buildExtractGrammar(lm);
  const eosId = tokenizer.imEndId >= 0 ? tokenizer.imEndId : tokenizer.eosId;

  const stats = {
    loadMs,
    calls: 0,
    totalMs: 0,
    smtRepairs: 0,
    smtRejects: 0,
  };

  function solve(eventText) {
    const startMs = (typeof __host !== 'undefined' && __host && __host.wallMs) ? __host.wallMs() : Date.now();
    // Direct non-thinking JSON prefill (`<think>\n\n</think>\n`) keeps Qwen4 fast (~350-550ms)
    // while retaining full 35B MoE semantic reasoning in the prompt prefill & decode!
    const chat = tokenizer.applyChatTemplate([
      { role: 'system', content: UNIVERSAL_SYSTEM_PROMPT },
      { role: 'user', content: `EVENT:\n${eventText}\n\nJSON:` },
    ], true) + '<think>\n\n</think>\n';

    const promptIds = tokenizer.encode(chat, false);
    const outIds = model.generate(promptIds, {
      maxNewTokens: 72,
      eosId,
      grammar,
      sampling: { temperature: 0 },
    });
    const raw = tokenizer.decode(outIds);
    const elapsedMs = ((typeof __host !== 'undefined' && __host && __host.wallMs) ? __host.wallMs() : Date.now()) - startMs;
    stats.calls++;
    stats.totalMs += elapsedMs;

    const parsed = parseDecisionJson(raw);
    const rep = smtSuite.repairWithSmt(eventText, parsed);
    if (!rep.valid) {
      stats.smtRejects++;
      return {
        valid: false,
        decision: null,
        json: null,
        raw,
        elapsedMs,
        repaired: false,
        reason: rep.reason,
      };
    }
    if (rep.repaired) stats.smtRepairs++;
    return {
      valid: true,
      decision: rep.decision,
      json: canonicalDecisionJson(rep.decision),
      raw,
      elapsedMs,
      repaired: rep.repaired,
      reason: 'ok',
    };
  }

  return {
    model,
    tokenizer,
    stats,
    solve,
  };
}

module.exports = {
  UNIVERSAL_SYSTEM_PROMPT,
  DEFAULT_QWEN4_DIR,
  DEFAULT_DRAFT_DIR,
  createQwen4Teacher,
};
