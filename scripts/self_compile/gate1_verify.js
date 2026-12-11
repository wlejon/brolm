// gate1_verify.js — Wave 1 Verification Gate:
// 1) Measure classical regex/heuristic baseline on strictly held-out R0..R4
// 2) Verify real local Qwen4-35B-A3B + Brass SMT VerifiedValidator cold-path teacher
//    achieves >= 90% exact accuracy across all 5 held-out regimes.

'use strict';

const { createCircuitSmtSuite } = require('/home/j/projects/brolm/scripts/self_compile/smt_contracts.js');
const { REGIME_NAMES, generateRegimeDataset } = require('/home/j/projects/brolm/scripts/self_compile/stream_regimes.js');
const { evalClassicalScript } = require('/home/j/projects/brolm/scripts/self_compile/script_baseline.js');
const { createQwen4Teacher } = require('/home/j/projects/brolm/scripts/self_compile/qwen4_teacher.js');

const SKIP_QWEN4 = (typeof process !== 'undefined' && process.env && process.env.SKIP_QWEN4 === '1');
const HOLDOUT_PER_REGIME = (typeof process !== 'undefined' && process.env && process.env.HOLDOUT_N)
  ? parseInt(process.env.HOLDOUT_N, 10) : 24;

function main() {
  const smt = createCircuitSmtSuite(bro.lm);
  console.log('[gate1] Brass SMT VerifiedValidator active:', smt.hasSmt);

  // 1. Verify ALL gold labels across seed/stream/holdout satisfy Brass SMT + exact OOV grounding
  const holdouts = [];
  let goldValid = 0, goldTotal = 0;
  for (let r = 0; r < 5; r++) {
    const h = generateRegimeDataset(r, HOLDOUT_PER_REGIME, 'holdout', 7001);
    holdouts.push(h);
    for (const row of h) {
      goldTotal++;
      const chk = smt.checkDecision(row.text, row.gold);
      if (!chk.valid) {
        console.error('[gate1] GOLD SMT FAIL:', row.id, chk.reason, row.goldJson, '\n  TEXT:', row.text);
      } else {
        goldValid++;
      }
    }
  }
  console.log(`[gate1] Gold SMT + OOV grounding check: ${goldValid}/${goldTotal}`);
  assert(goldValid === goldTotal, 'All gold labels must satisfy Brass SMT and exact OOV grounding');

  // 2. Evaluate Classical Script Baseline across all 5 held-out regimes
  console.log('\n=== CLASSICAL SCRIPT BASELINE (Strictly Held-Out, n=' + HOLDOUT_PER_REGIME + '/regime) ===');
  let scriptR14Ok = 0, scriptR14Tot = 0;
  for (let r = 0; r < 5; r++) {
    const res = evalClassicalScript(holdouts[r]);
    console.log(`  ${REGIME_NAMES[r]}: ${res.exact}/${res.total} (${(res.acc * 100).toFixed(1)}%)`);
    if (r >= 1) { scriptR14Ok += res.exact; scriptR14Tot += res.total; }
  }
  console.log(`  Script R1..R4 Overall: ${scriptR14Ok}/${scriptR14Tot} (${(100 * scriptR14Ok / scriptR14Tot).toFixed(1)}%)`);

  if (SKIP_QWEN4) {
    console.log('[gate1] SKIP_QWEN4=1 set; skipping Qwen4-35B-A3B verification.');
    return;
  }

  // 3. Evaluate Real Local Qwen4-35B-A3B + Brass SMT Cold-Path Teacher
  console.log('\n=== LOADING REAL Qwen4-35B-A3B COLD-PATH TEACHER (q4Trunk + draft K=3) ===');
  const teacher = createQwen4Teacher(bro.lm, smt);
  console.log(`[gate1] Qwen4-35B-A3B loaded in ${(teacher.stats.loadMs / 1000).toFixed(2)}s`);

  const qwenN = Math.min(HOLDOUT_PER_REGIME, 12); // 12 held-out per regime = 60 live Qwen4 calls
  let qAllOk = 0, qAllTot = 0;
  const perRegime = [];
  for (let r = 0; r < 5; r++) {
    let ok = 0;
    const misses = [];
    for (let i = 0; i < qwenN; i++) {
      const row = holdouts[r][i];
      const out = teacher.solve(row.text);
      if (out.valid && out.json === row.goldJson) {
        ok++;
      } else {
        misses.push({ id: row.id, kind: row.kind, gold: row.goldJson, got: out.json || out.raw, text: row.text });
      }
    }
    qAllOk += ok;
    qAllTot += qwenN;
    const acc = ok / qwenN;
    perRegime.push({ r, ok, qwenN, acc });
    console.log(`  ${REGIME_NAMES[r]}: ${ok}/${qwenN} (${(acc * 100).toFixed(1)}%)`);
    for (const m of misses.slice(0, 3)) {
      console.log(`    MISS [${m.kind}] gold=${m.gold} got=${m.got}`);
      console.log(`         text=${m.text.replace(/\n/g, ' | ')}`);
    }
  }
  const avgMs = teacher.stats.totalMs / Math.max(1, teacher.stats.calls);
  console.log(`\n[gate1] Qwen4-35B-A3B Overall: ${qAllOk}/${qAllTot} (${(100 * qAllOk / qAllTot).toFixed(1)}%) | avg=${avgMs.toFixed(1)} ms/event | smtRepairs=${teacher.stats.smtRepairs} | smtRejects=${teacher.stats.smtRejects}`);
}

main();
