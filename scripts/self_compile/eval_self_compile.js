// eval_self_compile.js — Full Autonomous Sequential Self-Compilation Proof:
// Streams R0 -> R1 -> R2 -> R3 -> R4 with ZERO human input and ZERO scripted oracle
// (real local Qwen4-35B-A3B on the cold path + Brass SMT VerifiedValidator + live
// GPU ReflexTrainer hot-swapping). Evaluates strictly held-out unseen OOV & phrasing
// test sets across ALL 5 regimes at t=0 and after EVERY regime wave to measure:
//   - Fast-path accuracy jump per newly compiled regime
//   - Retention across ALL previously compiled regimes (zero catastrophic forgetting)
//   - Escalation drop & wall-clock latency speedup vs Qwen4-35B-A3B
//   - Silent fast-path error rate
//   - Head-to-head comparison against the classical regex/heuristic script baseline

'use strict';

const fs = require('fs');
const { createCircuitSmtSuite } = require('/home/j/projects/brolm/scripts/self_compile/smt_contracts.js');
const { REGIME_NAMES, generateRegimeDataset } = require('/home/j/projects/brolm/scripts/self_compile/stream_regimes.js');
const { evalClassicalScript } = require('/home/j/projects/brolm/scripts/self_compile/script_baseline.js');
const { createQwen4Teacher } = require('/home/j/projects/brolm/scripts/self_compile/qwen4_teacher.js');
const { createSelfCompilingCircuit } = require('/home/j/projects/brolm/scripts/self_compile/circuit_engine.js');

function readCfg() {
  const raw = (typeof process !== 'undefined' && process.env && process.env.BRO_SELF_COMPILE_CFG)
    ? process.env.BRO_SELF_COMPILE_CFG : '';
  if (!raw) return {};
  try { return JSON.parse(raw); } catch (_) { return {}; }
}

function main() {
  const userCfg = readCfg();
  const mode = userCfg.mode || 'full'; // 'full' | 'frozen' | 'naive_no_replay' | 'no_critic_no_novelty'
  const holdoutN = userCfg.holdoutN || 24;
  const streamN = userCfg.streamN || 36; // 36 live stream events per regime wave (R1..R4)
  const outJsonPath = userCfg.outJson || '/tmp/self_compile_report.json';
  const teacherCachePath = userCfg.teacherCache || '/tmp/self_compile_qwen4_cache.json';

  const smt = createCircuitSmtSuite(bro.lm);

  // Build strictly disjoint holdout sets (never seen during seed or live stream!)
  const holdouts = [];
  for (let r = 0; r < 5; r++) {
    holdouts.push(generateRegimeDataset(r, holdoutN, 'holdout', 7001));
  }

  // Build live incoming stream waves (disjoint `stream` entity pool & phrasings)
  const streams = [];
  for (let r = 0; r < 5; r++) {
    streams.push(generateRegimeDataset(r, r === 0 ? 18 : streamN, 'stream', 3003));
  }

  console.log(`\n================ SELF-COMPILING NEURAL CIRCUIT (${mode}) ================`);
  const scriptScores = [];
  console.log('--- Classical Script Baseline (Strictly Held-Out) ---');
  for (let r = 0; r < 5; r++) {
    const s = evalClassicalScript(holdouts[r]);
    scriptScores.push(s.acc);
    console.log(`  ${REGIME_NAMES[r]}: ${s.exact}/${s.total} (${(s.acc * 100).toFixed(1)}%)`);
  }

  // Real Qwen4-35B-A3B teacher (with optional disk cache of real Qwen4 responses for fast ablation replays)
  let qwenCache = {};
  if (userCfg.useTeacherCache && fs.existsSync(teacherCachePath)) {
    qwenCache = JSON.parse(fs.readFileSync(teacherCachePath, 'utf-8'));
    console.log(`[eval] Loaded ${Object.keys(qwenCache).length} real cached Qwen4-35B-A3B cold-path solutions from ${teacherCachePath}`);
  }

  let liveTeacher = null;
  function ensureLiveTeacher() {
    if (!liveTeacher) {
      console.log('[eval] Loading real local Qwen4-35B-A3B cold-path teacher...');
      liveTeacher = createQwen4Teacher(bro.lm, smt);
      console.log(`[eval] Qwen4-35B-A3B loaded in ${(liveTeacher.stats.loadMs / 1000).toFixed(2)}s`);
    }
    return liveTeacher;
  }

  const teacherProxy = {
    stats: { calls: 0, cacheHits: 0, liveCalls: 0, totalMs: 0, goldMatches: 0 },
    solve(eventText, meta) {
      this.stats.calls++;
      if (userCfg.useTeacherCache && qwenCache[eventText]) {
        this.stats.cacheHits++;
        const cached = qwenCache[eventText];
        this.stats.totalMs += cached.elapsedMs;
        if (meta && meta.goldJson && cached.json === meta.goldJson) this.stats.goldMatches++;
        return cached;
      }
      const lt = ensureLiveTeacher();
      const res = lt.solve(eventText);
      this.stats.liveCalls++;
      this.stats.totalMs += res.elapsedMs;
      if (meta && meta.goldJson && res.json === meta.goldJson) this.stats.goldMatches++;
      qwenCache[eventText] = {
        valid: res.valid,
        decision: res.decision,
        json: res.json,
        elapsedMs: res.elapsedMs,
        repaired: res.repaired,
        reason: res.reason,
      };
      return res;
    },
  };

  // Configure ablation mode cleanly
  const circuitOpts = Object.assign({
    enableCompile: mode !== 'frozen',
    useOovAug: mode !== 'no_aug',
    useCritic: mode !== 'no_critic_no_novelty',
    useNoveltyGate: mode !== 'no_critic_no_novelty',
    spawnTrigger: userCfg.spawnTrigger || 28,
    refineTrigger: userCfg.refineTrigger || 28,
    extractSteps: userCfg.extractSteps || 130,
    gateSteps: userCfg.gateSteps || 44,
    criticSteps: userCfg.criticSteps || 76,
    onCompile(rep) {
      console.log(
        `  >>> [GPU ${rep.kind.toUpperCase()} S${rep.specialistId} v${rep.version}] ` +
        `compileMs=${rep.compileMs.toFixed(0)}ms trainN=${rep.trainCount} specialists=${rep.totalSpecialists} ` +
        `extLoss=${rep.losses.extract.firstLoss.toFixed(3)}->${rep.losses.extract.lastLoss.toFixed(3)} ` +
        `critLoss=${rep.losses.critic.firstLoss.toFixed(3)}->${rep.losses.critic.lastLoss.toFixed(3)}`
      );
    },
  }, userCfg.circuitOpts || {});

  const circuit = createSelfCompilingCircuit(bro.lm, smt, teacherProxy, circuitOpts);

  function evaluateAllHoldouts(stageLabel) {
    console.log(`\n--- Held-Out Fast-Path Matrix @ ${stageLabel} (v=${circuit.stats.version}, specialists=${circuit.specialists.length}) ---`);
    const rowScores = [];
    for (let r = 0; r < 5; r++) {
      const e = circuit.evalFastOnly(holdouts[r]);
      rowScores.push(e);
      console.log(
        `  R${r}: exact=${String(e.exact).padStart(2)}/${e.total} (${(e.acc * 100).toFixed(1).padStart(5)}%) | ` +
        `fastAccpt=${(e.fastAcceptRate * 100).toFixed(0).padStart(3)}% | ` +
        `silentErr=${e.silentErrors} (${(e.silentErrorRate * 100).toFixed(1)}%) | ` +
        `avgMs=${e.avgMs.toFixed(1)}ms | route=${JSON.stringify(e.routedCounts)}`
      );
    }
    return rowScores;
  }

  const timeline = [];
  timeline.push({ stage: 't0_seed_r0', matrix: evaluateAllHoldouts('t=0 (Seed R0 Only)') });

  // Stream sequentially through R0 -> R1 -> R2 -> R3 -> R4!
  const waveSummaries = [];
  for (let r = 0; r < 5; r++) {
    console.log(`\n=== STREAMING WAVE R${r}: ${REGIME_NAMES[r]} (${streams[r].length} live events) ===`);
    let wFast = 0, wEsc = 0, wRight = 0, wSilentErr = 0;
    let firstHalfEsc = 0, secondHalfEsc = 0;
    let sumMsFirst = 0, sumMsSecond = 0;
    const half = Math.floor(streams[r].length / 2);

    for (let i = 0; i < streams[r].length; i++) {
      const ev = streams[r][i];
      const res = circuit.processEvent(ev.text, { regime: r, kind: ev.kind, goldJson: ev.goldJson });
      const ok = res.finalJson === ev.goldJson;
      if (ok) wRight++;
      if (res.path === 'fast_reflex') {
        wFast++;
        if (!ok) wSilentErr++;
      } else {
        wEsc++;
      }
      if (i < half) {
        if (res.path !== 'fast_reflex') firstHalfEsc++;
        sumMsFirst += res.totalMs;
      } else {
        if (res.path !== 'fast_reflex') secondHalfEsc++;
        sumMsSecond += res.totalMs;
      }
    }

    // Flush any remaining verified items at end of wave
    if (circuitOpts.enableCompile) {
      circuit.flushPending(10);
    }

    const waveSum = {
      regime: r,
      total: streams[r].length,
      endToEndAcc: wRight / streams[r].length,
      fastCount: wFast,
      escCount: wEsc,
      silentErrCount: wSilentErr,
      firstHalfEscRate: firstHalfEsc / Math.max(1, half),
      secondHalfEscRate: secondHalfEsc / Math.max(1, streams[r].length - half),
      avgMsFirstHalf: sumMsFirst / Math.max(1, half),
      avgMsSecondHalf: sumMsSecond / Math.max(1, streams[r].length - half),
    };
    waveSummaries.push(waveSum);
    console.log(
      `  [Wave R${r} Summary] E2E=${wRight}/${streams[r].length} (${(waveSum.endToEndAcc * 100).toFixed(1)}%) | ` +
      `silentErr=${wSilentErr} | esc: 1stHalf=${(waveSum.firstHalfEscRate * 100).toFixed(0)}% -> 2ndHalf=${(waveSum.secondHalfEscRate * 100).toFixed(0)}% | ` +
      `lat: ${waveSum.avgMsFirstHalf.toFixed(0)}ms -> ${waveSum.avgMsSecondHalf.toFixed(0)}ms`
    );

    if (r >= 1) {
      timeline.push({ stage: `after_R${r}`, matrix: evaluateAllHoldouts(`After Compiling R${r}`) });
    }
  }

  // Save real Qwen4 teacher cache for fast reproducible ablations
  if (teacherProxy.stats.liveCalls > 0) {
    fs.writeFileSync(teacherCachePath, JSON.stringify(qwenCache, null, 2), 'utf-8');
    console.log(`\n[eval] Saved ${Object.keys(qwenCache).length} real Qwen4-35B-A3B cold-path records to ${teacherCachePath}`);
  }

  // Final verdict summary

  const finalMatrix = timeline[timeline.length - 1].matrix;
  const avgAll5 = finalMatrix.reduce((a, b) => a + b.acc, 0) / 5;
  const avgR14 = finalMatrix.slice(1).reduce((a, b) => a + b.acc, 0) / 4;
  const avgScriptR14 = scriptScores.slice(1).reduce((a, b) => a + b, 0) / 4;
  const avgFastMs = finalMatrix.reduce((a, b) => a + b.avgMs, 0) / 5;
  const avgColdMs = teacherProxy.stats.calls > 0 ? (teacherProxy.stats.totalMs / teacherProxy.stats.calls) : 1040;

  console.log('\n================ FINAL VERDICT ================');
  console.log(`  Mode:                    ${mode}`);
  console.log(`  Classical Script R1..R4: ${(avgScriptR14 * 100).toFixed(1)}%`);
  console.log(`  Circuit Fast-Path R0..4: ${(avgAll5 * 100).toFixed(1)}%  (R1..R4: ${(avgR14 * 100).toFixed(1)}%, +${((avgR14 - avgScriptR14) * 100).toFixed(1)} pp vs script)`);
  console.log(`  Fast-Path Latency:       ${avgFastMs.toFixed(1)} ms vs Cold Qwen4 ${avgColdMs.toFixed(1)} ms (${(avgColdMs / Math.max(0.1, avgFastMs)).toFixed(1)}x speedup)`);
  console.log(`  Specialists / Compiles:  ${circuit.specialists.length} / ${circuit.stats.compilePulses}`);
  console.log(`  Specialists Info:        ${JSON.stringify(circuit.getSpecialistsInfo())}`);
  console.log(`  Escalation Breakdown:    ${JSON.stringify(circuit.stats.escalateReasons)}`);
  console.log(`  Teacher Calls / GoldOk:  ${teacherProxy.stats.calls} (live=${teacherProxy.stats.liveCalls}, cache=${teacherProxy.stats.cacheHits}, goldMatch=${teacherProxy.stats.goldMatches})`);

  if (typeof __host !== 'undefined' && __host && typeof __host.memory === 'function') {
    console.log('  Host Memory Telemetry:  ', JSON.stringify(__host.memory()));
  }

  const report = {
    mode,
    scriptScores,
    circuitStats: circuit.stats,
    teacherStats: teacherProxy.stats,
    smtStats: smt.stats,
    waveSummaries,
    timeline,
    summary: {
      avgAll5,
      avgR14,
      avgScriptR14,
      avgFastMs,
      avgColdMs,
      speedup: avgColdMs / Math.max(0.1, avgFastMs),
    },
  };
  fs.writeFileSync(outJsonPath, JSON.stringify(report, null, 2), 'utf-8');
  console.log(`[eval] Wrote JSON report to ${outJsonPath}`);
}

main();
