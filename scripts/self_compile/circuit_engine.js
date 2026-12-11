// circuit_engine.js — Autonomous Self-Spawning & Self-Compiling Neural JIT Circuit.
//
// Starts with ONE seed specialist S0 (trained only on Regime 0 structured telemetry).
// As the live stream drifts into unseen semantic regimes (free-form prose/negations,
// inverted-polarity/mixed-unit metrics, multi-hop shuffled causal cascades, security
// quarantine & temporal contradictions), the circuit:
//   1. Routes incoming events via unsupervised structural similarity (`< 0.05 ms`).
//   2. Executes the matched specialist's 3-sliver fast path (~12-16 ms, zero 35B LLM):
//        Gate (2L) -> Extract (6L+copy+next + Grammar + Brass SMT) -> Critic (6L)
//   3. Escalates unseen structural regimes, SMT/OOV violations, gate/extract conflicts,
//      critic rejections, and low-margin decisions to REAL Qwen4-35B-A3B on the cold path.
//   4. Autonomously forks (spawns) a new specialist ReflexModel triple S_k on GPU via
//      `bro.lm.loadReflexTrainer` + self-supervised all-identifier OOV randomization
//      (~10-20s on GPU) — achieving O(1) inference latency and 0.0% catastrophic forgetting.

'use strict';

const fs = require('fs');
const {
  buildGateGrammar,
  buildExtractGrammar,
  buildCriticGrammar,
  canonicalDecisionJson,
  parseDecisionJson,
} = require('/home/j/projects/brolm/scripts/self_compile/smt_contracts.js');
const {
  formatGatePrompt,
  formatExtractPrompt,
  formatCriticPrompt,
  formatSpacedDecisionJson,
} = require('/home/j/projects/brolm/scripts/self_compile/prompts.js');

const IGNORE_JSON = canonicalDecisionJson({ target: 'none', backup: 'none', act: 'ignore', pct: 0, sev: 0 });
const ENTITY_TOKEN_RE = /\b[a-z]+-[a-z]+-\d+(?:-b)?\b/g;

// Disjoint multi-subword synthetic identifier words for self-supervised OOV
// entity-slot randomization (never overlaps seed, stream, or holdout pools!).
const SYNTH_PREFIX = [
  'onyx', 'opal', 'topaz', 'zircon', 'beryl', 'jade', 'pearl', 'agate',
  'amethyst', 'citrine', 'peridot', 'malachite', 'tourmaline', 'sardonyx', 'corundum', 'spinel',
  'prism', 'zenith', 'nadir', 'apogee', 'perigee', 'equinox', 'umbra', 'penumbra',
  'caribou', 'narwhal', 'marmot', 'ocelot', 'meerkat', 'ibex', 'oryx', 'kudu',
];
const SYNTH_ROLE = [
  'bus', 'mux', 'ctl', 'srv', 'pod', 'hub', 'net', 'io',
  'router', 'broker', 'worker', 'daemon', 'filter', 'parser', 'runner', 'writer',
  'allocator', 'scheduler', 'forwarder', 'collector', 'balancer', 'ingestor',
];

function wallMs() {
  return (typeof __host !== 'undefined' && __host && typeof __host.wallMs === 'function')
    ? __host.wallMs()
    : Date.now();
}

// Strip entity IDs and raw numbers to obtain pure structural vocabulary tokens.
function extractStructuralWords(text) {
  const cleaned = String(text || '')
    .replace(ENTITY_TOKEN_RE, ' ')
    .replace(/\b\d+(?:\.\d+)?(?:ms|s|%)?\b/g, ' ')
    .toLowerCase();
  return cleaned.match(/[a-z_]{3,}/g) || [];
}

// TF-IDF weighted cosine similarity across all compiled specialists so shared
// common words ("not", "standby", "alive") are automatically downweighted while
// distinctive regime structure ("quarantine", "timeline", "cache_hit", "cascade")
// gets crisp unsupervised separation!
function buildWordCounts(texts) {
  const counts = Object.create(null);
  for (const t of texts) {
    const seen = new Set(extractStructuralWords(t));
    for (const w of seen) counts[w] = (counts[w] || 0) + 1;
  }
  const n = Math.max(1, texts.length);
  const tf = Object.create(null);
  for (const w of Object.keys(counts)) tf[w] = counts[w] / n;
  return tf;
}

function rebuildTfIdfSignatures(specialists) {
  const M = specialists.length;
  const df = Object.create(null);
  for (const sp of specialists) {
    for (const w of Object.keys(sp.tf)) {
      if (sp.tf[w] >= 0.08) df[w] = (df[w] || 0) + 1;
    }
  }
  for (const sp of specialists) {
    const vec = Object.create(null);
    let norm2 = 0;
    for (const w of Object.keys(sp.tf)) {
      const idf = M <= 1 ? 1.0 : (1.0 + Math.log((M + 1.0) / ((df[w] || 1) + 0.5)));
      const val = sp.tf[w] * idf;
      vec[w] = val;
      norm2 += val * val;
    }
    sp.signature = { vec, norm: Math.sqrt(Math.max(1e-12, norm2)), idf: df, M };
  }
}

function cosineSimEventToSpecialist(words, sp) {
  if (!words.length || !sp || !sp.signature) return 0;
  const sig = sp.signature;
  const uniq = new Set(words);
  let dot = 0;
  let qNorm2 = 0;
  for (const w of uniq) {
    const idf = sig.M <= 1 ? 1.0 : (1.0 + Math.log((sig.M + 1.0) / ((sig.idf[w] || 0) + 0.5)));
    qNorm2 += idf * idf;
    const v = sig.vec[w];
    if (v) dot += v * idf;
  }
  return dot / (Math.sqrt(Math.max(1e-12, qNorm2)) * sig.norm);
}

function makeCriticContrastiveNeg(goldObj, eventText, salt) {
  const g = goldObj;
  const entities = String(eventText || '').match(ENTITY_TOKEN_RE) || [];
  const firstEnt = entities[0] || 'node-01';
  const secondEnt = entities.find(e => e !== firstEnt) || 'none';
  if (g.act === 'ignore') {
    return canonicalDecisionJson({ target: firstEnt, backup: 'none', act: 'log', pct: 0, sev: 1 });
  }
  if (g.act === 'log') {
    return canonicalDecisionJson(salt & 1
      ? { target: 'none', backup: 'none', act: 'ignore', pct: 0, sev: 0 }
      : { target: g.target, backup: 'none', act: 'throttle', pct: 50, sev: 2 });
  }
  if (g.act === 'throttle') {
    if (g.pct === 50) {
      return canonicalDecisionJson(salt & 1
        ? { target: g.target, backup: 'none', act: 'throttle', pct: 75, sev: 2 }
        : { target: 'none', backup: 'none', act: 'ignore', pct: 0, sev: 0 });
    }
    return canonicalDecisionJson(secondEnt !== 'none' && secondEnt !== g.target
      ? { target: g.target, backup: secondEnt, act: 'failover', pct: 100, sev: 3 }
      : { target: g.target, backup: 'none', act: 'isolate', pct: 100, sev: 3 });
  }
  if (g.act === 'failover') {
    return canonicalDecisionJson(salt & 1
      ? { target: g.target, backup: 'none', act: 'isolate', pct: 100, sev: 3 }
      : { target: g.target, backup: 'none', act: 'throttle', pct: 75, sev: 2 });
  }
  return canonicalDecisionJson(salt & 1
    ? { target: g.target, backup: 'none', act: 'throttle', pct: 75, sev: 2 }
    : { target: 'none', backup: 'none', act: 'ignore', pct: 0, sev: 0 });
}

// Self-supervised all-identifier OOV randomization: symmetrically replaces EVERY
// identifier token (target, backup, AND decoys/victims) with fresh multi-subword
// synthetic OOV IDs, forcing pure relational & causal pointer-copy learning.
function augmentAllIdentifiers(item, salt) {
  const o = parseDecisionJson(item.goldJson);
  if (!o) return item;
  let text = item.eventText;
  const o2 = Object.assign({}, o);
  const found = [];
  const matches = text.match(ENTITY_TOKEN_RE) || [];
  for (const m of matches) {
    if (found.indexOf(m) < 0) found.push(m);
  }
  found.sort((a, b) => b.length - a.length);
  const map = new Map();
  for (let idx = 0; idx < found.length; idx++) {
    const p = SYNTH_PREFIX[(salt * 7 + idx * 5 + 3) % SYNTH_PREFIX.length];
    const r = SYNTH_ROLE[(salt * 11 + idx * 7 + 5) % SYNTH_ROLE.length];
    const num = String(1 + ((salt * 17 + idx * 3) % 28)).padStart(2, '0');
    map.set(found[idx], `${p}-${r}-${num}`);
  }
  for (const [orig, rep] of map.entries()) {
    text = text.split(orig).join(rep);
  }
  if (o.target !== 'none' && map.has(o.target)) o2.target = map.get(o.target);
  if (o.backup !== 'none' && map.has(o.backup)) o2.backup = map.get(o.backup);
  const newJson = canonicalDecisionJson(o2);
  return {
    eventText: text,
    goldJson: newJson,
    gateJson: item.gateJson,
    fastJson: null,
    negJson: makeCriticContrastiveNeg(o2, text, salt),
    fastWasRight: item.fastWasRight,
  };
}

function createSelfCompilingCircuit(lm, smtSuite, teacher, opts = {}) {
  const cfg = Object.assign({
    weightsDir: '/home/j/projects/brolm/weights/self_compile',
    seedDataDir: '/home/j/projects/brolm/weights/self_compile/data',
    // Architecture mode: 'spawning' (default) | 'monolithic' | 'frozen'
    architecture: 'spawning',
    // Calibrated routing & epistemic gate thresholds
    routeSimThreshold: 0.30,
    gateMargin: 1.8,
    extractMargin: 1.2,
    criticMargin: 0.4,
    useCritic: true,
    useNoveltyGate: true,
    useOovAug: true,
    enableCompile: true,
    // Specialist compilation schedule (~10-20s on Vulkan GPU)
    spawnTrigger: 28,
    refineTrigger: 28,
    gateSteps: 44,
    extractSteps: 130,
    criticSteps: 96,
    lrGate: 2.6e-4,
    lrExtract: 3.0e-4,
    lrCritic: 2.8e-4,
    weightDecay: 0.01,
    batchSize: 16,
    onEvent: null,
    onCompile: null,
  }, opts);

  const seedGateDir = `${cfg.weightsDir}/circuit_gate`;
  const seedExtractDir = `${cfg.weightsDir}/circuit_extract`;
  const seedCriticDir = `${cfg.weightsDir}/circuit_critic`;

  // Load initial Regime-0 seed specialist S0
  const s0Gate = lm.loadReflex(seedGateDir);
  const s0Ext = lm.loadReflex(seedExtractDir);
  const s0Crit = lm.loadReflex(seedCriticDir);
  const tok = s0Ext.tokenizer;

  s0Gate.model.setCacheSlots(4);
  s0Ext.model.setCacheSlots(6);
  s0Crit.model.setCacheSlots(4);

  const gGate = buildGateGrammar(lm);
  const gExtract = buildExtractGrammar(lm);
  const gCritic = buildCriticGrammar(lm);

  // Build S0 unsupervised structural signature from Regime-0 seed training texts ONLY
  const s0Texts = [];
  const s0Records = [];
  const extPath = `${cfg.seedDataDir}/circuit_extract_train.jsonl`;
  if (fs.existsSync(extPath)) {
    const lines = fs.readFileSync(extPath, 'utf-8').split('\n').filter(Boolean);
    for (let i = 0; i < lines.length; i++) {
      const row = JSON.parse(lines[i]);
      const ev = row.prompt.replace(/^TASK: extract\nEVENT:\n\s*/, '').replace(/\nJSON:\n$/, '');
      s0Texts.push(ev);
      if (i % 4 === 0 && s0Records.length < 120) {
        const obj = parseDecisionJson(row.json);
        if (obj) {
          s0Records.push({
            eventText: ev,
            goldJson: canonicalDecisionJson(obj),
            gateJson: obj.act === 'ignore' ? '{"route":"ignore"}' : '{"route":"process"}',
            fastJson: null,
            negJson: makeCriticContrastiveNeg(obj, ev, i),
          });
        }
      }
    }
  }

  const specialists = [{
    id: 0,
    label: 'S0',
    tf: buildWordCounts(s0Texts),
    signature: null,
    gateModel: s0Gate.model,
    extractModel: s0Ext.model,
    criticModel: s0Crit.model,
    records: s0Records,
    pendingRefine: [],
    compileCount: 0,
    hits: 0,
  }];
  rebuildTfIdfSignatures(specialists);

  // Unassigned novel-regime buffer (items whose similarity to ALL specialists < routeSimThreshold)
  const novelBuffer = [];

  const stats = {
    totalEvents: 0,
    fastAccepted: 0,
    escalated: 0,
    escalateReasons: {
      novelty: 0,
      smt: 0,
      disagree: 0,
      critic: 0,
      margin: 0,
    },
    compilePulses: 0,
    specialistsSpawned: 1,
    totalFastMs: 0,
    totalColdMs: 0,
    totalCompileMs: 0,
    version: 0,
  };

  function routeEvent(eventText) {
    const words = extractStructuralWords(eventText);
    let best = specialists[0];
    let bestSim = -1;
    for (const sp of specialists) {
      const sim = cosineSimEventToSpecialist(words, sp);
      if (sim > bestSim) {
        bestSim = sim;
        best = sp;
      }
    }
    return { specialist: best, similarity: bestSim };
  }

  function runFastOnSpecialist(sp, eventText) {
    const t0 = wallMs();
    // Gear 1: Gate (2L, ~2ms)
    const gateIds = sp.gateModel.generate(tok.encode(formatGatePrompt(eventText)), {
      maxNewTokens: 12,
      grammar: gGate,
      sampling: { temperature: 0 },
    });
    const gateRaw = tok.decode(gateIds);
    const gateRoute = gateRaw.indexOf('"ignore"') >= 0 ? 'ignore' : 'process';
    const gateMinMargin = sp.gateModel.lastMinMargin;

    // Gear 2: Extract (6L+copy, ~8ms) + Brass SMT + exact OOV grounding
    let decision = null;
    let extractJson = null;
    let extractMinMargin = gateMinMargin;
    if (gateRoute === 'ignore' && gateMinMargin >= cfg.gateMargin + 2.5) {
      decision = { target: 'none', backup: 'none', act: 'ignore', pct: 0, sev: 0 };
      extractJson = IGNORE_JSON;
    } else {
      const extIds = sp.extractModel.generate(tok.encode(formatExtractPrompt(eventText)), {
        maxNewTokens: 64,
        grammar: gExtract,
        sampling: { temperature: 0 },
      });
      const extRaw = tok.decode(extIds);
      decision = parseDecisionJson(extRaw);
      extractJson = decision ? canonicalDecisionJson(decision) : extRaw;
      extractMinMargin = sp.extractModel.lastMinMargin;
    }

    const smtCheck = smtSuite.checkDecision(eventText, decision);

    // Gear 3: Critic (6L, ~4ms)
    let criticOk = true;
    let criticMargin = 10.0;
    if (cfg.useCritic && smtCheck.valid && extractJson) {
      const critIds = sp.criticModel.generate(tok.encode(formatCriticPrompt(eventText, extractJson)), {
        maxNewTokens: 8,
        grammar: gCritic,
        sampling: { temperature: 0 },
      });
      const critRaw = tok.decode(critIds);
      criticOk = critRaw.indexOf('true') >= 0;
      criticMargin = sp.criticModel.lastMinMargin;
    }

    return {
      specialistId: sp.id,
      gateRoute,
      gateMinMargin,
      decision,
      json: smtCheck.valid ? canonicalDecisionJson(decision) : extractJson,
      extractMinMargin,
      smtCheck,
      criticOk,
      criticMargin,
      elapsedMs: wallMs() - t0,
    };
  }

  // Compile a specialist fresh from R0 seed checkpoints on its verified records
  // (zero accumulated optimizer drift, zero forgetting of any other specialist!)
  function compileSpecialistWeights(records, spId, isMultiLine) {
    const t0 = wallMs();
    const gTr = lm.loadReflexTrainer(seedGateDir, { lr: cfg.lrGate, weightDecay: cfg.weightDecay }).trainer;
    const eTr = lm.loadReflexTrainer(seedExtractDir, { lr: cfg.lrExtract, weightDecay: cfg.weightDecay }).trainer;
    const cTr = cfg.useCritic
      ? lm.loadReflexTrainer(seedCriticDir, { lr: cfg.lrCritic, weightDecay: cfg.weightDecay }).trainer
      : null;

    const extSteps = isMultiLine ? Math.round(cfg.extractSteps * 1.25) : cfg.extractSteps;

    function trainLoop(trainer, steps, lrMax, makeExamples, allowAug) {
      let firstLoss = 0, lastLoss = 0;
      const warmup = Math.min(10, Math.max(2, Math.floor(steps * 0.08)));
      for (let s = 0; s < steps; s++) {
        const stepLr = s < warmup
          ? lrMax * (0.2 + 0.8 * ((s + 1) / warmup))
          : lrMax * (0.06 + 0.94 * 0.5 * (1.0 + Math.cos(Math.PI * (s - warmup) / Math.max(1, steps - 1 - warmup))));
        const batch = [];
        for (let k = 0; k < cfg.batchSize; k++) {
          let it = records[(s * 17 + k * 7) % records.length];
          if (allowAug && cfg.useOovAug && ((s + k) % 3) !== 0) {
            it = augmentAllIdentifiers(it, s * 41 + k * 13 + spId * 97 + stats.compilePulses * 31);
          }
          for (const ex of makeExamples(it, s * 29 + k)) batch.push(ex);
        }
        const m = trainer.trainStep(batch, { lr: stepLr });
        if (s === 0) firstLoss = m.loss;
        lastLoss = m.loss;
      }
      return { firstLoss, lastLoss };
    }

    const gateM = trainLoop(gTr, cfg.gateSteps, cfg.lrGate, (it) => [
      { prompt: formatGatePrompt(it.eventText), target: it.gateJson },
    ], false);
    const extM = trainLoop(eTr, extSteps, cfg.lrExtract, (it) => [
      { prompt: formatExtractPrompt(it.eventText), target: formatSpacedDecisionJson(parseDecisionJson(it.goldJson)) },
    ], true);
    const critM = cTr
      ? trainLoop(cTr, cfg.criticSteps, cfg.lrCritic, (it, salt) => {
          const out = [{ prompt: formatCriticPrompt(it.eventText, it.goldJson), target: '{"ok":true}' }];
          const neg = (it.fastJson && it.fastJson !== it.goldJson)
            ? it.fastJson
            : (it.negJson || makeCriticContrastiveNeg(parseDecisionJson(it.goldJson), it.eventText, salt));
          if (neg && neg !== it.goldJson) {
            out.push({ prompt: formatCriticPrompt(it.eventText, neg), target: '{"ok":false}' });
          }
          return out;
        }, true)
      : { firstLoss: 0, lastLoss: 0 };

    const gateModel = gTr.loadModel();
    const extractModel = eTr.loadModel();
    const criticModel = cTr ? cTr.loadModel() : s0Crit.model;
    gateModel.setCacheSlots(4);
    extractModel.setCacheSlots(6);
    criticModel.setCacheSlots(4);

    return {
      gateModel,
      extractModel,
      criticModel,
      trainers: { gTr, eTr, cTr },
      compileMs: wallMs() - t0,
      losses: { gate: gateM, extract: extM, critic: critM },
    };
  }

  function spawnNewSpecialist(items) {
    if (!cfg.enableCompile || !items.length) return null;
    const spId = specialists.length;
    const avgLines = items.reduce((a, it) => a + it.eventText.split('\n').length, 0) / items.length;
    const res = compileSpecialistWeights(items, spId, avgLines > 1.5);
    stats.compilePulses++;
    stats.specialistsSpawned++;
    stats.version++;
    stats.totalCompileMs += res.compileMs;

    const sp = {
      id: spId,
      label: `S${spId}`,
      tf: buildWordCounts(items.map(it => it.eventText)),
      signature: null,
      gateModel: res.gateModel,
      extractModel: res.extractModel,
      criticModel: res.criticModel,
      records: items.slice(),
      pendingRefine: [],
      compileCount: 1,
      hits: 0,
    };
    specialists.push(sp);
    rebuildTfIdfSignatures(specialists);

    const report = {
      kind: 'spawn',
      specialistId: spId,
      version: stats.version,
      accepted: true,
      compileMs: res.compileMs,
      trainCount: items.length,
      totalSpecialists: specialists.length,
      losses: res.losses,
    };
    if (typeof cfg.onCompile === 'function') cfg.onCompile(report);
    return report;
  }

  function refineSpecialist(sp) {
    if (!cfg.enableCompile || !sp || sp.id === 0 || !sp.pendingRefine.length) return null;
    const merged = sp.records.concat(sp.pendingRefine);
    const avgLines = merged.reduce((a, it) => a + it.eventText.split('\n').length, 0) / merged.length;
    const res = compileSpecialistWeights(merged, sp.id, avgLines > 1.5);
    stats.compilePulses++;
    stats.version++;
    stats.totalCompileMs += res.compileMs;

    sp.gateModel = res.gateModel;
    sp.extractModel = res.extractModel;
    sp.criticModel = res.criticModel;
    sp.records = merged;
    sp.tf = buildWordCounts(merged.map(it => it.eventText));
    rebuildTfIdfSignatures(specialists);
    sp.pendingRefine = [];
    sp.compileCount++;

    const report = {
      kind: 'refine',
      specialistId: sp.id,
      version: stats.version,
      accepted: true,
      compileMs: res.compileMs,
      trainCount: merged.length,
      totalSpecialists: specialists.length,
      losses: res.losses,
    };
    if (typeof cfg.onCompile === 'function') cfg.onCompile(report);
    return report;
  }

  function flushPending(minItems = 10) {
    let lastRep = null;
    if (novelBuffer.length >= minItems) {
      const batch = novelBuffer.splice(0, novelBuffer.length);
      lastRep = spawnNewSpecialist(batch);
    }
    for (const sp of specialists) {
      if (sp.id > 0 && sp.pendingRefine.length >= minItems) {
        lastRep = refineSpecialist(sp);
      }
    }
    return lastRep;
  }

  function processEvent(eventText, meta = {}) {
    stats.totalEvents++;
    const { specialist: sp, similarity } = routeEvent(eventText);

    // Check unsupervised structural regime novelty BEFORE trusting fast path
    let escalate = false;
    let escalateReason = 'none';
    let fast = null;

    if (cfg.useNoveltyGate && similarity < cfg.routeSimThreshold) {
      escalate = true;
      escalateReason = 'novelty';
      stats.escalateReasons.novelty++;
    } else {
      fast = runFastOnSpecialist(sp, eventText);
      stats.totalFastMs += fast.elapsedMs;
      if (!fast.smtCheck.valid) {
        escalate = true; escalateReason = 'smt'; stats.escalateReasons.smt++;
      } else if ((fast.gateRoute === 'ignore') !== (fast.decision.act === 'ignore')) {
        escalate = true; escalateReason = 'disagree'; stats.escalateReasons.disagree++;
      } else if (cfg.useCritic && (!fast.criticOk || fast.criticMargin < cfg.criticMargin)) {
        escalate = true; escalateReason = 'critic'; stats.escalateReasons.critic++;
      } else if (fast.gateMinMargin < cfg.gateMargin || fast.extractMinMargin < cfg.extractMargin) {
        escalate = true; escalateReason = 'margin'; stats.escalateReasons.margin++;
      }
    }

    let finalDecision = fast ? fast.decision : null;
    let finalJson = fast ? fast.json : null;
    let coldMs = 0;
    let fastWasRight = true;
    let compiledReport = null;

    if (!escalate) {
      stats.fastAccepted++;
      sp.hits++;
    } else {
      stats.escalated++;
      const tOut = teacher.solve(eventText, meta);
      coldMs = tOut.elapsedMs || 0;
      stats.totalColdMs += coldMs;
      if (tOut.valid) {
        finalDecision = tOut.decision;
        finalJson = tOut.json;
        fastWasRight = !!(fast && fast.smtCheck.valid && fast.json === tOut.json);

        if (cfg.enableCompile) {
          const rec = {
            eventText,
            goldJson: tOut.json,
            gateJson: tOut.decision.act === 'ignore' ? '{"route":"ignore"}' : '{"route":"process"}',
            fastJson: (fast && fast.smtCheck.valid) ? fast.json : null,
            negJson: makeCriticContrastiveNeg(tOut.decision, eventText, stats.totalEvents),
            fastWasRight,
          };

          if (escalateReason === 'novelty' || sp.id === 0 && !fastWasRight && similarity < 0.45) {
            novelBuffer.push(rec);
            if (novelBuffer.length >= cfg.spawnTrigger) {
              const batch = novelBuffer.splice(0, novelBuffer.length);
              compiledReport = spawnNewSpecialist(batch);
            }
          } else if (sp.id > 0) {
            sp.pendingRefine.push(rec);
            if (sp.pendingRefine.length >= cfg.refineTrigger) {
              compiledReport = refineSpecialist(sp);
            }
          }
        }
      }
    }

    const out = {
      path: escalate ? 'cold_qwen4' : 'fast_reflex',
      specialistId: sp.id,
      similarity,
      escalateReason,
      fastMs: fast ? fast.elapsedMs : 0,
      coldMs,
      totalMs: (fast ? fast.elapsedMs : 0) + coldMs,
      gateMinMargin: fast ? fast.gateMinMargin : 0,
      extractMinMargin: fast ? fast.extractMinMargin : 0,
      criticOk: fast ? fast.criticOk : false,
      criticMargin: fast ? fast.criticMargin : 0,
      smtValid: fast ? fast.smtCheck.valid : false,
      fastJson: fast ? fast.json : null,
      finalDecision,
      finalJson,
      fastWasRight,
      version: stats.version,
      specialistsCount: specialists.length,
      pendingNovel: novelBuffer.length,
      compiledReport,
    };
    if (typeof cfg.onEvent === 'function') cfg.onEvent(out, meta);
    return out;
  }

  // Evaluate pure fast-path (ZERO teacher calls!) across all compiled specialists
  function evalFastOnly(rows) {
    let exact = 0;
    let accepted = 0;
    let silentErrors = 0;
    let caughtErrors = 0;
    let sumMs = 0;
    let sumMargin = 0;
    const routedCounts = {};

    for (const r of rows) {
      const { specialist: sp, similarity } = routeEvent(r.text);
      routedCounts[sp.label] = (routedCounts[sp.label] || 0) + 1;
      const fast = runFastOnSpecialist(sp, r.text);
      sumMs += fast.elapsedMs;
      sumMargin += fast.extractMinMargin;

      const isRight = fast.smtCheck.valid && fast.json === r.goldJson;
      if (isRight) exact++;

      const wouldEscalate =
        (cfg.useNoveltyGate && similarity < cfg.routeSimThreshold) ||
        !fast.smtCheck.valid ||
        ((fast.gateRoute === 'ignore') !== (fast.decision.act === 'ignore')) ||
        (cfg.useCritic && (!fast.criticOk || fast.criticMargin < cfg.criticMargin)) ||
        (fast.gateMinMargin < cfg.gateMargin || fast.extractMinMargin < cfg.extractMargin);

      if (!wouldEscalate) {
        accepted++;
        if (!isRight) silentErrors++;
      } else if (!isRight) {
        caughtErrors++;
      }
    }
    const n = Math.max(1, rows.length);
    return {
      exact,
      total: rows.length,
      acc: exact / n,
      fastAcceptRate: accepted / n,
      silentErrorRate: silentErrors / n,
      silentErrors,
      caughtErrors,
      avgMs: sumMs / n,
      avgMargin: sumMargin / n,
      routedCounts,
    };
  }

  return {
    cfg,
    stats,
    specialists,
    processEvent,
    flushPending,
    evalFastOnly,
    routeEvent,
    getPendingCount: () => novelBuffer.length,
    getSpecialistsInfo: () => specialists.map(s => ({
      id: s.id, label: s.label, records: s.records.length, compileCount: s.compileCount, hits: s.hits,
    })),
  };
}

module.exports = {
  createSelfCompilingCircuit,
  extractStructuralWords,
  augmentAllIdentifiers,
  IGNORE_JSON,
};
