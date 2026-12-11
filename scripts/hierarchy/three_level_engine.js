// 3-Level Closed-Loop Neural Desktop Engine over live multi-window @view buses.
//   Level 1 (4L+4L+6L): l1_act (pairwise scanner + lastMargin) <-> l1_critic (self-healing), + l1_observe (DOM reader)
//   Level 2 (6L):       l2_skill (closed-loop app skill controller copying arbitrary literals natively -> SkillReport)
//   Level 3 (8L):       l3_meta (deliberative cross-window synthesis loop over SkillReports -> MetaOutcome)
// Zero $0..$4 regex extractors, zero per-app DOM scrapers, zero 35B LLM at runtime.

'use strict';

const vb = require('/home/j/projects/brolm/scripts/hierarchy/view_bus.js');
const vi = require('/home/j/projects/brolm/scripts/hierarchy/verified_invariants.js');

const APPS_ENUM = ['calculator', 'charmap', 'clock', 'colorpicker', 'texteditor', 'none'];
const OUTCOMES_ENUM = ['repaired', 'verified_clean', 'fallback_applied', 'synthesized', 'pending'];

// ── Prompt Formatters (Causal-Optimal: dynamic query/goal last!) ─────────────

function formatL1ActPrompt(op, targetName, ctrl) {
  const cleanT = vb.cleanControlLabel(targetName, '');
  const cleanC = vb.cleanControlLabel(ctrl.name, ctrl.role);
  const tag = ctrl.inDialog ? 'dlg ' : '';
  const sel = ctrl.flags && ctrl.flags.indexOf('*') >= 0 ? '*' : '';
  const u = 'CAND: [' + tag + ctrl.role + sel + '] "' + cleanC + '"\nTARGET: ' + op + ' "' + cleanT + '"';
  return '<|im_start|>system\nDoes CAND control match TARGET action? JSON.<|im_end|>\n' +
    '<|im_start|>user\n' + u + '<|im_end|>\n<|im_start|>assistant\n';
}

function formatL1CriticPrompt(op, targetName, val, ctrlName, diffSummary, afterView) {
  const intent = op + ' "' + targetName + '"' + (val ? ' "' + val + '"' : '');
  const u = 'AFTER:\n' + afterView + '\nDIFF:\n' + diffSummary +
    '\nEXECUTED: ' + op + ' "' + ctrlName + '"' + (val ? ' "' + val + '"' : '') +
    '\nINTENT: ' + intent;
  return '<|im_start|>system\nVerify UI action outcome JSON.<|im_end|>\n' +
    '<|im_start|>user\n' + u + '<|im_end|>\n<|im_start|>assistant\n';
}

function formatL1ObservePrompt(app, genericView, query) {
  const u = 'APP: ' + app + '\nVIEW:\n' + genericView + '\nQUERY: ' + query;
  return '<|im_start|>system\nRead requested semantic facts from VIEW JSON.<|im_end|>\n' +
    '<|im_start|>user\n' + u + '<|im_end|>\n<|im_start|>assistant\n';
}

function formatL2SkillPrompt(app, genericView, histLines, taskText) {
  const h = histLines && histLines.length ? histLines.slice(-6).join('\n') : 'none';
  const u = 'APP: ' + app + '\nVIEW:\n' + genericView + '\nHIST:\n' + h + '\nTASK: ' + taskText;
  return '<|im_start|>system\nExecute next app skill step or return observation query JSON.<|im_end|>\n' +
    '<|im_start|>user\n' + u + '<|im_end|>\n<|im_start|>assistant\n';
}

function formatL3MetaPrompt(metaGoal, reportLines) {
  const reps = reportLines && reportLines.length ? reportLines.join('\n') : 'none';
  const u = 'REPORTS:\n' + reps + '\nGOAL: ' + metaGoal;
  return '<|im_start|>system\nSynthesize next cross-window skill call or finish JSON.<|im_end|>\n' +
    '<|im_start|>user\n' + u + '<|im_end|>\n<|im_start|>assistant\n';
}

function formatFlatPrompt(metaGoal, multiView, histLines) {
  const h = histLines && histLines.length ? histLines.slice(-8).join('\n') : 'none';
  const u = 'WINDOWS:\n' + multiView + '\nHIST:\n' + h + '\nGOAL: ' + metaGoal;
  return '<|im_start|>system\nOutput next desktop UI action across windows or finish JSON.<|im_end|>\n' +
    '<|im_start|>user\n' + u + '<|im_end|>\n<|im_start|>assistant\n';
}

// ── Strict JSON-Schema Grammars ──────────────────────────────────────────────

function buildL1ActGrammar(lm) {
  return lm.Grammar.jsonSchema({
    type: 'object',
    properties: { match: { type: 'boolean' } },
    required: ['match'],
    additionalProperties: false,
  });
}

function buildL1CriticGrammar(lm) {
  return lm.Grammar.jsonSchema({
    type: 'object',
    properties: {
      verdict: { enum: ['ok', 'retry'] },
      code: { enum: ['ok', 'noop', 'wrong_ctrl', 'err'] },
    },
    required: ['verdict', 'code'],
    additionalProperties: false,
  });
}

function buildL1ObserveGrammar(lm) {
  return lm.Grammar.jsonSchema({
    type: 'object',
    properties: {
      primary: { type: 'string' },
      secondary: { type: 'string' },
      items: { type: 'array', items: { type: 'string' } },
      mode: { type: 'string' },
    },
    required: ['primary', 'secondary', 'items', 'mode'],
    additionalProperties: false,
  });
}

function buildL2SkillGrammar(lm) {
  return lm.Grammar.jsonSchema({
    type: 'object',
    properties: {
      kind: { enum: ['act', 'done'] },
      op: { enum: ['click', 'set', 'key', 'none'] },
      target: { type: 'string' },
      val: { type: 'string' },
      query: { type: 'string' },
    },
    required: ['kind', 'op', 'target', 'val', 'query'],
    additionalProperties: false,
  });
}

function buildL3MetaGrammar(lm) {
  return lm.Grammar.jsonSchema({
    type: 'object',
    properties: {
      check: { type: 'string' },
      passes: { type: 'boolean' },
      next: { enum: ['call', 'verify', 'finish'] },
      app: { enum: APPS_ENUM },
      task: { type: 'string' },
      outcome: { enum: OUTCOMES_ENUM },
      result: { type: 'string' },
    },
    required: ['check', 'passes', 'next', 'app', 'task', 'outcome', 'result'],
    additionalProperties: false,
  });
}

function buildFlatGrammar(lm) {
  return lm.Grammar.jsonSchema({
    type: 'object',
    properties: {
      finish: { type: 'boolean' },
      app: { enum: APPS_ENUM },
      op: { enum: ['click', 'set', 'key', 'none'] },
      target: { type: 'string' },
      val: { type: 'string' },
      outcome: { enum: OUTCOMES_ENUM },
      result: { type: 'string' },
    },
    required: ['finish', 'app', 'op', 'target', 'val', 'outcome', 'result'],
    additionalProperties: false,
  });
}

// ── Inference Helper ─────────────────────────────────────────────────────────

function wallNowMs() {
  return (globalThis.__host && globalThis.__host.wallMs) ? globalThis.__host.wallMs() : Date.now();
}

function runSliver(pair, prompt, grammar, maxNew) {
  const t0 = wallNowMs();
  const pids = pair.tokenizer.encode(prompt);
  const ids = pair.model.generate(pids, {
    maxNewTokens: maxNew || 64,
    grammar,
    sampling: { temperature: 0 },
  });
  const ms = wallNowMs() - t0;
  const text = pair.tokenizer.decode(ids);
  let parsed = null;
  try { parsed = JSON.parse(text); } catch (e) { parsed = null; }
  return {
    text,
    parsed,
    ms,
    tokens: ids.length,
    margin: pair.model.lastMargin,
    minMargin: pair.model.lastMinMargin,
    prefixHit: pair.model.lastPrefixHit || 0,
  };
}

function loadHierarchy(lm, weightsDir, names) {
  const list = names || ['l1_act', 'l1_critic', 'l1_observe', 'l2_skill', 'l3_meta'];
  const out = {};
  for (const nm of list) {
    out[nm] = lm.loadReflex(weightsDir + '/' + nm);
    if (out[nm].model && typeof out[nm].model.setCacheSlots === 'function') {
      out[nm].model.setCacheSlots(6);
    }
  }
  return out;
}

// ── Level 1: Motor Actuation (act <-> critic) & Perceptual Observer ──────────

function runLevel1Observe(models, grammars, app, genericView, query) {
  const prompt = formatL1ObservePrompt(app, genericView, query);
  const res = runSliver(models.l1_observe, prompt, grammars.l1_observe, 112);
  const obs = res.parsed || { primary: '', secondary: '', items: [], mode: '' };
  return { obs, ms: res.ms, calls: 1, margin: res.margin };
}

function runLevel1Actuate(models, grammars, bus, app, intent, opts) {
  const o = opts || {};
  const useCritic = o.useCritic !== false && !!models.l1_critic;
  const maxRetries = useCritic ? (o.maxRetries != null ? o.maxRetries : 2) : 0;
  const failedHandles = new Set();
  const events = [];
  let totalMs = 0;
  let totalCalls = 0;
  let retries = 0;
  let finalCtrlName = '';
  let finalVerdict = 'ok';

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    const parsed = vb.parseView(bus.view(app));
    const cands = vb.filterCandidates(parsed, failedHandles, intent.op, intent.target);
    if (!cands.length) break;

    // Batched shared-prefix neural candidate scan (ONE packed GPU varlen pass via scoreCandidates)
    let bestCtrl = cands[0];
    let bestScore = -1e9;
    let bestMargin = 0;
    let scanMs = 0;
    if (cands.length > 1 && models.l1_act && models.l1_act.model &&
        typeof models.l1_act.model.scoreCandidates === 'function') {
      const tScan0 = wallNowMs();
      const tok = models.l1_act.tokenizer;
      const jsonLead = Array.from(tok.encode('{"match":'));
      const fullIds = [];
      for (let i = 0; i < cands.length; i++) {
        const pids = Array.from(tok.encode(formatL1ActPrompt(intent.op, intent.target, cands[i])));
        fullIds.push(pids.concat(jsonLead));
      }
      let lcp = fullIds[0].length - 1;
      for (let i = 1; i < fullIds.length; i++) {
        lcp = Math.min(lcp, fullIds[i].length - 1);
        for (let k = 0; k < lcp; k++) {
          if (fullIds[0][k] !== fullIds[i][k]) { lcp = k; break; }
        }
      }
      const pref = fullIds[0].slice(0, lcp);
      const sufs = fullIds.map(a => a.slice(lcp));
      const sc = models.l1_act.model.scoreCandidates(pref, sufs, { posToken: 'true', negToken: 'false' });
      scanMs = wallNowMs() - tScan0;
      totalCalls += 1;
      const bi = (sc && sc.bestIndex >= 0 && sc.bestIndex < cands.length) ? sc.bestIndex : 0;
      bestCtrl = cands[bi];
      bestScore = (sc && sc.margins && Number.isFinite(sc.margins[bi])) ? sc.margins[bi] : 0;
      bestMargin = Math.abs(bestScore);
    } else {
      for (let i = 0; i < cands.length; i++) {
        const cand = cands[i];
        const r = runSliver(models.l1_act, formatL1ActPrompt(intent.op, intent.target, cand), grammars.l1_act, 10);
        scanMs += r.ms;
        totalCalls++;
        const m = Number.isFinite(r.margin) ? r.margin : 0;
        const sc = (r.parsed && r.parsed.match) ? m : -m;
        if (sc > bestScore) {
          bestScore = sc;
          bestMargin = m;
          bestCtrl = cand;
        }
      }
    }
    totalMs += scanMs;

    let ctrl = bestCtrl;
    let op = intent.op;
    let val = intent.val || '';
    let injected = false;
    if (o.injectFault && attempt === 0) {
      const mod = o.injectFault(app, intent, { op, handle: ctrl.handle, val }, parsed);
      if (mod) {
        op = mod.op;
        ctrl = parsed.enabledControls.find(c => c.handle === mod.handle) || ctrl;
        val = mod.val || '';
        injected = true;
      }
    }

    const rawDiff = bus.act(app, op, ctrl.handle, val);
    const diffSum = vb.summarizeDiff(rawDiff);
    const afterParsed = vb.parseView(bus.view(app));
    const afterView = vb.formatGenericView(afterParsed);
    const ctrlName = ctrl.name || (ctrl.role === 'textbox' ? 'Editor' : ctrl.role);
    finalCtrlName = ctrlName;

    const actEv = {
      level: 1, gear: 'l1_act', attempt, app, op,
      handle: ctrl.handle, ctrlName, val, injected,
      scanCalls: cands.length, score: bestScore, margin: bestMargin, ms: scanMs, diff: diffSum,
    };
    events.push(actEv);

    const alreadySelectedTarget = !injected && op === 'click' &&
      (ctrl.role === 'radio' || ctrl.role === 'tab') &&
      ctrl.flags && ctrl.flags.indexOf('*') >= 0 &&
      vb.cleanControlLabel(ctrl.name, ctrl.role).toLowerCase() === vb.cleanControlLabel(intent.target, '').toLowerCase();

    const alreadySetTarget = !injected && op === 'set' &&
      (ctrl.role === 'textbox' || ctrl.role === 'combobox') &&
      String(ctrl.value || '').trim().toLowerCase() === String(val || '').trim().toLowerCase() &&
      vb.cleanControlLabel(ctrl.name, ctrl.role).toLowerCase() === vb.cleanControlLabel(intent.target, '').toLowerCase();

    const idempotentEnterTarget = !injected && op === 'key' && val === 'Enter' &&
      (ctrl.role === 'textbox' || ctrl.role === 'combobox') &&
      diffSum.indexOf('=') >= 0 &&
      vb.cleanControlLabel(ctrl.name, ctrl.role).toLowerCase() === vb.cleanControlLabel(intent.target, '').toLowerCase();

    if (!useCritic || alreadySelectedTarget || alreadySetTarget || idempotentEnterTarget) {
      finalVerdict = 'ok';
      break;
    }

    const cPrompt = formatL1CriticPrompt(intent.op, intent.target, intent.val || '', ctrlName, diffSum, afterView);
    const cRes = runSliver(models.l1_critic, cPrompt, grammars.l1_critic, 24);
    totalMs += cRes.ms;
    totalCalls++;
    const verdict = (cRes.parsed && cRes.parsed.verdict) ? cRes.parsed.verdict : 'ok';
    const code = (cRes.parsed && cRes.parsed.code) ? cRes.parsed.code : 'ok';
    events.push({ level: 1, gear: 'l1_critic', attempt, app, verdict, code, ms: cRes.ms, margin: cRes.margin });

    if (verdict === 'retry' && attempt < maxRetries) {
      retries++;
      if (op === 'click' || diffSum.indexOf('=') >= 0) failedHandles.add(ctrl.handle);
      continue;
    }
    finalVerdict = verdict;
    break;
  }

  return { ok: finalVerdict === 'ok', ctrlName: finalCtrlName, retries, ms: totalMs, calls: totalCalls, events };
}

// ── Level 2: Closed-Loop App-Skill Controller ────────────────────────────────

function formatSkillReportLine(turnIdx, report) {
  const o = report.obs || {};
  const itemsStr = Array.isArray(o.items) && o.items.length ? '[' + o.items.join(', ') + ']' : '[]';
  return 'T' + turnIdx + ' [' + report.app + '] "' + report.task + '" => primary="' +
    (o.primary || '') + '" secondary="' + (o.secondary || '') + '" items=' + itemsStr +
    ' mode="' + (o.mode || '') + '"';
}

function runLevel2Skill(models, grammars, bus, app, taskText, opts) {
  const o = opts || {};
  const maxSteps = o.maxSteps || 8;
  const hist = [];
  const trace = [];
  let totalMs = 0;
  let totalCalls = 0;
  let totalRetries = 0;
  let uiActions = 0;

  for (let step = 0; step < maxSteps; step++) {
    const parsed = vb.parseView(bus.view(app));
    const genView = vb.formatGenericView(parsed);
    const sRes = runSliver(models.l2_skill, formatL2SkillPrompt(app, genView, hist, taskText), grammars.l2_skill, 64);
    totalMs += sRes.ms;
    totalCalls++;
    const out = sRes.parsed || { kind: 'done', op: 'none', target: '', val: '', query: taskText };
    trace.push({ level: 2, gear: 'l2_skill', step, app, ms: sRes.ms, margin: sRes.margin, out });

    if (out.kind === 'done' || out.op === 'none') {
      const obsRes = runLevel1Observe(models, grammars, app, genView, out.query || taskText);
      totalMs += obsRes.ms;
      totalCalls += obsRes.calls;
      trace.push({ level: 1, gear: 'l1_observe', step, app, query: out.query || taskText, ms: obsRes.ms, obs: obsRes.obs });
      return {
        app, task: taskText, steps: uiActions, retries: totalRetries,
        obs: obsRes.obs, ms: totalMs, calls: totalCalls, trace,
      };
    }

    const actRes = runLevel1Actuate(models, grammars, bus, app, {
      op: out.op, target: out.target, val: out.val || '',
    }, {
      useCritic: o.useCritic,
      maxRetries: o.maxRetries,
      injectFault: o.injectFault,
    });
    totalMs += actRes.ms;
    totalCalls += actRes.calls;
    totalRetries += actRes.retries;
    uiActions++;
    for (const ev of actRes.events) trace.push(ev);
    hist.push((hist.length + 1) + ': ' + out.op + ' "' + out.target + '"' +
      (out.val ? ' "' + out.val + '"' : '') + ' -> ' + (actRes.ok ? 'ok' : 'retry_limit'));
  }

  // Fallback observation if maxSteps reached
  const endView = vb.formatGenericView(vb.parseView(bus.view(app)));
  const obsRes = runLevel1Observe(models, grammars, app, endView, taskText);
  totalMs += obsRes.ms;
  totalCalls += obsRes.calls;
  trace.push({ level: 1, gear: 'l1_observe', step: maxSteps, app, query: taskText, ms: obsRes.ms, obs: obsRes.obs });
  return {
    app, task: taskText, steps: uiActions, retries: totalRetries,
    obs: obsRes.obs, ms: totalMs, calls: totalCalls, trace,
  };
}

// ── Level 3: Deliberative Cross-Window Synthesis Meta-Loop ───────────────────

// App-blind neuro-symbolic predicate verifier invoked by L3 via next === 'verify'.
// Backed by Brass's in-process bitvector SMT solver (`bro.lm.createVerifiedValidator`) via verified_invariants.js.
function evalSymbolicVerify(turnIdx, opName, lhs, rhs, reports, invSuite) {
  const suite = invSuite || vi.createInvariantSuite(null);
  return suite.verifyPredicate(turnIdx, opName, lhs, rhs, reports);
}

function runLevel3Meta(lm, models, bus, metaGoal, opts) {
  const o = opts || {};
  const maxTurns = o.maxTurns || 8;
  const inv = o.invariantSuite || vi.createInvariantSuite(lm);
  const grammars = {
    l1_act: buildL1ActGrammar(lm),
    l1_critic: buildL1CriticGrammar(lm),
    l1_observe: buildL1ObserveGrammar(lm),
    l2_skill: buildL2SkillGrammar(lm),
    l3_meta: buildL3MetaGrammar(lm),
  };

  const reports = [];
  const reportLines = [];
  const trace = [];
  let totalMs = 0;
  let totalCalls = 0;
  let totalRetries = 0;
  let faultUsed = false;

  const wrappedFault = o.injectFault ? function(app, intent, chosen, parsed) {
    if (faultUsed) return null;
    const mod = o.injectFault(app, intent, chosen, parsed);
    if (mod) faultUsed = true;
    return mod;
  } : null;

  for (let turn = 0; turn < maxTurns; turn++) {
    const mRes = runSliver(models.l3_meta, formatL3MetaPrompt(metaGoal, reportLines), grammars.l3_meta, 80);
    totalMs += mRes.ms;
    totalCalls++;
    const out = mRes.parsed || {
      check: 'parse_err', passes: false, next: 'finish', app: 'none', task: '', outcome: 'pending', result: '',
    };
    trace.push({ level: 3, gear: 'l3_meta', turn, ms: mRes.ms, margin: mRes.margin, prefixHit: mRes.prefixHit, out });

    if (out.next === 'verify') {
      const vr = evalSymbolicVerify(turn, out.check, out.task, out.result, reports, inv);
      reportLines.push(vr.line);
      trace.push({ level: 3, gear: 'symbolic_verify', turn, op: out.check, lhs: out.task, rhs: out.result, ok: vr.ok, line: vr.line });
      continue;
    }

    if (out.next === 'finish' || out.app === 'none') {
      const chk = inv.checkFinishInvariant(turn, metaGoal, out, reports);
      if (!chk.allowFinish && turn + 1 < maxTurns && out.next === 'finish') {
        reportLines.push(chk.feedbackLine);
        trace.push({ level: 3, gear: 'smt_guard', turn, action: 'block_finish', line: chk.feedbackLine });
        continue;
      }
      const finalOutcome = chk.repairedOutcome || out.outcome;
      if (chk.repairedOutcome) {
        trace.push({ level: 3, gear: 'smt_guard', turn, action: 'repair_outcome', from: out.outcome, to: chk.repairedOutcome });
      }
      return {
        outcome: finalOutcome,
        result: out.result,
        check: out.check,
        passes: out.passes,
        turns: turn,
        reports,
        totalMs,
        totalCalls,
        totalRetries,
        smtChecks: inv.stats.smtChecks,
        smtBlocks: inv.stats.smtBlocks,
        smtRepairs: inv.stats.smtRepairs,
        trace,
      };
    }

    const rep = runLevel2Skill(models, grammars, bus, out.app, out.task, {
      useCritic: o.useCritic,
      maxRetries: o.maxRetries,
      maxSteps: o.maxSkillSteps || 8,
      injectFault: wrappedFault,
    });
    totalMs += rep.ms;
    totalCalls += rep.calls;
    totalRetries += rep.retries;
    reports.push(rep);
    reportLines.push(formatSkillReportLine(turn, rep));
    trace.push({
      level: 2, gear: 'skill_report', turn, app: rep.app, task: rep.task,
      steps: rep.steps, retries: rep.retries, obs: rep.obs, ms: rep.ms,
      subTrace: rep.trace,
    });
  }

  return {
    outcome: 'pending',
    result: '',
    check: 'max_turns',
    passes: false,
    turns: maxTurns,
    reports,
    totalMs,
    totalCalls,
    totalRetries,
    smtChecks: inv.stats.smtChecks,
    smtBlocks: inv.stats.smtBlocks,
    smtRepairs: inv.stats.smtRepairs,
    trace,
  };
}

// ── Flat 1-Model Baseline (8L operating directly on multi-window @view) ──────

function runFlatBaseline(lm, flatModel, bus, apps, metaGoal, opts) {
  const o = opts || {};
  const maxSteps = o.maxSteps || 12;
  const flatG = buildFlatGrammar(lm);
  const hist = [];
  const trace = [];
  let totalMs = 0;
  let totalCalls = 0;

  for (let step = 0; step < maxSteps; step++) {
    const viewBlocks = [];
    const parsedByApp = {};
    for (const app of apps) {
      const p = vb.parseView(bus.view(app));
      parsedByApp[app] = p;
      viewBlocks.push('[' + app + ']\n' + vb.formatGenericView(p));
    }
    const fRes = runSliver(flatModel, formatFlatPrompt(metaGoal, viewBlocks.join('\n'), hist), flatG, 64);
    totalMs += fRes.ms;
    totalCalls++;
    const out = fRes.parsed || { finish: true, app: 'none', op: 'none', target: '', val: '', outcome: 'pending', result: '' };
    trace.push({ step, gear: 'flat_8l', ms: fRes.ms, margin: fRes.margin, out });

    if (out.finish || out.app === 'none' || out.op === 'none') {
      return {
        outcome: out.outcome, result: out.result,
        steps: step, totalMs, totalCalls, trace,
      };
    }

    const p = parsedByApp[out.app];
    if (!p) break;
    const cands = vb.filterCandidates(p, null, out.op, out.target);
    const cleanT = vb.cleanControlLabel(out.target, '').toLowerCase();
    let ctrl = cands.find(c => vb.cleanControlLabel(c.name, c.role).toLowerCase() === cleanT);
    if (!ctrl) ctrl = cands.find(c => vb.cleanControlLabel(c.name, c.role).toLowerCase().indexOf(cleanT) >= 0);
    if (!ctrl) ctrl = cands[0];
    if (!ctrl) break;

    const diff = vb.summarizeDiff(bus.act(out.app, out.op, ctrl.handle, out.val || ''));
    hist.push((hist.length + 1) + ': [' + out.app + '] ' + out.op + ' "' + out.target + '"' +
      (out.val ? ' "' + out.val + '"' : '') + ' | ' + diff.split('\n')[0]);
  }

  return { outcome: 'pending', result: '', steps: maxSteps, totalMs, totalCalls, trace };
}

module.exports = {
  APPS_ENUM,
  OUTCOMES_ENUM,
  formatL1ActPrompt,
  formatL1CriticPrompt,
  formatL1ObservePrompt,
  formatL2SkillPrompt,
  formatL3MetaPrompt,
  formatFlatPrompt,
  buildL1ActGrammar,
  buildL1CriticGrammar,
  buildL1ObserveGrammar,
  buildL2SkillGrammar,
  buildL3MetaGrammar,
  buildFlatGrammar,
  runSliver,
  loadHierarchy,
  formatSkillReportLine,
  runLevel1Observe,
  runLevel1Actuate,
  runLevel2Skill,
  runLevel3Meta,
  runFlatBaseline,
};
