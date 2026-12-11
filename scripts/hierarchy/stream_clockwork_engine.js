// Cooperating Live-Stream Multi-Model Engine ("Clockwork Stream").
// Runs 7 cooperating micro-models in ONE GPU process (< 180 MB total VRAM, zero 35B LLM):
//   Gear 0 (2L, >10k tok/s):      s0_gate    — sub-ms @view --since=rN delta triage (ignores clock ticks & UI noise)
//   Gear 1 (6L+copy, >3k tok/s):  s2_tracker — stateful cross-window neural blackboard updater & goal synthesizer
//   Gear 2-4 (8L/6L/6L/4L/4L):    l3_meta -> l2_skill -> l1_act <-> l1_critic + l1_observe

'use strict';

const eng = require('/home/j/projects/brolm/scripts/hierarchy/three_level_engine.js');

const GATE_ACTIONS = ['ignore', 'track'];
const GATE_KINDS = ['clock_tick', 'ui_noise', 'doc_edit', 'color_change', 'roster_change', 'tool_change'];
const BB_KEYS = ['none', 'fallback_hex', 'hub_policy'];
const TRACKER_TRIGGERS = ['none', 'run_l3'];
const TRACKER_FAMILIES = ['none', 'math_audit', 'wcag_gate', 'roster_sync', 'synth_card'];

function formatBlackboard(bb) {
  const b = bb || {};
  return 'fallback_hex=' + (b.fallback_hex || 'none') +
    '\nhub_policy=' + (b.hub_policy || 'none');
}

function formatS0GatePrompt(app, diffSummary) {
  const u = 'APP: ' + app + '\nDELTA:\n' + String(diffSummary || '').trim();
  return '<|im_start|>system\nTriage live UI delta stream: ignore benign ticks/focus or track semantic change JSON.<|im_end|>\n' +
    '<|im_start|>user\n' + u + '<|im_end|>\n<|im_start|>assistant\n';
}

function compactTrackerView(genericView) {
  const lines = String(genericView || '').trim().split('\n');
  const kept = [];
  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line.indexOf('BTNS:') === 0) continue;
    if (line.indexOf('TEXT: ') === 0) {
      const items = line.slice(6).split(' | ');
      kept.push('TEXT: ' + items.slice(0, 12).join(' | '));
    } else {
      kept.push(line);
    }
  }
  return kept.join('\n');
}

function formatS2TrackerPrompt(blackboardText, app, kind, diffSummary, genericView) {
  const u = 'BLACKBOARD:\n' + blackboardText +
    '\nAPP: ' + app +
    '\nVIEW:\n' + compactTrackerView(genericView) +
    '\nDELTA:\n' + String(diffSummary || '').trim() +
    '\nKIND: ' + kind;
  return '<|im_start|>system\nUpdate cross-window blackboard and synthesize repair/synthesis goal if invariant triggered JSON.<|im_end|>\n' +
    '<|im_start|>user\n' + u + '<|im_end|>\n<|im_start|>assistant\n';
}

function buildS0GateGrammar(lm) {
  return lm.Grammar.jsonSchema({
    type: 'object',
    properties: {
      action: { enum: GATE_ACTIONS },
      kind: { enum: GATE_KINDS },
    },
    required: ['action', 'kind'],
    additionalProperties: false,
  });
}

function buildS2TrackerGrammar(lm) {
  return lm.Grammar.jsonSchema({
    type: 'object',
    properties: {
      update_key: { enum: BB_KEYS },
      update_val: { type: 'string' },
      trigger: { enum: TRACKER_TRIGGERS },
      family: { enum: TRACKER_FAMILIES },
      arg1: { type: 'string' },
      arg2: { type: 'string' },
    },
    required: ['update_key', 'update_val', 'trigger', 'family', 'arg1', 'arg2'],
    additionalProperties: false,
  });
}

function synthesizeGoalFromTracker(tOut) {
  if (!tOut || tOut.trigger !== 'run_l3') return '';
  const fam = tOut.family;
  const a1 = String(tOut.arg1 || '').trim();
  const a2 = String(tOut.arg2 || '').trim();
  if (fam === 'math_audit') {
    return 'Audit the math spec currently open in texteditor using calculator and repair any wrong total';
  }
  if (fam === 'wcag_gate') {
    if (!a1 || !a2) return '';
    return "Verify WCAG 4.5 On-Light contrast for primary " + a1 + " (fallback " + a2 +
      ") in colorpicker, save the passing color to palette, and write 'Theme: <WINNING_HEX> (<ON_LIGHT_RATIO>)' in texteditor";
  }
  if (fam === 'roster_sync') {
    return 'Reconcile the live clock world cities with the hub policy open in texteditor';
  }
  if (fam === 'synth_card') {
    if (!a1 || !a2) return '';
    return "Build a spec card in texteditor for symbol '" + a1 + "' and Programmer expression " + a2 +
      " as 'Glyph: <CODEPOINT> | Hex: <HEX>'";
  }
  return '';
}

function loadStreamEnsemble(lm, hierarchyDir, streamDir) {
  const models = eng.loadHierarchy(lm, hierarchyDir, ['l1_act', 'l1_critic', 'l1_observe', 'l2_skill', 'l3_meta']);
  models.s0_gate = lm.loadReflex(streamDir + '/s0_gate');
  models.s2_tracker = lm.loadReflex(streamDir + '/s2_tracker');
  if (models.s0_gate.model && typeof models.s0_gate.model.setCacheSlots === 'function') models.s0_gate.model.setCacheSlots(6);
  if (models.s2_tracker.model && typeof models.s2_tracker.model.setCacheSlots === 'function') models.s2_tracker.model.setCacheSlots(6);
  return models;
}

function createClockworkStreamAgent(lm, models, mux, opts) {
  const o = opts || {};
  const gGate = buildS0GateGrammar(lm);
  const gTracker = buildS2TrackerGrammar(lm);
  const blackboard = { fallback_hex: '', hub_policy: '' };
  const stats = {
    ticks: 0,
    idleTicks: 0,
    deltasSeen: 0,
    gateIgnored: 0,
    gateTracked: 0,
    gateMsSum: 0,
    trackerCalls: 0,
    trackerMsSum: 0,
    blackboardUpdates: 0,
    l3Triggers: 0,
    l3MsSum: 0,
    l3Retries: 0,
  };

  function stepTick(tickRes) {
    stats.ticks++;
    if (!tickRes.deltas || tickRes.deltas.length === 0) {
      stats.idleTicks++;
      return { tickIdx: tickRes.tickIdx, tickMs: tickRes.tickMs, gateEvents: [], trackerEvents: [], l3Runs: [] };
    }

    const gateEvents = [];
    const trackerEvents = [];
    const l3Runs = [];

    for (const d of tickRes.deltas) {
      stats.deltasSeen++;
      const gRes = eng.runSliver(models.s0_gate, formatS0GatePrompt(d.app, d.diffSummary), gGate, 24);
      stats.gateMsSum += gRes.ms;
      const gOut = gRes.parsed || { action: 'ignore', kind: 'ui_noise' };
      gateEvents.push({ app: d.app, rev: d.rev, ms: gRes.ms, margin: gRes.margin, out: gOut, diff: d.diffSummary });

      if (gOut.kind === 'clock_tick' || gOut.kind === 'ui_noise' ||
          (gOut.action === 'ignore' && gOut.kind !== 'roster_change')) {
        stats.gateIgnored++;
        continue;
      }
      stats.gateTracked++;

      const bbText = formatBlackboard(blackboard);
      const tPrompt = formatS2TrackerPrompt(bbText, d.app, gOut.kind, d.diffSummary, d.genericView);
      const tRes = eng.runSliver(models.s2_tracker, tPrompt, gTracker, 64);
      stats.trackerCalls++;
      stats.trackerMsSum += tRes.ms;
      const tOut = tRes.parsed || { update_key: 'none', update_val: '', trigger: 'none', family: 'none', arg1: '', arg2: '' };
      trackerEvents.push({
        app: d.app, kind: gOut.kind, ms: tRes.ms, margin: tRes.margin, prefixHit: tRes.prefixHit,
        blackboardBefore: Object.assign({}, blackboard), out: tOut,
      });

      if (tOut.update_key && tOut.update_key !== 'none' && tOut.update_val) {
        blackboard[tOut.update_key] = tOut.update_val;
        stats.blackboardUpdates++;
      }

      const goal = (tOut.trigger === 'run_l3' && tOut.family && tOut.family !== 'none')
        ? synthesizeGoalFromTracker(tOut)
        : '';
      if (goal) {
        stats.l3Triggers++;
        const faultFn = (typeof o.nextFault === 'function') ? o.nextFault(tOut.family, tickRes.tickIdx) : null;
        const l3Res = eng.runLevel3Meta(lm, models, mux.controllerBus, goal, {
          useCritic: o.useCritic !== false,
          maxTurns: 8,
          maxSkillSteps: 8,
          maxRetries: 2,
          injectFault: faultFn,
        });
        // Absorb all self-induced DOM mutations into mux.revs so controller edits NEVER echo back!
        mux.absorbControllerState();
        stats.l3MsSum += l3Res.totalMs;
        stats.l3Retries += (l3Res.totalRetries || 0);
        l3Runs.push({
          tickIdx: tickRes.tickIdx,
          triggerApp: d.app,
          family: tOut.family,
          goal,
          outcome: l3Res.outcome,
          result: l3Res.result,
          retries: l3Res.totalRetries || 0,
          ms: l3Res.totalMs,
          calls: l3Res.totalCalls,
        });
        // One L3 homeostasis cycle may mutate other windows; break out of stale deltas from this tick
        break;
      }
    }

    return { tickIdx: tickRes.tickIdx, tickMs: tickRes.tickMs, gateEvents, trackerEvents, l3Runs };
  }

  return {
    blackboard,
    stats,
    stepTick,
    resetBlackboard() {
      blackboard.fallback_hex = '';
      blackboard.hub_policy = '';
    },
  };
}

module.exports = {
  GATE_ACTIONS,
  GATE_KINDS,
  BB_KEYS,
  TRACKER_TRIGGERS,
  TRACKER_FAMILIES,
  formatBlackboard,
  compactTrackerView,
  formatS0GatePrompt,
  formatS2TrackerPrompt,
  buildS0GateGrammar,
  buildS2TrackerGrammar,
  synthesizeGoalFromTracker,
  loadStreamEnsemble,
  createClockworkStreamAgent,
};
