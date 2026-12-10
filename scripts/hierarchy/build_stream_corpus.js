// Procedural high-diversity live-stream corpus builder for Wave 4:
//   s0_gate (2L):       sub-ms triage of @view --since=rN deltas (clock ticks / UI noise vs semantic mutations)
//   s2_tracker (6L+copy): stateful cross-window blackboard updater + autonomous L3 goal synthesizer
// Zero overlap with held-out FORBIDDEN benchmark literals!

'use strict';

const fs = require('fs');
const path = require('path');
const se = require('/home/j/projects/brolm/scripts/hierarchy/stream_clockwork_engine.js');

const OUT_DIR = process.argv[2] || '/home/j/projects/brolm/weights/hierarchy/stream_data';
const tpl = JSON.parse(fs.readFileSync(path.join(OUT_DIR, 'stream_templates.json'), 'utf-8'));

const FORBIDDEN = new Set([
  '(256/16)+89', '(18*14)-52', '360/15+19', '19*7+13', '25*16-75', '144/12+35',
  '105', '99', '200', '212', '43', '51', '146', '325', '47',
  '#eab308', '#1d4ed8', '#0f766e', '#38bdf8', '#15803d', '#f43f5e',
  'Seattle', 'San Francisco', 'Washington',
  'upwards arrow', 'downwards arrow', 'omega', 'north east arrow',
]);

const GOAL_A = 'Audit the math spec currently open in texteditor using calculator and repair any wrong total';
const GOAL_C = 'Reconcile the live clock world cities with the hub policy open in texteditor';

let rng = 0x13579bdf2468ace1n;
function rInt(mod) {
  rng = (rng * 6364136223846793005n + 1442695040888963407n) & 0xffffffffffffffffn;
  return Number((rng >> 16n) % BigInt(mod));
}
function pick(arr) { return arr[rInt(arr.length)]; }

function randHex() {
  const ch = '0123456789abcdef';
  for (;;) {
    let s = '#';
    for (let k = 0; k < 6; k++) s += ch[rInt(16)];
    if (!FORBIDDEN.has(s)) return s;
  }
}

function randExprAndVal() {
  for (;;) {
    const kind = rInt(4);
    let expr, val;
    if (kind === 0) { const a = 6 + rInt(34), b = 3 + rInt(15), c = 5 + rInt(70); expr = a + '*' + b + '+' + c; val = a * b + c; }
    else if (kind === 1) { const a = 11 + rInt(29), b = 4 + rInt(13), c = 7 + rInt(40); expr = '(' + a + '*' + b + ')-' + c; val = a * b - c; }
    else if (kind === 2) { const d = 3 + rInt(14), q = 6 + rInt(26), c = 5 + rInt(60); expr = '(' + (d * q) + '/' + d + ')+' + c; val = q + c; }
    else { const d = 4 + rInt(12), q = 8 + rInt(25), c = 4 + rInt(50); expr = (d * q) + '/' + d + '+' + c; val = q + c; }
    const sv = String(val);
    if (!FORBIDDEN.has(expr) && !FORBIDDEN.has(sv) && val > 15 && val < 950) return { expr, val: sv };
  }
}

function randRatio(passGate) {
  const tenths = passGate ? (45 + rInt(135)) : (11 + rInt(34));
  return (tenths / 10).toFixed(1) + ':1';
}

const TRAIN_CITIES = [
  'Chicago', 'Denver', 'Boston', 'Miami', 'Dallas', 'Atlanta', 'Houston', 'Los Angeles',
  'Paris', 'Berlin', 'Seoul', 'Madrid', 'Rome', 'Toronto', 'Austin', 'Phoenix', 'Portland', 'Sydney', 'Dublin', 'Vienna',
  'New Orleans', 'Las Vegas', 'San Diego', 'Kansas City', 'Salt Lake', 'Montreal', 'Vancouver', 'Zurich', 'Prague', 'Singapore',
];
const BASE_CITIES = ['Tokyo', 'London', 'New York'];
const TRAIN_SYMS = [
  'leftwards arrow', 'rightwards arrow', 'left right arrow', 'up down arrow',
  'north west arrow', 'south east arrow', 'south west arrow',
  'alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta', 'theta', 'kappa',
  'lambda', 'mu', 'pi', 'rho', 'sigma', 'tau', 'phi', 'chi', 'psi',
  'copyright', 'section sign', 'degree sign', 'plus-minus sign', 'black star', 'check mark', 'infinity',
];

const gateTr = [], gateVa = [];
const trkTr = [], trkVa = [];

function addGate(app, diff, obj, isVal) {
  (isVal ? gateVa : gateTr).push({ prompt: se.formatS0GatePrompt(app, diff), json: JSON.stringify(obj) });
}
function addTrk(bb, app, kind, diff, view, obj, isVal) {
  (isVal ? trkVa : trkTr).push({ prompt: se.formatS2TrackerPrompt(se.formatBlackboard(bb), app, kind, diff, view), json: JSON.stringify(obj) });
}

function pad2(n) { return n < 10 ? ('0' + n) : String(n); }
function randClockTime() { return pad2(rInt(24)) + ':' + pad2(rInt(60)) + ':' + pad2(rInt(60)); }

const docBaseDiff = (tpl.doc_edit[0] && tpl.doc_edit[0].diff) || '@view r2 +0 -0 ~3\n~ w0 "• Untitled — Text Editor"\n~ 0.16 ="TEXT"\n~ 0.17 "Ln 1, Col 1"';
const docBaseView = (tpl.doc_edit[0] && tpl.doc_edit[0].view) || tpl.views.texteditor;
const colBaseDiff = (tpl.color_change[0] && tpl.color_change[0].diff) || '@view r3 +1 -0 ~13\n+ 0.63 button "#ef4444"\n~ w0 "#EF4444 — Color Picker"\n~ 0.28 "On Light: 3.8:1"';
const colBaseView = (tpl.color_change[0] && tpl.color_change[0].view) || tpl.views.colorpicker;
const addBaseDiff = (tpl.roster_add[0] && tpl.roster_add[0].diff) || '@view r9 +6 -0 ~4\n+ 0.44 text "Chicago"\n+ 0.49 button "Remove Chicago"\n~ 0.2 "World 4"';
const addBaseView = (tpl.roster_add[0] && tpl.roster_add[0].view) || tpl.views.clock;
const remBaseDiff = (tpl.roster_remove[0] && tpl.roster_remove[0].diff) || '@view r10 +0 -6 ~4\n- 0.25-30\n~ 0.2 "World 3"';
const remBaseView = (tpl.roster_remove[0] && tpl.roster_remove[0].view) || tpl.views.clock;

function makeDocDelta(text) {
  const rev = 2 + rInt(120);
  const col = rInt(2) ? 1 : text.length + 1;
  const form = rInt(4);
  let diff;
  if (form === 0) {
    diff = docBaseDiff
      .replace(/@view r\d+/, '@view r' + rev)
      .replace(/="[^"]*"/, '="' + text + '"')
      .replace(/Ln 1, Col \d+/, 'Ln 1, Col ' + col);
  } else if (form === 1) {
    diff = '@view r' + rev + ' +0 -0 ~2\n~ 0.16 ="' + text + '"\n~ 0.17 "Ln 1, Col ' + col + '"';
  } else if (form === 2) {
    diff = '@view r' + rev + ' +0 -0 ~2\n~ 0.16 textbox@ ="' + text + '"\n~ 0.17 "Ln 1, Col ' + col + '"';
  } else {
    diff = '@view r' + rev + ' +0 -3 ~3\n~ 0.16 textbox@ ="' + text + '"\n- 0.38-40\n~ 0.17 "Ln 1, Col ' + col + '"';
  }
  let view = docBaseView
    .replace(/Editor="[^"]*"/, 'Editor="' + text + '"')
    .replace(/Ln 1, Col \d+/, 'Ln 1, Col ' + col);
  if (rInt(2) === 0 && view.indexOf('ACTIVE: "Word Wrap"') < 0) {
    view = view.replace('CONTROLS:', 'ACTIVE: "Word Wrap"\nCONTROLS:');
  }
  return { diff, view };
}

function makeColorDelta(hx, onL, onD) {
  const rev = 3 + rInt(80);
  const diff = colBaseDiff
    .replace(/@view r\d+/, '@view r' + rev)
    .replace(/#[0-9A-Fa-f]{6}/g, m => (m === m.toLowerCase() ? hx.toLowerCase() : hx.toUpperCase()))
    .replace(/On Light: [0-9.]+:1/, 'On Light: ' + onL)
    .replace(/On Dark: [0-9.]+:1/, 'On Dark: ' + onD);
  let view = colBaseView
    .replace(/#[0-9A-Fa-f]{6}/g, m => (m === m.toLowerCase() ? hx.toLowerCase() : hx.toUpperCase()))
    .replace(/HEX value="[^"]*"/, 'HEX value="' + hx + '"')
    .replace(/On Light: [0-9.]+:1/, 'On Light: ' + onL)
    .replace(/On Dark: [0-9.]+:1/, 'On Dark: ' + onD);
  if (rInt(5) === 0) {
    view = view.replace('"HSV Plane"', '"Oklch Plane"');
  }
  return { diff, view };
}

// 1. Benign 1 Hz clock ticks (400 samples — MUST be 100% ignored!)
for (let i = 0; i < 400; i++) {
  const isVal = i >= 375;
  const rev = 2 + rInt(400);
  const t1 = randClockTime();
  const baseTick = tpl.clock_ticks.length ? tpl.clock_ticks[i % tpl.clock_ticks.length] : '@view r2 +0 -0 ~2\n~ 0.10 "11:42:01"\n~ 0.38 "11:42:01"';
  const diff = baseTick.replace(/@view r\d+/, '@view r' + rev).replace(/\d\d:\d\d:\d\d/g, t1);
  addGate('clock', diff, { action: 'ignore', kind: 'clock_tick' }, isVal);
}

// 2. Benign UI focus / mode / view noise across all 5 apps (320 samples — MUST be ignored!)
for (let i = 0; i < 320; i++) {
  const isVal = i >= 300;
  const rev = 2 + rInt(200);
  if (tpl.ui_noise.length && i % 2 === 0) {
    const item = tpl.ui_noise[i % tpl.ui_noise.length];
    const diff = item.diff.replace(/@view r\d+/, '@view r' + rev);
    addGate(item.app, diff, { action: 'ignore', kind: 'ui_noise' }, isVal);
  } else {
    const app = pick(['calculator', 'charmap', 'clock', 'colorpicker', 'texteditor']);
    const h1 = '0.' + (2 + rInt(35));
    const h2 = '0.' + (2 + rInt(35));
    const diff = '@view r' + rev + ' +0 -0 ~2\n~ ' + h1 + ' button*@\n~ ' + h2 + ' textbox -@';
    addGate(app, diff, { action: 'ignore', kind: 'ui_noise' }, isVal);
  }
}

// 3. Family A Stream: texteditor Spec: <expr> => Total: <num> -> track doc_edit -> trigger math_audit (260 samples)
for (let i = 0; i < 260; i++) {
  const isVal = i >= 246;
  const { expr, val } = randExprAndVal();
  const num = (i % 3 === 0) ? val : String(Math.max(10, parseInt(val, 10) + (i % 2 ? 7 : -6)));
  const doc = 'Spec: ' + expr + ' => Total: ' + num;
  const { diff, view } = makeDocDelta(doc);
  addGate('texteditor', diff, { action: 'track', kind: 'doc_edit' }, isVal);
  const bb = {
    fallback_hex: (i % 2 === 0) ? randHex() : '',
    hub_policy: (i % 3 === 0) ? ('Require ' + pick(TRAIN_CITIES) + ' | Retire ' + pick(BASE_CITIES)) : '',
  };
  addTrk(bb, 'texteditor', 'doc_edit', diff, view, {
    update_key: 'none', update_val: '', trigger: 'run_l3', family: 'math_audit', arg1: '', arg2: '',
  }, isVal);
}

// 4. Family B Stream (2-stage cross-tick fusion!):
//    Stage 4A: texteditor ThemePolicy: fallback <fb_hex> -> quietly update blackboard (trigger='none')
//    Stage 4B: colorpicker color_change <prim_hex> -> fuse <prim_hex> + blackboard.fallback_hex -> trigger wcag_gate!
for (let i = 0; i < 320; i++) {
  const isVal = i >= 302;
  const fb = randHex();
  const prim = randHex();
  const polDoc = 'ThemePolicy: fallback ' + fb;
  const dPol = makeDocDelta(polDoc);
  addGate('texteditor', dPol.diff, { action: 'track', kind: 'doc_edit' }, isVal);
  const priorBb = {
    fallback_hex: (i % 2 === 0 ? randHex() : ''),
    hub_policy: (i % 3 === 0 ? ('Require ' + pick(TRAIN_CITIES) + ' | Retire ' + pick(BASE_CITIES)) : ''),
  };
  addTrk(priorBb, 'texteditor', 'doc_edit', dPol.diff, dPol.view, {
    update_key: 'fallback_hex', update_val: fb, trigger: 'none', family: 'none', arg1: '', arg2: '',
  }, isVal);

  const onL = randRatio(i % 2 === 0);
  const onD = randRatio(i % 2 !== 0);
  const dCol = makeColorDelta(prim, onL, onD);
  addGate('colorpicker', dCol.diff, { action: 'track', kind: 'color_change' }, isVal);
  const colKind = (i % 7 === 0) ? 'tool_change' : 'color_change';
  const hasFb = (i % 5 !== 0);
  if (hasFb) {
    addTrk({ fallback_hex: fb, hub_policy: (i % 4 === 0 ? 'Require ' + pick(TRAIN_CITIES) + ' | Retire London' : '') },
      'colorpicker', colKind, dCol.diff, dCol.view, {
        update_key: 'none', update_val: '', trigger: 'run_l3', family: 'wcag_gate', arg1: prim, arg2: fb,
      }, isVal);
  } else {
    addTrk({ fallback_hex: '', hub_policy: '' }, 'colorpicker', colKind, dCol.diff, dCol.view, {
      update_key: 'none', update_val: '', trigger: 'none', family: 'none', arg1: '', arg2: '',
    }, isVal);
  }
}

// 5. Family C Stream (2-stage cross-tick homeostasis!):
//    Stage 5A: texteditor Hub Policy: Require <req> | Retire <ret> -> update blackboard.hub_policy + trigger roster_sync
//    Stage 5B: external clock roster_change while blackboard.hub_policy active -> trigger roster_sync!
for (let i = 0; i < 260; i++) {
  const isVal = i >= 246;
  const req = TRAIN_CITIES[i % TRAIN_CITIES.length];
  const ret = BASE_CITIES[i % BASE_CITIES.length];
  const polVal = 'Require ' + req + ' | Retire ' + ret;
  const doc = 'Hub Policy: ' + polVal;
  const dDoc = makeDocDelta(doc);
  addGate('texteditor', dDoc.diff, { action: 'track', kind: 'doc_edit' }, isVal);
  const priorHub = (i % 2 === 0) ? ('Require ' + pick(TRAIN_CITIES) + ' | Retire ' + pick(BASE_CITIES)) : '';
  addTrk({ fallback_hex: (i % 2 ? randHex() : ''), hub_policy: priorHub }, 'texteditor', 'doc_edit', dDoc.diff, dDoc.view, {
    update_key: 'hub_policy', update_val: polVal, trigger: 'run_l3', family: 'roster_sync', arg1: '', arg2: '',
  }, isVal);

  const isAdd = (i % 2 === 0);
  const rev = 4 + rInt(90);
  const rDiff = (isAdd ? addBaseDiff : remBaseDiff)
    .replace(/@view r\d+/, '@view r' + rev)
    .replace(/Chicago/g, req).replace(/London/g, ret);
  const rView = (isAdd ? addBaseView : remBaseView).replace(/Chicago/g, req);
  addGate('clock', rDiff, { action: 'track', kind: 'roster_change' }, isVal);
  if (i % 5 !== 0) {
    addTrk({ fallback_hex: (i % 3 ? randHex() : ''), hub_policy: polVal }, 'clock', 'roster_change', rDiff, rView, {
      update_key: 'none', update_val: '', trigger: 'run_l3', family: 'roster_sync', arg1: '', arg2: '',
    }, isVal);
  } else {
    addTrk({ fallback_hex: '', hub_policy: '' }, 'clock', 'roster_change', rDiff, rView, {
      update_key: 'none', update_val: '', trigger: 'none', family: 'none', arg1: '', arg2: '',
    }, isVal);
  }
}

// 6. Family D Stream: texteditor CardSpec: symbol '<sym>' | prog <expr> -> trigger synth_card (280 samples)
for (let i = 0; i < 280; i++) {
  const isVal = i >= 264;
  const sym = TRAIN_SYMS[i % TRAIN_SYMS.length];
  const { expr } = randExprAndVal();
  const doc = "CardSpec: symbol '" + sym + "' | prog " + expr;
  const { diff, view } = makeDocDelta(doc);
  addGate('texteditor', diff, { action: 'track', kind: 'doc_edit' }, isVal);
  addTrk({ fallback_hex: (i % 2 ? randHex() : ''), hub_policy: (i % 3 ? '' : 'Require Chicago | Retire London') },
    'texteditor', 'doc_edit', diff, view, {
      update_key: 'none', update_val: '', trigger: 'run_l3', family: 'synth_card', arg1: sym, arg2: expr,
    }, isVal);
}

// 7. Benign non-policy doc_edits & tool_change deltas -> trigger='none' (prevents false wakes & self-loops!)
const benignDocs = [
  'Notes: quarterly sync moved to Friday',
  'Notes: sprint review moved to 2pm',
  'TODO: review pull request #412',
  'Theme: #047857 (5.4:1)',
  'Theme: #1e3a8a (9.8:1)',
  'Glyph: U+2190 | Hex: HEX 5F',
  'Glyph: U+03B1 | Hex: HEX 2A',
  'Draft: remember to check build status',
  'Draft: finalize release notes before noon',
];
for (let i = 0; i < 320; i++) {
  const isVal = i >= 302;
  const doc = benignDocs[i % benignDocs.length]
    .replace('#047857', randHex())
    .replace('5.4:1', randRatio(true));
  const { diff, view } = makeDocDelta(doc);
  addGate('texteditor', diff, { action: 'track', kind: 'doc_edit' }, isVal);
  addTrk({ fallback_hex: (i % 2 ? randHex() : ''), hub_policy: (i % 3 ? 'Require Chicago | Retire London' : '') },
    'texteditor', 'doc_edit', diff, view, {
      update_key: 'none', update_val: '', trigger: 'none', family: 'none', arg1: '', arg2: '',
    }, isVal);
}
for (let i = 0; i < 120; i++) {
  const isVal = i >= 112;
  const tc = tpl.tool_change.length ? tpl.tool_change[i % tpl.tool_change.length]
    : { app: 'calculator', diff: '@view r5 +0 -0 ~2\n~ 0.10 ="100"', view: tpl.views.calculator };
  const diff = tc.diff.replace(/@view r\d+/, '@view r' + (3 + rInt(90)));
  addGate(tc.app, diff, { action: 'track', kind: 'tool_change' }, isVal);
  addTrk({ fallback_hex: randHex(), hub_policy: '' }, tc.app, 'tool_change', diff, tc.view, {
    update_key: 'none', update_val: '', trigger: 'none', family: 'none', arg1: '', arg2: '',
  }, isVal);
}

function appendJsonl(nm, tr, va) {
  if (tr.length) fs.appendFileSync(path.join(OUT_DIR, nm + '_train.jsonl'), tr.map(x => JSON.stringify(x)).join('\n') + '\n');
  if (va.length) fs.appendFileSync(path.join(OUT_DIR, nm + '_val.jsonl'), va.map(x => JSON.stringify(x)).join('\n') + '\n');
}

appendJsonl('s0_gate', gateTr, gateVa);
appendJsonl('s2_tracker', trkTr, trkVa);

const entitySet = new Set();
for (const c of TRAIN_CITIES) { for (const p of c.split(/\s+/)) if (p.length >= 3) entitySet.add(p); }
for (const s of TRAIN_SYMS) { for (const p of s.split(/\s+/)) if (p.length >= 3) entitySet.add(p); }
fs.writeFileSync(path.join(OUT_DIR, 'stream_entity_strings.json'), JSON.stringify(Array.from(entitySet), null, 2));

console.log('[build-stream-corpus] wrote rows: s0_gate=' + gateTr.length + '/' + gateVa.length +
  ' s2_tracker=' + trkTr.length + '/' + trkVa.length);
