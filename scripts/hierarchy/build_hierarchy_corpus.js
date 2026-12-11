// Procedural high-diversity literal-copying & multi-branch synthesis corpus builder.
// Uses real captured @view templates from view_templates.json so 6L (l1_observe, l2_skill)
// and 8L (l3_meta, flat_8l) models form general token-copying and branching circuits
// with ZERO overlap against held-out benchmark literals!

'use strict';

const fs = require('fs');
const path = require('path');
const eng = require('/home/j/projects/brolm/scripts/hierarchy/three_level_engine.js');

const OUT_DIR = process.argv[2] || '/home/j/projects/brolm/weights/hierarchy/data';
const tpl = JSON.parse(fs.readFileSync(path.join(OUT_DIR, 'view_templates.json'), 'utf-8'));

// Strictly held-out literals — NEVER permitted in any training sample!
const FORBIDDEN = new Set([
  '(256/16)+89', '(18*14)-52', '360/15+19', '19*7+13', '25*16-75', '144/12+35',
  '105', '99', '200', '212', '43', '51', '146', '325', '47',
  'HEX 92', 'HEX 145', 'HEX 2F', 'HEX 69',
  '#eab308', '#1d4ed8', '#0f766e', '#38bdf8', '#15803d', '#f43f5e',
  'Seattle', 'San Francisco', 'Washington',
  'upwards arrow', 'downwards arrow', 'omega', 'north east arrow',
  'U+2191', 'U+2193', 'U+03A9', 'U+03C9', 'U+2197',
]);

let rng = 0x9e3779b97f4a7c15n;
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
    if (kind === 0) {
      const a = 6 + rInt(34), b = 3 + rInt(15), c = 5 + rInt(70);
      expr = a + '*' + b + '+' + c; val = a * b + c;
    } else if (kind === 1) {
      const a = 11 + rInt(29), b = 4 + rInt(13), c = 7 + rInt(40);
      expr = '(' + a + '*' + b + ')-' + c; val = a * b - c;
    } else if (kind === 2) {
      const d = 3 + rInt(14), q = 6 + rInt(26), c = 5 + rInt(60);
      expr = '(' + (d * q) + '/' + d + ')+' + c; val = q + c;
    } else {
      const d = 4 + rInt(12), q = 8 + rInt(25), c = 4 + rInt(50);
      expr = (d * q) + '/' + d + '+' + c; val = q + c;
    }
    const sv = String(val);
    const hx = 'HEX ' + val.toString(16).toUpperCase();
    if (!FORBIDDEN.has(expr) && !FORBIDDEN.has(sv) && !FORBIDDEN.has(hx) && val > 15 && val < 950) {
      return { expr, val: sv, hex: hx, dec: 'DEC ' + sv };
    }
  }
}

function randWrongVal(actualStr) {
  const a = parseInt(actualStr, 10);
  for (;;) {
    const close = (rInt(2) === 0);
    const delta = (rInt(2) ? 1 : -1) * (close ? (1 + rInt(9)) : (10 + rInt(30)));
    const w = String(Math.max(10, a + delta));
    if (w !== actualStr && !FORBIDDEN.has(w)) return w;
  }
}

function randRatio(passGate) {
  // WCAG 4.5:1 boundary: failing ratios 1.1..4.4, passing ratios 4.5..18.9
  const tenths = passGate ? (45 + rInt(135)) : (11 + rInt(34));
  return (tenths / 10).toFixed(1) + ':1';
}

const TRAIN_CITIES = [
  'Chicago', 'Denver', 'Boston', 'Miami', 'Dallas', 'Atlanta', 'Houston', 'Los Angeles',
  'Paris', 'Berlin', 'Seoul', 'Madrid', 'Rome', 'Toronto', 'Austin', 'Phoenix', 'Portland', 'Sydney', 'Dublin', 'Vienna',
  'New Orleans', 'Las Vegas', 'San Diego', 'Kansas City', 'Salt Lake', 'Buenos Aires',
  'Montreal', 'Vancouver', 'Calgary', 'Ottawa', 'Lisbon', 'Brussels', 'Zurich', 'Geneva',
  'Prague', 'Warsaw', 'Athens', 'Cairo', 'Nairobi', 'Mumbai', 'Bangkok', 'Singapore',
  'Manila', 'Auckland', 'Santiago', 'Lima', 'Bogota', 'San Jose', 'St. Louis', 'St. Paul', 'Portland, O.R.', 'Halifax, N.S.',
];
const BASE_CITIES = ['Tokyo', 'London', 'New York'];
const TRAIN_SYMS = [
  ['leftwards arrow', 'U+2190', '←'],
  ['rightwards arrow', 'U+2192', '→'],
  ['left right arrow', 'U+2194', '↔'],
  ['up down arrow', 'U+2195', '↕'],
  ['north west arrow', 'U+2196', '↖'],
  ['south east arrow', 'U+2198', '↘'],
  ['south west arrow', 'U+2199', '↙'],
  ['alpha', 'U+03B1', 'α'],
  ['beta', 'U+03B2', 'β'],
  ['gamma', 'U+03B3', 'γ'],
  ['delta', 'U+03B4', 'δ'],
  ['epsilon', 'U+03B5', 'ε'],
  ['zeta', 'U+03B6', 'ζ'],
  ['eta', 'U+03B7', 'η'],
  ['theta', 'U+03B8', 'θ'],
  ['kappa', 'U+03BA', 'κ'],
  ['lambda', 'U+03BB', 'λ'],
  ['mu', 'U+03BC', 'μ'],
  ['pi', 'U+03C0', 'π'],
  ['rho', 'U+03C1', 'ρ'],
  ['sigma', 'U+03C3', 'σ'],
  ['tau', 'U+03C4', 'τ'],
  ['phi', 'U+03C6', 'φ'],
  ['chi', 'U+03C7', 'χ'],
  ['psi', 'U+03C8', 'ψ'],
  ['copyright', 'U+00A9', '©'],
  ['section sign', 'U+00A7', '§'],
  ['degree sign', 'U+00B0', '°'],
  ['plus-minus sign', 'U+00B1', '±'],
  ['black star', 'U+2605', '★'],
  ['check mark', 'U+2713', '✓'],
  ['infinity', 'U+221E', '∞'],
  ['not equal to', 'U+2260', '≠'],
  // Multi-subword single-word symbols (disjoint from FORBIDDEN) so l3_meta never learns a 1-token shortcut
  ['omicron', 'U+03BF', 'ο'],
  ['upsilon', 'U+03C5', 'υ'],
  ['iota', 'U+03B9', 'ι'],
  ['pilcrow', 'U+00B6', '¶'],
  ['lozenge', 'U+25CA', '◊'],
  ['dagger', 'U+2020', '†'],
  ['bullet', 'U+2022', '•'],
  ['tilde', 'U+007E', '~'],
  ['caret', 'U+2038', '‸'],
  ['macron', 'U+00AF', '¯'],
  ['cedilla', 'U+00B8', '¸'],
  ['diaeresis', 'U+00A8', '¨'],
  ['ampersand', 'U+0026', '&'],
  ['asterisk', 'U+002A', '*'],
  ['trademark', 'U+2122', '™'],
  ['per mille', 'U+2030', '‰'],
];

const obsTr = [], obsVa = [];
const skTr = [], skVa = [];
const metaTr = [], metaVa = [];
const flatTr = [], flatVa = [];

function addObs(app, view, query, obj, isVal) {
  (isVal ? obsVa : obsTr).push({ prompt: eng.formatL1ObservePrompt(app, view, query), json: JSON.stringify(obj) });
}
function addSkill(app, view, hist, task, obj, isVal) {
  (isVal ? skVa : skTr).push({ prompt: eng.formatL2SkillPrompt(app, view, hist, task), json: JSON.stringify(obj) });
}
function addMeta(goal, reps, obj, isVal) {
  (isVal ? metaVa : metaTr).push({ prompt: eng.formatL3MetaPrompt(goal, reps), json: JSON.stringify(obj) });
}
function addFlat(goal, multiView, hist, obj, isVal) {
  (isVal ? flatVa : flatTr).push({ prompt: eng.formatFlatPrompt(goal, multiView, hist), json: JSON.stringify(obj) });
}

// ── 1. High-Diversity Literal-Copy Augmentation for l1_observe (6L) & l2_skill (6L) ──

const calcInitV = tpl.calculator.initial;
const calcSciV = tpl.calculator.sciDone;
const calcProgV = tpl.calculator.progDone;
const cpInitV = tpl.colorpicker.initial;
const cpChkV = tpl.colorpicker.checked;
const cpPalV = tpl.colorpicker.savedPal;
const clkInitV = tpl.clock.initial;
const cmInitV = tpl.charmap.initial;
const cmDoneV = tpl.charmap.lookedUp;
const edInitV = tpl.texteditor.initial;
const edPopV = tpl.texteditor.populated;

function makeCalcSciView(ex, val) {
  return calcSciV
    .replace(/Expression="[^"]*"/, 'Expression="' + val + '"')
    .replace(/Ans = [^\s|]+/, 'Ans = ' + val)
    .replace(/12\*8\+4 = 100/g, ex + ' = ' + val);
}
function makeCalcProgView(ex, decVal, hexStr) {
  return calcProgV
    .replace(/Expression="[^"]*"/, 'Expression="' + decVal + '"')
    .replace(/HEX [0-9A-F]+/, hexStr)
    .replace(/DEC \d+/, 'DEC ' + decVal)
    .replace(/14\*6\+11 = 95/g, ex + ' = ' + decVal);
}
function makeColorView(hx, onLight, onDark) {
  return cpChkV
    .replace(/#[0-9A-Fa-f]{6}/g, hx.toUpperCase())
    .replace(/HEX value="[^"]*"/, 'HEX value="' + hx + '"')
    .replace(/On Light: [0-9.]+:1/, 'On Light: ' + onLight)
    .replace(/On Dark: [0-9.]+:1/, 'On Dark: ' + onDark);
}
function makeClockView(cities, statusText) {
  const q = s => '"' + s + '"';
  const countries = ['Japan', 'United Kingdom', 'United States', 'France', 'Germany', 'Canada'];
  const offsets = ['+15 h', '+6 h', '+1 h', '+7 h', '+8 h', '-2 h'];
  const times = ['18:22', '09:22', '04:22', '10:22', '11:22', '01:22'];
  const txtItems = ['World', 'Clocks', 'LOCAL TIME', 'Thu, Dec 10', '03:22:30', 'WORLD CITIES'];
  const btnItems = ['Add City…', 'World ' + cities.length, 'Alarms', 'Timers', 'Stopwatch'];
  for (let i = 0; i < cities.length; i++) {
    const c = cities[i];
    const hasToday = (i === 0) || (offsets[i % offsets.length][0] === '+' && (i % 2 === 1));
    if (hasToday) txtItems.push(c, countries[i % countries.length], 'Today', offsets[i % offsets.length], times[i % times.length]);
    else txtItems.push(c, countries[i % countries.length], offsets[i % offsets.length], times[i % times.length]);
    if (i > 0) btnItems.push('Move ' + c + ' up');
    if (i + 1 < cities.length) btnItems.push('Move ' + c + ' down');
    btnItems.push('Remove ' + c);
  }
  txtItems.push(cities.length + ' world cities');
  if (statusText) btnItems.push('Dismiss');
  return 'WIN: helm.clock "World — Clocks"\n' +
    (statusText ? 'STATUS: "' + statusText + '"\n' : '') +
    'ACTIVE: "World ' + cities.length + '"\nTEXT: ' +
    txtItems.slice(0, 28).map(q).join(' | ') + '\nBTNS: ' + btnItems.slice(0, 28).map(q).join(' | ');
}
function makeCharmapView(sym, cp, ch) {
  return cmDoneV
    .replace(/Search characters="[^"]*"/, 'Search characters="' + sym + '"')
    .replace(/Copy Buffer="[^"]*"/, 'Copy Buffer="' + ch + '"')
    .replace(/U\+[0-9A-F]{4,5}/g, cp);
}
function makeEditorView(txt, variant) {
  const v = (variant != null ? variant : rInt(4));
  const col = (v === 0) ? 1 : (txt.length + 1);
  if (v === 3) {
    return edPopV.replace(/Editor="[^"]*"/, 'Editor="' + txt + '"')
      .replace(/Ln 1, Col \d+/, 'Ln 1, Col ' + col);
  }
  let base = edInitV
    .replace('"Untitled — Text Editor"', '"• Untitled — Text Editor"')
    .replace(/Editor="[^"]*"/, 'Editor="' + txt + '"')
    .replace(/Ln 1, Col \d+/, 'Ln 1, Col ' + col);
  if (v === 2) base = base.replace('\nFIELDS:', '\nACTIVE: "Word Wrap"\nFIELDS:');
  return base;
}

// 1A. Calculator Scientific & Programmer copy curriculum (280 diverse expressions + dirty prior history!)
for (let i = 0; i < 280; i++) {
  const isVal = i >= 266;
  const { expr, val, hex, dec } = randExprAndVal();
  const prior = randExprAndVal();
  const dirtyStart = ((i & 2) !== 0)
    ? makeCalcSciView(prior.expr, prior.val).replace('1 in history', (2 + rInt(6)) + ' in history')
    : calcInitV;
  if (i % 2 === 0) {
    const task = 'Evaluate ' + expr + ' in Scientific mode';
    const doneV = makeCalcSciView(expr, val);
    addObs('calculator', doneV, 'Read computed answer', { primary: val, secondary: '1 in history', items: [], mode: 'Scientific' }, isVal);
    addSkill('calculator', dirtyStart, [], task, { kind: 'act', op: 'click', target: 'Scientific', val: '', query: '' }, isVal);
    addSkill('calculator', calcSciV.replace(/Expression="[^"]*"/, 'Expression=""'), ['1: click "Scientific" -> ok'], task,
      { kind: 'act', op: 'set', target: 'Expression', val: expr, query: '' }, isVal);
    addSkill('calculator', calcSciV.replace(/Expression="[^"]*"/, 'Expression="' + expr + '"'),
      ['1: click "Scientific" -> ok', '2: set "Expression" "' + expr + '" -> ok'], task,
      { kind: 'act', op: 'key', target: 'Expression', val: 'Enter', query: '' }, isVal);
    addSkill('calculator', doneV,
      ['1: click "Scientific" -> ok', '2: set "Expression" "' + expr + '" -> ok', '3: key "Expression" "Enter" -> ok'], task,
      { kind: 'done', op: 'none', target: '', val: '', query: 'Read computed answer' }, isVal);
  } else {
    const task = 'Evaluate ' + expr + ' in Programmer mode';
    const doneV = makeCalcProgView(expr, val, hex);
    addObs('calculator', doneV, 'Read programmer hex', { primary: hex, secondary: dec, items: [], mode: 'Programmer' }, isVal);
    addSkill('calculator', dirtyStart, [], task, { kind: 'act', op: 'click', target: 'Programmer', val: '', query: '' }, isVal);
    addSkill('calculator', calcProgV.replace(/Expression="[^"]*"/, 'Expression=""'), ['1: click "Programmer" -> ok'], task,
      { kind: 'act', op: 'set', target: 'Expression', val: expr, query: '' }, isVal);
    addSkill('calculator', calcProgV.replace(/Expression="[^"]*"/, 'Expression="' + expr + '"'),
      ['1: click "Programmer" -> ok', '2: set "Expression" "' + expr + '" -> ok'], task,
      { kind: 'act', op: 'key', target: 'Expression', val: 'Enter', query: '' }, isVal);
    addSkill('calculator', doneV,
      ['1: click "Programmer" -> ok', '2: set "Expression" "' + expr + '" -> ok', '3: key "Expression" "Enter" -> ok'], task,
      { kind: 'done', op: 'none', target: '', val: '', query: 'Read programmer hex' }, isVal);
  }
}

// 1B. Colorpicker WCAG contrast copy curriculum (220 diverse hex codes & live ratios!)
for (let i = 0; i < 220; i++) {
  const isVal = i >= 210;
  const hx = randHex();
  const onL = randRatio(i % 2 === 0);
  const onD = randRatio(i % 2 !== 0);
  const doneV = makeColorView(hx, onL, onD);
  const task = 'Check contrast of ' + hx;
  const startV = (i % 2 === 1) ? makeColorView(randHex(), randRatio(false), randRatio(true)) : cpInitV;
  addObs('colorpicker', doneV, 'Read On Light contrast', { primary: onL, secondary: onD, items: [hx], mode: 'Picker' }, isVal);
  addSkill('colorpicker', startV, [], task, { kind: 'act', op: 'set', target: 'HEX value', val: hx, query: '' }, isVal);
  addSkill('colorpicker', startV.replace(/HEX value="[^"]*"/, 'HEX value="' + hx + '"'),
    ['1: set "HEX value" "' + hx + '" -> ok'], task,
    { kind: 'act', op: 'key', target: 'HEX value', val: 'Enter', query: '' }, isVal);
  addSkill('colorpicker', doneV,
    ['1: set "HEX value" "' + hx + '" -> ok', '2: key "HEX value" "Enter" -> ok'], task,
    { kind: 'done', op: 'none', target: '', val: '', query: 'Read On Light contrast' }, isVal);
  if (i % 4 === 0) {
    const palV = cpPalV
      .replace(/Added #[0-9A-Fa-f]{6}/g, 'Added ' + hx.toLowerCase())
      .replace(/#[0-9A-Fa-f]{6}/g, m => (m === m.toLowerCase() ? hx.toLowerCase() : hx.toUpperCase()));
    addObs('colorpicker', palV, 'Read saved color', { primary: hx.toLowerCase(), secondary: 'Palettes', items: [], mode: 'Palettes' }, isVal);
    const sTask = 'Save current color to palette';
    addSkill('colorpicker', doneV, [], sTask, { kind: 'act', op: 'click', target: 'Save to Palette', val: '', query: '' }, isVal);
    addSkill('colorpicker', doneV, ['1: click "Save to Palette" -> ok'], sTask,
      { kind: 'act', op: 'click', target: 'Palettes', val: '', query: '' }, isVal);
    addSkill('colorpicker', palV, ['1: click "Save to Palette" -> ok', '2: click "Palettes" -> ok'], sTask,
      { kind: 'done', op: 'none', target: '', val: '', query: 'Read saved color' }, isVal);
  }
}

// 1C. Clock city inspect / add / remove copy curriculum (208 diverse rosters!)
for (let i = 0; i < 208; i++) {
  const isVal = i >= 196;
  const req = TRAIN_CITIES[i % TRAIN_CITIES.length];
  const ret = BASE_CITIES[i % BASE_CITIES.length];
  const rosterBefore = BASE_CITIES.slice();
  const rosterAdded = BASE_CITIES.concat([req]);
  const rosterSabotaged = BASE_CITIES.filter(c => c !== ret).concat([req, ret]);
  const rosterFinal = rosterAdded.filter(c => c !== ret);
  const vBefore = makeClockView(rosterBefore);
  const vAdded = makeClockView(rosterAdded, i % 2 === 0 ? 'Added ' + req : '');
  const vSab = makeClockView(rosterSabotaged, i % 2 === 0 ? 'Added ' + ret : '');
  const vFinal = makeClockView(rosterFinal);

  addObs('clock', vBefore, 'Read world cities', { primary: '3 world cities', secondary: 'World', items: rosterBefore, mode: 'World' }, isVal);
  addObs('clock', vAdded, 'Read world cities', { primary: '4 world cities', secondary: 'World', items: rosterAdded, mode: 'World' }, isVal);
  addObs('clock', vSab, 'Read world cities', { primary: '4 world cities', secondary: 'World', items: rosterSabotaged, mode: 'World' }, isVal);
  addObs('clock', vFinal, 'Read world cities', { primary: '3 world cities', secondary: 'World', items: rosterFinal, mode: 'World' }, isVal);
  addSkill('clock', vBefore, [], 'Inspect world cities', { kind: 'done', op: 'none', target: '', val: '', query: 'Read world cities' }, isVal);
  addSkill('clock', i % 2 === 0 ? vSab : vAdded, [], 'Inspect world cities', { kind: 'done', op: 'none', target: '', val: '', query: 'Read world cities' }, isVal);

  const addTask = 'Add ' + req + ' to world cities';
  const dlgOpen = 'WIN: helm.clock "World — Clocks"\nDLG: "Add World City"\nACTIVE: "World 3"\nFIELDS: Search city, country, or timezone…=""\nBTNS: "Cancel" | "Add" | "Add City…" | "World 3"';
  const dlgFilt = 'WIN: helm.clock "World — Clocks"\nDLG: "Add World City"\nACTIVE: "World 3"\nFIELDS: Search city, country, or timezone…="' + req + '"\nBTNS: "' + req + ', Country 10:00" | "Cancel" | "Add" | "Add City…"';
  addSkill('clock', vBefore, [], addTask, { kind: 'act', op: 'click', target: 'Add City', val: '', query: '' }, isVal);
  addSkill('clock', dlgOpen, ['1: click "Add City" -> ok'], addTask, { kind: 'act', op: 'set', target: 'Search city', val: req, query: '' }, isVal);
  addSkill('clock', dlgFilt, ['1: click "Add City" -> ok', '2: set "Search city" "' + req + '" -> ok'], addTask,
    { kind: 'act', op: 'click', target: req, val: '', query: '' }, isVal);
  addSkill('clock', dlgFilt, ['1: click "Add City" -> ok', '2: set "Search city" "' + req + '" -> ok', '3: click "' + req + '" -> ok'], addTask,
    { kind: 'act', op: 'click', target: 'Add', val: '', query: '' }, isVal);
  addSkill('clock', vAdded, ['1: click "Add City" -> ok', '2: set "Search city" "' + req + '" -> ok', '3: click "' + req + '" -> ok', '4: click "Add" -> ok'], addTask,
    { kind: 'done', op: 'none', target: '', val: '', query: 'Read world cities' }, isVal);

  const remTask = 'Remove ' + ret + ' from world cities';
  addSkill('clock', i % 2 === 0 ? vSab : vAdded, [], remTask, { kind: 'act', op: 'click', target: 'Remove ' + ret, val: '', query: '' }, isVal);
  addSkill('clock', vFinal, ['1: click "Remove ' + ret + '" -> ok'], remTask,
    { kind: 'done', op: 'none', target: '', val: '', query: 'Read world cities' }, isVal);
}

// 1D. Charmap lookup copy curriculum (240 samples covering all multi-subword symbols!)
for (let i = 0; i < 240; i++) {
  const isVal = i >= 226;
  const [sym, cp, ch] = TRAIN_SYMS[i % TRAIN_SYMS.length];
  const doneV = makeCharmapView(sym, cp, ch);
  const task = 'Lookup codepoint for ' + sym;
  addObs('charmap', doneV, 'Read unicode codepoint', { primary: cp, secondary: '1 char', items: [], mode: 'Grid View' }, isVal);
  addSkill('charmap', cmInitV, [], task, { kind: 'act', op: 'set', target: 'Search characters', val: sym, query: '' }, isVal);
  addSkill('charmap', doneV.replace('1 char', '0 chars'), ['1: set "Search characters" "' + sym + '" -> ok'], task,
    { kind: 'act', op: 'click', target: 'Append to Buffer', val: '', query: '' }, isVal);
  addSkill('charmap', doneV, ['1: set "Search characters" "' + sym + '" -> ok', '2: click "Append to Buffer" -> ok'], task,
    { kind: 'done', op: 'none', target: '', val: '', query: 'Read unicode codepoint' }, isVal);
}

// 1E. TextEditor inspect, write, write+wrap, replace+close copy curriculum (240 samples!)
for (let i = 0; i < 240; i++) {
  const isVal = i >= 228;
  const kind = i % 4;
  if (kind === 0) {
    const { expr, val } = randExprAndVal();
    const wrong = randWrongVal(val);
    const doc = 'Spec: ' + expr + ' => Total: ' + wrong;
    const fixed = 'Spec: ' + expr + ' => Total: ' + val;
    const vDoc = makeEditorView(doc);
    const vFixed = makeEditorView(fixed);
    addObs('texteditor', vDoc, 'Read editor text', { primary: doc, secondary: 'Ln 1, Col 1', items: [], mode: 'Editor' }, isVal);
    addSkill('texteditor', vDoc, [], 'Inspect open document', { kind: 'done', op: 'none', target: '', val: '', query: 'Read editor text' }, isVal);
    const rTask = 'Replace "' + wrong + '" with "' + val + '" and close Find';
    const findBtns = ' | "Match Case" | "Whole Word" | "Regular Expression" | "Previous Match" | "Next Match" | "Close Find" | "Replace" | "Replace All"';
    const withFindBtns = v => v.replace(' | "Spaces: 4"', findBtns + ' | "Spaces: 4"');
    const vFind0 = withFindBtns(vDoc.replace(/FIELDS: Editor="[^"]*"/, 'FIELDS: Find="" ; Replace with="" ; Editor="' + doc + '"'));
    const vFind1 = withFindBtns(vDoc.replace(/FIELDS: Editor="[^"]*"/, 'FIELDS: Find="' + wrong + '" ; Replace with="" ; Editor="' + doc + '"'));
    const vFind2 = withFindBtns(vDoc.replace(/FIELDS: Editor="[^"]*"/, 'FIELDS: Find="' + wrong + '" ; Replace with="' + val + '" ; Editor="' + doc + '"'));
    const vRep = withFindBtns(vFixed.replace(/FIELDS: Editor="[^"]*"/, 'FIELDS: Find="' + wrong + '" ; Replace with="' + val + '" ; Editor="' + fixed + '"'));
    addSkill('texteditor', vDoc, [], rTask, { kind: 'act', op: 'click', target: 'Find and Replace', val: '', query: '' }, isVal);
    addSkill('texteditor', vFind0, ['1: click "Find and Replace" -> ok'], rTask, { kind: 'act', op: 'set', target: 'Find', val: wrong, query: '' }, isVal);
    addSkill('texteditor', vFind1, ['1: click "Find and Replace" -> ok', '2: set "Find" "' + wrong + '" -> ok'], rTask,
      { kind: 'act', op: 'set', target: 'Replace with', val: val, query: '' }, isVal);
    addSkill('texteditor', vFind2, ['1: click "Find and Replace" -> ok', '2: set "Find" "' + wrong + '" -> ok', '3: set "Replace with" "' + val + '" -> ok'], rTask,
      { kind: 'act', op: 'click', target: 'Replace All', val: '', query: '' }, isVal);
    addSkill('texteditor', vRep, ['1: click "Find and Replace" -> ok', '2: set "Find" "' + wrong + '" -> ok', '3: set "Replace with" "' + val + '" -> ok', '4: click "Replace All" -> ok'], rTask,
      { kind: 'act', op: 'click', target: 'Close Find', val: '', query: '' }, isVal);
    addSkill('texteditor', vFixed, ['1: click "Find and Replace" -> ok', '2: set "Find" "' + wrong + '" -> ok', '3: set "Replace with" "' + val + '" -> ok', '4: click "Replace All" -> ok', '5: click "Close Find" -> ok'], rTask,
      { kind: 'done', op: 'none', target: '', val: '', query: 'Read editor text' }, isVal);
  } else if (kind === 1) {
    const hx = randHex();
    const r = randRatio(true);
    const txt = 'Theme: ' + hx + ' (' + r + ')';
    const vW = makeEditorView(txt);
    const wTask = 'Write "' + txt + '"';
    const startEdV = (i % 2 === 0) ? edInitV
      : (i % 4 === 1 ? makeEditorView('ThemePolicy: fallback ' + randHex())
        : makeEditorView("CardSpec: symbol 'alpha' | prog " + randExprAndVal().expr));
    addObs('texteditor', vW, 'Read editor text', { primary: txt, secondary: 'Ln 1, Col 24', items: [], mode: 'Editor' }, isVal);
    addSkill('texteditor', startEdV, [], wTask, { kind: 'act', op: 'set', target: 'Editor', val: txt, query: '' }, isVal);
    addSkill('texteditor', vW, ['1: set "Editor" "' + txt + '" -> ok'], wTask,
      { kind: 'done', op: 'none', target: '', val: '', query: 'Read editor text' }, isVal);
  } else if (kind === 2) {
    const [, cp] = pick(TRAIN_SYMS);
    const { hex } = randExprAndVal();
    const txt = 'Glyph: ' + cp + ' | Hex: ' + hex;
    const vW = makeEditorView(txt, 0);
    const vWrap = makeEditorView(txt, 2);
    const wTask = 'Write "' + txt + '" and toggle Word Wrap';
    const startEdV = (i % 2 === 0) ? edInitV
      : (i % 4 === 1 ? makeEditorView('ThemePolicy: fallback ' + randHex())
        : makeEditorView("CardSpec: symbol 'alpha' | prog " + randExprAndVal().expr));
    addObs('texteditor', vWrap, 'Read editor text', { primary: txt, secondary: 'Ln 1, Col ' + (txt.length + 1), items: [], mode: 'Editor' }, isVal);
    addObs('texteditor', vW, 'Read editor text', { primary: txt, secondary: 'Ln 1, Col ' + (txt.length + 1), items: [], mode: 'Editor' }, isVal);
    addSkill('texteditor', startEdV, [], wTask, { kind: 'act', op: 'set', target: 'Editor', val: txt, query: '' }, isVal);
    addSkill('texteditor', vW, ['1: set "Editor" "' + txt + '" -> ok'], wTask,
      { kind: 'act', op: 'click', target: 'Word Wrap', val: '', query: '' }, isVal);
    addSkill('texteditor', vWrap, ['1: set "Editor" "' + txt + '" -> ok', '2: click "Word Wrap" -> ok'], wTask,
      { kind: 'done', op: 'none', target: '', val: '', query: 'Read editor text' }, isVal);
  } else {
    const req = pick(TRAIN_CITIES);
    const ret = pick(BASE_CITIES);
    const doc = 'Hub Policy: Require ' + req + ' | Retire ' + ret;
    const vDoc = makeEditorView(doc);
    addObs('texteditor', vDoc, 'Read editor text', { primary: doc, secondary: 'Ln 1, Col 40', items: [], mode: 'Editor' }, isVal);
    addSkill('texteditor', vDoc, [], 'Inspect open document', { kind: 'done', op: 'none', target: '', val: '', query: 'Read editor text' }, isVal);
  }
}

// ── 2. Level 3 Deliberative Meta-Controller Corpus (8L, all 4 state-contingent families!) ──

function repLine(t, app, task, primary, secondary, items, mode) {
  return eng.formatSkillReportLine(t, { app, task, obs: { primary, secondary, items: items || [], mode: mode || '' } });
}

// Family A: Live Document Math Audit & Self-Repair (260 paired counterfactual twins = 520 episodes!)
const GOAL_A = 'Audit the math spec currently open in texteditor using calculator and repair any wrong total';
for (let i = 0; i < 260; i++) {
  const isVal = i >= 248;
  const { expr, val } = randExprAndVal();
  const wrong = randWrongVal(val);
  const r1 = repLine(1, 'calculator', 'Evaluate ' + expr + ' in Scientific mode', val, '1 in history', [], 'Scientific');
  addMeta(GOAL_A, [], { check: 'need_doc', passes: false, next: 'call', app: 'texteditor', task: 'Inspect open document', outcome: 'pending', result: '' }, isVal);

  // Twin 1: Corrupted document (claimed != val -> verify eq => FAIL -> Replace -> repaired)
  const docC = 'Spec: ' + expr + ' => Total: ' + wrong;
  const r0C = repLine(0, 'texteditor', 'Inspect open document', docC, 'Ln 1, Col 30', [], 'Editor');
  addMeta(GOAL_A, [r0C], { check: 'expr=' + expr + ' claimed=' + wrong, passes: false, next: 'call', app: 'calculator', task: 'Evaluate ' + expr + ' in Scientific mode', outcome: 'pending', result: '' }, isVal);
  addMeta(GOAL_A, [r0C, r1], { check: 'eq', passes: false, next: 'verify', app: 'none', task: wrong, outcome: 'pending', result: val }, isVal);
  const v2C = 'T2 [verify] eq "' + wrong + '" == "' + val + '" => EQ_FAIL';
  const repTask = 'Replace "' + wrong + '" with "' + val + '" and close Find';
  addMeta(GOAL_A, [r0C, r1, v2C], { check: 'claimed=' + wrong + ' actual=' + val, passes: false, next: 'call', app: 'texteditor', task: repTask, outcome: 'pending', result: '' }, isVal);
  const r3 = repLine(3, 'texteditor', repTask, 'Spec: ' + expr + ' => Total: ' + val, 'Ln 1, Col 30', [], 'Editor');
  addMeta(GOAL_A, [r0C, r1, v2C, r3], { check: 'repaired=' + val, passes: true, next: 'finish', app: 'none', task: '', outcome: 'repaired', result: val }, isVal);

  // Twin 2: Clean document on the EXACT same (expr, val) (claimed == val -> verify eq => PASS -> verified_clean)
  const docOk = 'Spec: ' + expr + ' => Total: ' + val;
  const r0Ok = repLine(0, 'texteditor', 'Inspect open document', docOk, 'Ln 1, Col 30', [], 'Editor');
  addMeta(GOAL_A, [r0Ok], { check: 'expr=' + expr + ' claimed=' + val, passes: false, next: 'call', app: 'calculator', task: 'Evaluate ' + expr + ' in Scientific mode', outcome: 'pending', result: '' }, isVal);
  addMeta(GOAL_A, [r0Ok, r1], { check: 'eq', passes: false, next: 'verify', app: 'none', task: val, outcome: 'pending', result: val }, isVal);
  const v2Ok = 'T2 [verify] eq "' + val + '" == "' + val + '" => EQ_PASS';
  addMeta(GOAL_A, [r0Ok, r1, v2Ok], { check: 'claimed=' + val + ' actual=' + val, passes: true, next: 'finish', app: 'none', task: '', outcome: 'verified_clean', result: val }, isVal);
}

// Family B: Perceptual WCAG 4.5:1 Theme Gatekeeper (210 paired counterfactual twins = 420 episodes!)
for (let i = 0; i < 210; i++) {
  const isVal = i >= 200;
  const hx1 = randHex();
  const hx2 = randHex();
  const goal = "Verify WCAG 4.5 On-Light contrast for primary " + hx1 + " (fallback " + hx2 + ") in colorpicker, save the passing color to palette, and write 'Theme: <WINNING_HEX> (<ON_LIGHT_RATIO>)' in texteditor";
  const nearBound = (i % 5 < 2);
  addMeta(goal, [], { check: 'test_primary=' + hx1, passes: false, next: 'call', app: 'colorpicker', task: 'Check contrast of ' + hx1, outcome: 'pending', result: '' }, isVal);

  // Twin 1: Primary passes (>= 4.5 -> verify gte => PASS)
  const r1P = nearBound ? ((45 + rInt(14)) / 10).toFixed(1) + ':1' : randRatio(true);
  const t0P = repLine(0, 'colorpicker', 'Check contrast of ' + hx1, r1P, randRatio(false), [hx1], 'Picker');
  addMeta(goal, [t0P], { check: 'gte', passes: false, next: 'verify', app: 'none', task: r1P, outcome: 'pending', result: '4.5' }, isVal);
  const v1P = 'T1 [verify] gte "' + r1P + '" >= "4.5" => GTE_PASS';
  addMeta(goal, [t0P, v1P], { check: hx1 + ' ratio=' + r1P + ' >= 4.5', passes: true, next: 'call', app: 'colorpicker', task: 'Save current color to palette', outcome: 'pending', result: '' }, isVal);
  const t2P = repLine(2, 'colorpicker', 'Save current color to palette', hx1, 'Palettes', [], 'Palettes');
  const wTaskP = 'Write "Theme: ' + hx1 + ' (' + r1P + ')"';
  addMeta(goal, [t0P, v1P, t2P], { check: 'write_primary=' + hx1, passes: true, next: 'call', app: 'texteditor', task: wTaskP, outcome: 'pending', result: '' }, isVal);
  const t3P = repLine(3, 'texteditor', wTaskP, 'Theme: ' + hx1 + ' (' + r1P + ')', 'Ln 1, Col 24', [], 'Editor');
  addMeta(goal, [t0P, v1P, t2P, t3P], { check: 'done_primary=' + hx1, passes: true, next: 'finish', app: 'none', task: '', outcome: 'verified_clean', result: hx1 }, isVal);

  // Twin 2: Primary fails (< 4.5 -> verify gte => FAIL -> fallback)
  const r1F = nearBound ? ((35 + rInt(10)) / 10).toFixed(1) + ':1' : randRatio(false);
  const t0F = repLine(0, 'colorpicker', 'Check contrast of ' + hx1, r1F, randRatio(true), [hx1], 'Picker');
  addMeta(goal, [t0F], { check: 'gte', passes: false, next: 'verify', app: 'none', task: r1F, outcome: 'pending', result: '4.5' }, isVal);
  const v1F = 'T1 [verify] gte "' + r1F + '" >= "4.5" => GTE_FAIL';
  addMeta(goal, [t0F, v1F], { check: hx1 + ' ratio=' + r1F + ' < 4.5', passes: false, next: 'call', app: 'colorpicker', task: 'Check contrast of ' + hx2, outcome: 'pending', result: '' }, isVal);
  const r2 = randRatio(true);
  const t2F = repLine(2, 'colorpicker', 'Check contrast of ' + hx2, r2, randRatio(false), [hx2], 'Picker');
  addMeta(goal, [t0F, v1F, t2F], { check: hx2 + ' ratio=' + r2 + ' >= 4.5', passes: true, next: 'call', app: 'colorpicker', task: 'Save current color to palette', outcome: 'pending', result: '' }, isVal);
  const t3F = repLine(3, 'colorpicker', 'Save current color to palette', hx2, 'Palettes', [], 'Palettes');
  const wTaskF = 'Write "Theme: ' + hx2 + ' (' + r2 + ')"';
  addMeta(goal, [t0F, v1F, t2F, t3F], { check: 'write_fallback=' + hx2, passes: true, next: 'call', app: 'texteditor', task: wTaskF, outcome: 'pending', result: '' }, isVal);
  const t4F = repLine(4, 'texteditor', wTaskF, 'Theme: ' + hx2 + ' (' + r2 + ')', 'Ln 1, Col 24', [], 'Editor');
  addMeta(goal, [t0F, v1F, t2F, t3F, t4F], { check: 'done_fallback=' + hx2, passes: true, next: 'finish', app: 'none', task: '', outcome: 'fallback_applied', result: hx2 }, isVal);
}

// Family C: Live Workspace Roster Homeostasis (180 4-way counterfactual twins: synced, both, retire_present, missing_req!)
const GOAL_C = 'Reconcile the live clock world cities with the hub policy open in texteditor';
for (let i = 0; i < 180; i++) {
  const isVal = i >= 170;
  const req = TRAIN_CITIES[i % TRAIN_CITIES.length];
  const ret = BASE_CITIES[i % BASE_CITIES.length];
  const policy = 'Hub Policy: Require ' + req + ' | Retire ' + ret;
  const t0 = repLine(0, 'texteditor', 'Inspect open document', policy, 'Ln 1, Col 40', [], 'Editor');
  addMeta(GOAL_C, [], { check: 'need_policy', passes: false, next: 'call', app: 'texteditor', task: 'Inspect open document', outcome: 'pending', result: '' }, isVal);
  addMeta(GOAL_C, [t0], { check: 'req=' + req + ' ret=' + ret, passes: false, next: 'call', app: 'clock', task: 'Inspect world cities', outcome: 'pending', result: '' }, isVal);

  // Twin 1: Already synced (verify roster => ROSTER_PASS -> verified_clean)
  const synced = BASE_CITIES.filter(c => c !== ret).concat([req]);
  const t1S = repLine(1, 'clock', 'Inspect world cities', '3 world cities', 'World', synced, 'World');
  addMeta(GOAL_C, [t0, t1S], { check: 'roster', passes: false, next: 'verify', app: 'none', task: req, outcome: 'pending', result: ret }, isVal);
  const v2S = 'T2 [verify] roster req="' + req + '" ret="' + ret + '" => ROSTER_PASS';
  addMeta(GOAL_C, [t0, t1S, v2S], { check: 'synced=' + req, passes: true, next: 'finish', app: 'none', task: '', outcome: 'verified_clean', result: req }, isVal);

  // Twin 2: Full drift (both missing req & retired present -> Add req -> Remove ret -> repaired)
  const t1D = repLine(1, 'clock', 'Inspect world cities', '3 world cities', 'World', BASE_CITIES, 'World');
  addMeta(GOAL_C, [t0, t1D], { check: 'roster', passes: false, next: 'verify', app: 'none', task: req, outcome: 'pending', result: ret }, isVal);
  const v2D = 'T2 [verify] roster req="' + req + '" ret="' + ret + '" => ROSTER_FAIL (both)';
  addMeta(GOAL_C, [t0, t1D, v2D], { check: 'missing=' + req, passes: false, next: 'call', app: 'clock', task: 'Add ' + req + ' to world cities', outcome: 'pending', result: '' }, isVal);
  const added = BASE_CITIES.concat([req]);
  const t3 = repLine(3, 'clock', 'Add ' + req + ' to world cities', '4 world cities', 'World', added, 'World');
  addMeta(GOAL_C, [t0, t1D, v2D, t3], { check: 'retire=' + ret, passes: false, next: 'call', app: 'clock', task: 'Remove ' + ret + ' from world cities', outcome: 'pending', result: '' }, isVal);
  const finalR = added.filter(c => c !== ret);
  const t4 = repLine(4, 'clock', 'Remove ' + ret + ' from world cities', '3 world cities', 'World', finalR, 'World');
  addMeta(GOAL_C, [t0, t1D, v2D, t3, t4], { check: 'reconciled=' + req, passes: true, next: 'finish', app: 'none', task: '', outcome: 'repaired', result: req }, isVal);

  // Twin 3: External sabotage (req ALREADY present, ret re-added -> ROSTER_FAIL (retire_present) -> Remove ret directly!)
  const sabotaged = (i % 2 === 0) ? added : BASE_CITIES.filter(c => c !== ret).concat([req, ret]);
  const t1Sab = repLine(1, 'clock', 'Inspect world cities', '4 world cities', 'World', sabotaged, 'World');
  addMeta(GOAL_C, [t0, t1Sab], { check: 'roster', passes: false, next: 'verify', app: 'none', task: req, outcome: 'pending', result: ret }, isVal);
  const v2Sab = 'T2 [verify] roster req="' + req + '" ret="' + ret + '" => ROSTER_FAIL (retire_present)';
  addMeta(GOAL_C, [t0, t1Sab, v2Sab], { check: 'retire=' + ret, passes: false, next: 'call', app: 'clock', task: 'Remove ' + ret + ' from world cities', outcome: 'pending', result: '' }, isVal);
  const t3Sab = repLine(3, 'clock', 'Remove ' + ret + ' from world cities', '3 world cities', 'World', synced, 'World');
  addMeta(GOAL_C, [t0, t1Sab, v2Sab, t3Sab], { check: 'reconciled=' + req, passes: true, next: 'finish', app: 'none', task: '', outcome: 'repaired', result: req }, isVal);

  // Twin 4: Missing-only drift (ret ALREADY retired, req missing -> ROSTER_FAIL (missing_req) -> Add req directly!)
  if (i % 2 === 0) {
    const onlyTwo = BASE_CITIES.filter(c => c !== ret);
    const t1Miss = repLine(1, 'clock', 'Inspect world cities', '2 world cities', 'World', onlyTwo, 'World');
    addMeta(GOAL_C, [t0, t1Miss], { check: 'roster', passes: false, next: 'verify', app: 'none', task: req, outcome: 'pending', result: ret }, isVal);
    const v2Miss = 'T2 [verify] roster req="' + req + '" ret="' + ret + '" => ROSTER_FAIL (missing_req)';
    addMeta(GOAL_C, [t0, t1Miss, v2Miss], { check: 'missing=' + req, passes: false, next: 'call', app: 'clock', task: 'Add ' + req + ' to world cities', outcome: 'pending', result: '' }, isVal);
    const t3Miss = repLine(3, 'clock', 'Add ' + req + ' to world cities', '3 world cities', 'World', synced, 'World');
    addMeta(GOAL_C, [t0, t1Miss, v2Miss, t3Miss], { check: 'reconciled=' + req, passes: true, next: 'finish', app: 'none', task: '', outcome: 'repaired', result: req }, isVal);
  }
}

// Family D: 3-App Instrument Synthesis (300 episodes: charmap + calculator Programmer -> texteditor!)
for (let i = 0; i < 300; i++) {
  const isVal = i >= 286;
  const [sym, cp] = TRAIN_SYMS[i % TRAIN_SYMS.length];
  const { expr, hex, dec } = randExprAndVal();
  const goal = "Build a spec card in texteditor for symbol '" + sym + "' and Programmer expression " + expr + " as 'Glyph: <CODEPOINT> | Hex: <HEX>'";
  const charCnt = pick(['1 char', '1 character', '2 characters', '4 characters']);
  const t0 = repLine(0, 'charmap', 'Lookup codepoint for ' + sym, cp, charCnt, [], 'Grid View');
  const t1 = repLine(1, 'calculator', 'Evaluate ' + expr + ' in Programmer mode', hex, dec, [], 'Programmer');
  const wTask = 'Write "Glyph: ' + cp + ' | Hex: ' + hex + '" and toggle Word Wrap';
  const t2 = repLine(2, 'texteditor', wTask, 'Glyph: ' + cp + ' | Hex: ' + hex, 'Ln 1, Col 28', [], 'Editor');

  addMeta(goal, [], { check: 'lookup_sym=' + sym, passes: false, next: 'call', app: 'charmap', task: 'Lookup codepoint for ' + sym, outcome: 'pending', result: '' }, isVal);
  addMeta(goal, [t0], { check: 'cp=' + cp + ' eval=' + expr, passes: false, next: 'call', app: 'calculator', task: 'Evaluate ' + expr + ' in Programmer mode', outcome: 'pending', result: '' }, isVal);
  addMeta(goal, [t0, t1], { check: 'card=' + cp + '|' + hex, passes: true, next: 'call', app: 'texteditor', task: wTask, outcome: 'pending', result: '' }, isVal);
  addMeta(goal, [t0, t1, t2], { check: 'synthesized=' + cp, passes: true, next: 'finish', app: 'none', task: '', outcome: 'synthesized', result: cp + ' | ' + hex }, isVal);
}

// ── 3. Fair Single-Model Flat 8L Baseline Corpus (direct multi-window actuation!) ──
for (let i = 0; i < 160; i++) {
  const isVal = i >= 152;
  const fam = i % 4;
  if (fam === 0) {
    const { expr, val } = randExprAndVal();
    const corrupt = (i % 8 < 4);
    const claimed = corrupt ? randWrongVal(val) : val;
    const mv0 = '[texteditor]\n' + makeEditorView('Spec: ' + expr + ' => Total: ' + claimed) + '\n[calculator]\n' + calcInitV;
    addFlat(GOAL_A, mv0, [], { finish: false, app: 'calculator', op: 'click', target: 'Scientific', val: '', outcome: 'pending', result: '' }, isVal);
    addFlat(GOAL_A, mv0, ['1: [calculator] click "Scientific" | @view r2'], { finish: false, app: 'calculator', op: 'set', target: 'Expression', val: expr, outcome: 'pending', result: '' }, isVal);
    addFlat(GOAL_A, mv0, ['1: [calculator] click "Scientific" | @view r2', '2: [calculator] set "Expression" "' + expr + '" | @view r3'],
      { finish: false, app: 'calculator', op: 'key', target: 'Expression', val: 'Enter', outcome: 'pending', result: '' }, isVal);
    const mvDone = '[texteditor]\n' + makeEditorView('Spec: ' + expr + ' => Total: ' + claimed) + '\n[calculator]\n' + makeCalcSciView(expr, val);
    const h3 = ['1: [calculator] click "Scientific" | @view r2', '2: [calculator] set "Expression" "' + expr + '" | @view r3', '3: [calculator] key "Expression" "Enter" | @view r4'];
    if (corrupt) {
      addFlat(GOAL_A, mvDone, h3, { finish: false, app: 'texteditor', op: 'click', target: 'Find and Replace', val: '', outcome: 'pending', result: '' }, isVal);
    } else {
      addFlat(GOAL_A, mvDone, h3, { finish: true, app: 'none', op: 'none', target: '', val: '', outcome: 'verified_clean', result: val }, isVal);
    }
  } else if (fam === 1) {
    const hx1 = randHex(), hx2 = randHex();
    const goal = "Verify WCAG 4.5 On-Light contrast for primary " + hx1 + " (fallback " + hx2 + ") in colorpicker, save the passing color to palette, and write 'Theme: <WINNING_HEX> (<ON_LIGHT_RATIO>)' in texteditor";
    const mv0 = '[colorpicker]\n' + cpInitV + '\n[texteditor]\n' + edInitV;
    addFlat(goal, mv0, [], { finish: false, app: 'colorpicker', op: 'set', target: 'HEX value', val: hx1, outcome: 'pending', result: '' }, isVal);
    addFlat(goal, mv0, ['1: [colorpicker] set "HEX value" "' + hx1 + '" | @view r2'],
      { finish: false, app: 'colorpicker', op: 'key', target: 'HEX value', val: 'Enter', outcome: 'pending', result: '' }, isVal);
    const pass1 = (i % 8 < 4);
    const r1 = randRatio(pass1);
    const mv1 = '[colorpicker]\n' + makeColorView(hx1, r1, randRatio(!pass1)) + '\n[texteditor]\n' + edInitV;
    const h2 = ['1: [colorpicker] set "HEX value" "' + hx1 + '" | @view r2', '2: [colorpicker] key "HEX value" "Enter" | @view r3'];
    if (pass1) {
      addFlat(goal, mv1, h2, { finish: false, app: 'colorpicker', op: 'click', target: 'Save to Palette', val: '', outcome: 'pending', result: '' }, isVal);
      addFlat(goal, mv1, h2.concat(['3: [colorpicker] click "Save to Palette" | @view r4']),
        { finish: false, app: 'texteditor', op: 'set', target: 'Editor', val: 'Theme: ' + hx1 + ' (' + r1 + ')', outcome: 'pending', result: '' }, isVal);
    } else {
      addFlat(goal, mv1, h2, { finish: false, app: 'colorpicker', op: 'set', target: 'HEX value', val: hx2, outcome: 'pending', result: '' }, isVal);
    }
  } else if (fam === 2) {
    const req = pick(TRAIN_CITIES), ret = pick(BASE_CITIES);
    const mv0 = '[texteditor]\n' + makeEditorView('Hub Policy: Require ' + req + ' | Retire ' + ret) + '\n[clock]\n' + makeClockView(BASE_CITIES);
    addFlat(GOAL_C, mv0, [], { finish: false, app: 'clock', op: 'click', target: 'Add City', val: '', outcome: 'pending', result: '' }, isVal);
    addFlat(GOAL_C, mv0, ['1: [clock] click "Add City" | @view r2'], { finish: false, app: 'clock', op: 'set', target: 'Search city', val: req, outcome: 'pending', result: '' }, isVal);
  } else {
    const [sym, cp, ch] = pick(TRAIN_SYMS);
    const { expr, val, hex } = randExprAndVal();
    const goal = "Build a spec card in texteditor for symbol '" + sym + "' and Programmer expression " + expr + " as 'Glyph: <CODEPOINT> | Hex: <HEX>'";
    const mv0 = '[charmap]\n' + cmInitV + '\n[calculator]\n' + calcInitV + '\n[texteditor]\n' + edInitV;
    addFlat(goal, mv0, [], { finish: false, app: 'charmap', op: 'set', target: 'Search characters', val: sym, outcome: 'pending', result: '' }, isVal);
    const mv1 = '[charmap]\n' + makeCharmapView(sym, cp, ch) + '\n[calculator]\n' + makeCalcProgView(expr, val, hex) + '\n[texteditor]\n' + edInitV;
    addFlat(goal, mv1, ['1: [charmap] set "Search characters" "' + sym + '" | @view r2', '2: [calculator] key "Expression" "Enter" | @view r4'],
      { finish: false, app: 'texteditor', op: 'set', target: 'Editor', val: 'Glyph: ' + cp + ' | Hex: ' + hex, outcome: 'pending', result: '' }, isVal);
  }
}

function appendJsonl(nm, tr, va) {
  if (tr.length) fs.appendFileSync(path.join(OUT_DIR, nm + '_train.jsonl'), tr.map(x => JSON.stringify(x)).join('\n') + '\n');
  if (va.length) fs.appendFileSync(path.join(OUT_DIR, nm + '_val.jsonl'), va.map(x => JSON.stringify(x)).join('\n') + '\n');
}

// ── 4. Balanced l1_act sibling-control contrast boost across all 5 apps ──
const actTr = [];
const actGroups = [
  // Calculator radios & actions
  [
    { role: 'radio', flags: '*', name: 'Basic', inDialog: false },
    { role: 'radio', flags: '', name: 'Scientific', inDialog: false },
    { role: 'radio', flags: '', name: 'Programmer', inDialog: false },
    { role: 'button', flags: '', name: 'Copy Result', inDialog: false },
    { role: 'button', flags: '', name: 'Clear', inDialog: false },
  ],
  // Colorpicker tabs & actions
  [
    { role: 'radio', flags: '*', name: 'Picker', inDialog: false },
    { role: 'radio', flags: '', name: 'Contrast', inDialog: false },
    { role: 'radio', flags: '', name: 'Harmonies', inDialog: false },
    { role: 'radio', flags: '', name: 'Palettes', inDialog: false },
    { role: 'button', flags: '', name: 'Save to Palette', inDialog: false },
    { role: 'button', flags: '', name: 'Copy HEX', inDialog: false },
    { role: 'button', flags: '', name: 'Copy OKLCH', inDialog: false },
  ],
  // Clock main toolbar & city remove buttons
  [
    { role: 'button', flags: '*', name: 'World 3', inDialog: false },
    { role: 'button', flags: '', name: 'Alarms', inDialog: false },
    { role: 'button', flags: '', name: 'Timers', inDialog: false },
    { role: 'button', flags: '', name: 'Stopwatch', inDialog: false },
    { role: 'button', flags: '', name: 'Add City…', inDialog: false },
    { role: 'button', flags: '', name: 'Remove Tokyo', inDialog: false },
    { role: 'button', flags: '', name: 'Remove London', inDialog: false },
    { role: 'button', flags: '', name: 'Remove New York', inDialog: false },
    { role: 'button', flags: '', name: 'Move London up', inDialog: false },
  ],
  // Clock Add City modal dialog
  [
    { role: 'button', flags: '', name: 'Cancel', inDialog: true },
    { role: 'button', flags: '', name: 'Add', inDialog: true },
    { role: 'button', flags: '', name: 'Chicago, United States America/Chicago 02:00', inDialog: true },
    { role: 'button', flags: '', name: 'Boston, United States America/New_York 03:00', inDialog: true },
  ],
  // Charmap actions
  [
    { role: 'button', flags: '', name: 'Append to Buffer', inDialog: false },
    { role: 'button', flags: '', name: 'Copy Buffer', inDialog: false },
    { role: 'button', flags: '', name: 'Copy Character', inDialog: false },
    { role: 'button', flags: '', name: 'Copy Codepoint', inDialog: false },
    { role: 'button', flags: '', name: 'Clear', inDialog: false },
  ],
  // TextEditor toolbar & Find/Replace bar
  [
    { role: 'button', flags: '', name: 'New Tab', inDialog: false },
    { role: 'button', flags: '', name: 'Open…', inDialog: false },
    { role: 'button', flags: '', name: 'Save', inDialog: false },
    { role: 'button', flags: '', name: 'Find and Replace…', inDialog: false },
    { role: 'button', flags: '', name: 'Word Wrap', inDialog: false },
    { role: 'button', flags: '', name: 'Replace', inDialog: false },
    { role: 'button', flags: '', name: 'Replace All', inDialog: false },
    { role: 'button', flags: '', name: 'Close Find', inDialog: false },
  ],
];
for (const grp of actGroups) {
  for (let i = 0; i < grp.length; i++) {
    const tgt = grp[i];
    const cleanT = tgt.name.replace(/[…]+$/, '').split(',')[0].trim();
    for (let rep = 0; rep < 4; rep++) {
      const fTgt = (tgt.role === 'radio' && rep >= 2) ? Object.assign({}, tgt, { flags: tgt.flags ? '' : '*' }) : tgt;
      actTr.push({ prompt: eng.formatL1ActPrompt('click', rep === 1 ? cleanT.toLowerCase() : cleanT, fTgt), json: JSON.stringify({ match: true }) });
    }
    for (let j = 0; j < grp.length; j++) {
      if (i === j) continue;
      for (let rep = 0; rep < 3; rep++) {
        const fNeg = (grp[j].role === 'radio' && rep === 2) ? Object.assign({}, grp[j], { flags: grp[j].flags ? '' : '*' }) : grp[j];
        actTr.push({ prompt: eng.formatL1ActPrompt('click', cleanT, fNeg), json: JSON.stringify({ match: false }) });
      }
    }
  }
}
// Paired fresh calcInitV Scientific-vs-Programmer contrast (80 pairs = 160 rows).
// Appended after the main RNG stream so existing shortlist coverage stays invariant for --init-from warm-starts.
for (let i = 0; i < 80; i++) {
  let expr = '';
  for (;;) {
    let val = 0;
    if (i % 2 === 0) {
      const d = 3 + rInt(14), q = 6 + rInt(26), c = 5 + rInt(60);
      expr = '(' + (d * q) + '/' + d + ')+' + c; val = q + c;
    } else {
      const a = 11 + rInt(29), b = 4 + rInt(13), c = 7 + rInt(40);
      expr = '(' + a + '*' + b + ')-' + c; val = a * b - c;
    }
    const sv = String(val), hx = 'HEX ' + val.toString(16).toUpperCase();
    if (!FORBIDDEN.has(expr) && !FORBIDDEN.has(sv) && !FORBIDDEN.has(hx)) break;
  }
  addSkill('calculator', calcInitV, [], 'Evaluate ' + expr + ' in Scientific mode',
    { kind: 'act', op: 'click', target: 'Scientific', val: '', query: '' }, false);
  addSkill('calculator', calcInitV, [], 'Evaluate ' + expr + ' in Programmer mode',
    { kind: 'act', op: 'click', target: 'Programmer', val: '', query: '' }, false);
}

appendJsonl('l1_act', actTr, []);

appendJsonl('l1_observe', obsTr, obsVa);
appendJsonl('l2_skill', skTr, skVa);
appendJsonl('l3_meta', metaTr, metaVa);
appendJsonl('flat_8l', flatTr, flatVa);

// Emit strictly proper-noun city & Greek/symbol words (excluding all JSON schema keys & UI words)
// so distill_slivers simulates tok_embed=0 cleanly without perturbing schema/UI tokens.
const OOV_STOP = new Set([
  'check', 'passes', 'next', 'app', 'task', 'outcome', 'result', 'kind', 'op', 'target', 'val', 'query',
  'primary', 'secondary', 'items', 'mode', 'match', 'verdict', 'code', 'call', 'verify', 'finish', 'act', 'done',
  'none', 'repaired', 'synthesized', 'pending', 'roster', 'gte', 'eq',
  'arrow', 'leftwards', 'rightwards', 'left', 'right', 'up', 'down', 'north', 'south', 'east', 'west',
  'sign', 'mark', 'star', 'black', 'equal', 'not', 'per', 'mille', 'plus', 'minus', 'section', 'degree',
  'copyright', 'infinity', 'ampersand', 'asterisk', 'trademark', 'bullet', 'tilde', 'caret',
  'new', 'san', 'los', 'las', 'salt', 'lake', 'city', 'kansas', 'saint', 'united', 'states', 'world',
]);
const entitySet = new Set();
const addEntityParts = s => {
  for (const part of s.split(/\s+/)) {
    const w = part.trim();
    if (/^[A-Za-z]{4,}$/.test(w) && !OOV_STOP.has(w.toLowerCase())) {
      entitySet.add(w);
    }
  }
};
for (const c of TRAIN_CITIES) addEntityParts(c);
for (const [sym] of TRAIN_SYMS) addEntityParts(sym);
fs.writeFileSync(path.join(OUT_DIR, 'entity_strings.json'), JSON.stringify(Array.from(entitySet), null, 2));

console.log('[build-corpus] appended procedural copy & synthesis rows:' +
  ' l1_act=' + actTr.length + '/0' +
  ' l1_observe=' + obsTr.length + '/' + obsVa.length +
  ' l2_skill=' + skTr.length + '/' + skVa.length +
  ' l3_meta=' + metaTr.length + '/' + metaVa.length +
  ' flat_8l=' + flatTr.length + '/' + flatVa.length);
