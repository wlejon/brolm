// Live 5-Window @view --since=rN Stream Harvester for Wave 4 (s0_gate + s2_tracker).
// Boots all 5 real helmapps over the zero-spawn persistent brolink stream_bus and records
// authentic @view --since=rN deltas: real 1 Hz clock ticks, benign UI focus/mode noise,
// and real external semantic mutations across texteditor, colorpicker, clock, charmap, calculator.

'use strict';

const fs = require('fs');
const path = require('path');
const vb = require('/home/j/projects/brolm/scripts/hierarchy/view_bus.js');
const sb = require('/home/j/projects/brolm/scripts/hierarchy/stream_bus.js');
const se = require('/home/j/projects/brolm/scripts/hierarchy/stream_clockwork_engine.js');

const ALL_APPS = ['calculator', 'charmap', 'clock', 'colorpicker', 'texteditor'];
const OUT_DIR = (process.env && process.env.BRO_STREAM_DATA_DIR) ||
  '/home/j/projects/brolm/weights/hierarchy/stream_data';

function findCtrl(parsed, pred) {
  for (const c of parsed.enabledControls) if (pred(c)) return c;
  return null;
}

function sleepRealMs(ms) {
  const end = (__host && __host.wallMs ? __host.wallMs() : Date.now()) + ms;
  while ((__host && __host.wallMs ? __host.wallMs() : Date.now()) < end) {
    if (typeof wallSleep === 'function') { wallSleep(Math.min(25, ms)); break; }
  }
}

function main() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const gateTr = [], gateVa = [];
  const trkTr = [], trkVa = [];
  const templates = {
    clock_ticks: [],
    ui_noise: [],
    doc_edit: [],
    color_change: [],
    roster_add: [],
    roster_remove: [],
    tool_change: [],
    views: {},
  };

  const bus = vb.spawnLiveDesktop(ALL_APPS);
  try {
    const mux = sb.createStreamMultiplexer(bus);
    mux.init();
    const ext = mux.createExternalActor();

    for (const app of ALL_APPS) templates.views[app] = mux.genericViews[app];

    // 1. Harvest REAL 1 Hz live clock second-counter ticks (~3.2 seconds)
    for (let k = 0; k < 18 && templates.clock_ticks.length < 4; k++) {
      sleepRealMs(260);
      const r = mux.tick();
      for (const d of r.deltas) {
        if (d.app === 'clock') {
          templates.clock_ticks.push(d.diffSummary);
          gateTr.push({ prompt: se.formatS0GatePrompt('clock', d.diffSummary), json: JSON.stringify({ action: 'ignore', kind: 'clock_tick' }) });
        }
      }
    }

    // Helper: perform an external action and capture the resulting @view --since=rN delta on targetApp
    function captureExt(app, fn) {
      mux.absorbControllerState([app]);
      fn();
      const r = mux.tick();
      const d = r.deltas.find(x => x.app === app);
      return d || null;
    }

    // 2. Harvest REAL benign UI noise deltas (mode peeks, word wrap, view switches, tab switches)
    const noiseOps = [
      ['calculator', () => {
        const p = vb.parseView(ext.view('calculator'));
        const b = findCtrl(p, c => c.role === 'radio' && c.name === 'Scientific');
        if (b) ext.act('calculator', 'click', b.handle, '');
      }],
      ['calculator', () => {
        const p = vb.parseView(ext.view('calculator'));
        const b = findCtrl(p, c => c.role === 'radio' && c.name === 'Basic');
        if (b) ext.act('calculator', 'click', b.handle, '');
      }],
      ['colorpicker', () => {
        const p = vb.parseView(ext.view('colorpicker'));
        const b = findCtrl(p, c => c.role === 'radio' && c.name === 'Harmonies');
        if (b) ext.act('colorpicker', 'click', b.handle, '');
      }],
      ['colorpicker', () => {
        const p = vb.parseView(ext.view('colorpicker'));
        const b = findCtrl(p, c => c.role === 'radio' && c.name === 'Picker');
        if (b) ext.act('colorpicker', 'click', b.handle, '');
      }],
      ['charmap', () => {
        const p = vb.parseView(ext.view('charmap'));
        const b = findCtrl(p, c => c.role === 'radio' && c.name.indexOf('List View') === 0);
        if (b) ext.act('charmap', 'click', b.handle, '');
      }],
      ['charmap', () => {
        const p = vb.parseView(ext.view('charmap'));
        const b = findCtrl(p, c => c.role === 'radio' && c.name.indexOf('Grid View') === 0);
        if (b) ext.act('charmap', 'click', b.handle, '');
      }],
      ['texteditor', () => {
        const p = vb.parseView(ext.view('texteditor'));
        const b = findCtrl(p, c => c.role === 'button' && c.name === 'Word Wrap');
        if (b) ext.act('texteditor', 'click', b.handle, '');
      }],
      ['clock', () => {
        const p = vb.parseView(ext.view('clock'));
        const b = findCtrl(p, c => c.role === 'button' && c.name === 'Stopwatch');
        if (b) ext.act('clock', 'click', b.handle, '');
      }],
      ['clock', () => {
        const p = vb.parseView(ext.view('clock'));
        const b = findCtrl(p, c => c.role === 'button' && c.name.indexOf('World') === 0);
        if (b) ext.act('clock', 'click', b.handle, '');
      }],
    ];
    for (const [app, fn] of noiseOps) {
      const d = captureExt(app, fn);
      if (d) {
        templates.ui_noise.push({ app, diff: d.diffSummary, view: d.genericView });
        gateTr.push({ prompt: se.formatS0GatePrompt(app, d.diffSummary), json: JSON.stringify({ action: 'ignore', kind: 'ui_noise' }) });
      }
    }
    // Untoggle Word Wrap back off
    const edP0 = vb.parseView(ext.view('texteditor'));
    const ww0 = findCtrl(edP0, c => c.role === 'button' && c.name === 'Word Wrap' && c.flags.indexOf('*') >= 0);
    if (ww0) ext.act('texteditor', 'click', ww0.handle, '');

    // 3. Harvest REAL texteditor doc_edit deltas (strictly disjoint from FORBIDDEN held-out literals!)
    const docSamples = [
      'Spec: 12*8+4 => Total: 92',
      'ThemePolicy: fallback #1e3a8a',
      'Hub Policy: Require Chicago | Retire London',
      "CardSpec: symbol 'alpha' | prog 14*6+11",
      'Notes: meeting moved to 3pm',
    ];
    for (const doc of docSamples) {
      const d = captureExt('texteditor', () => {
        const p = vb.parseView(ext.view('texteditor'));
        const ed = findCtrl(p, c => c.role === 'textbox' && !c.name);
        if (ed) ext.act('texteditor', 'set', ed.handle, doc);
      });
      if (d) {
        templates.doc_edit.push({ doc, diff: d.diffSummary, view: d.genericView });
        gateTr.push({ prompt: se.formatS0GatePrompt('texteditor', d.diffSummary), json: JSON.stringify({ action: 'track', kind: 'doc_edit' }) });
      }
    }

    // 4. Harvest REAL colorpicker color_change deltas
    for (const hx of ['#ef4444', '#047857', '#ca8a04']) {
      const d = captureExt('colorpicker', () => {
        const p = vb.parseView(ext.view('colorpicker'));
        const box = findCtrl(p, c => c.role === 'textbox' && c.name === 'HEX value');
        if (box) {
          ext.act('colorpicker', 'set', box.handle, hx);
          ext.act('colorpicker', 'key', box.handle, 'Enter');
        }
      });
      if (d) {
        templates.color_change.push({ hex: hx, diff: d.diffSummary, view: d.genericView });
        gateTr.push({ prompt: se.formatS0GatePrompt('colorpicker', d.diffSummary), json: JSON.stringify({ action: 'track', kind: 'color_change' }) });
      }
    }

    // 5. Harvest REAL clock roster_change deltas (add Chicago, remove London)
    const dAdd = captureExt('clock', () => {
      const p = vb.parseView(ext.view('clock'));
      const addB = findCtrl(p, c => c.role === 'button' && c.name.indexOf('Add City') === 0);
      if (addB) {
        ext.act('clock', 'click', addB.handle, '');
        const pd = vb.parseView(ext.view('clock'));
        const sbBox = findCtrl(pd, c => c.inDialog && c.role === 'textbox');
        if (sbBox) ext.act('clock', 'set', sbBox.handle, 'Chicago');
        const pd2 = vb.parseView(ext.view('clock'));
        const cb = findCtrl(pd2, c => c.inDialog && c.role === 'button' && c.name.indexOf('Chicago') === 0);
        if (cb) ext.act('clock', 'click', cb.handle, '');
        const ok = findCtrl(vb.parseView(ext.view('clock')), c => c.inDialog && c.role === 'button' && c.name === 'Add');
        if (ok) ext.act('clock', 'click', ok.handle, '');
      }
    });
    if (dAdd) {
      templates.roster_add.push({ city: 'Chicago', diff: dAdd.diffSummary, view: dAdd.genericView });
      gateTr.push({ prompt: se.formatS0GatePrompt('clock', dAdd.diffSummary), json: JSON.stringify({ action: 'track', kind: 'roster_change' }) });
    }
    const dRem = captureExt('clock', () => {
      const p = vb.parseView(ext.view('clock'));
      const rem = findCtrl(p, c => c.role === 'button' && c.name === 'Remove London');
      if (rem) ext.act('clock', 'click', rem.handle, '');
    });
    if (dRem) {
      templates.roster_remove.push({ city: 'London', diff: dRem.diffSummary, view: dRem.genericView });
      gateTr.push({ prompt: se.formatS0GatePrompt('clock', dRem.diffSummary), json: JSON.stringify({ action: 'track', kind: 'roster_change' }) });
    }

    // 6. Harvest REAL tool_change deltas (calculator eval + charmap search)
    const dCalc = captureExt('calculator', () => {
      const p = vb.parseView(ext.view('calculator'));
      const ex = findCtrl(p, c => c.role === 'textbox' && c.name === 'Expression');
      if (ex) { ext.act('calculator', 'set', ex.handle, '12*8+4'); ext.act('calculator', 'key', ex.handle, 'Enter'); }
    });
    if (dCalc) {
      templates.tool_change.push({ app: 'calculator', diff: dCalc.diffSummary, view: dCalc.genericView });
      gateTr.push({ prompt: se.formatS0GatePrompt('calculator', dCalc.diffSummary), json: JSON.stringify({ action: 'track', kind: 'tool_change' }) });
    }
    const dCm = captureExt('charmap', () => {
      const p = vb.parseView(ext.view('charmap'));
      const sbBox = findCtrl(p, c => c.role === 'textbox' && c.name === 'Search characters');
      if (sbBox) ext.act('charmap', 'set', sbBox.handle, 'alpha');
    });
    if (dCm) {
      templates.tool_change.push({ app: 'charmap', diff: dCm.diffSummary, view: dCm.genericView });
      gateTr.push({ prompt: se.formatS0GatePrompt('charmap', dCm.diffSummary), json: JSON.stringify({ action: 'track', kind: 'tool_change' }) });
    }

    fs.writeFileSync(path.join(OUT_DIR, 'stream_templates.json'), JSON.stringify(templates, null, 2));
    fs.writeFileSync(path.join(OUT_DIR, 's0_gate_train.jsonl'), gateTr.map(x => JSON.stringify(x)).join('\n') + '\n');
    fs.writeFileSync(path.join(OUT_DIR, 's0_gate_val.jsonl'), '');
    fs.writeFileSync(path.join(OUT_DIR, 's2_tracker_train.jsonl'), '');
    fs.writeFileSync(path.join(OUT_DIR, 's2_tracker_val.jsonl'), '');

    console.log('[harvest-stream] captured templates: clock_ticks=' + templates.clock_ticks.length +
      ' ui_noise=' + templates.ui_noise.length +
      ' doc_edit=' + templates.doc_edit.length +
      ' color_change=' + templates.color_change.length +
      ' roster_add=' + templates.roster_add.length +
      ' roster_remove=' + templates.roster_remove.length +
      ' tool_change=' + templates.tool_change.length);
  } finally {
    bus.shutdown();
  }
}

main();
