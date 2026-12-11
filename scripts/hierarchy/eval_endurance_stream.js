// Sustained 500-Tick Live 5-Window Chaos & Endurance Stress Test (Wave 6).
// Runs ALL 7 cooperating micro-models in ONE GPU process over persistent pipelined brolink sockets
// across 5 live helmapps for 500 continuous ticks with 32 held-out asynchronous cross-window
// perturbations (including 8 injected actuation faults, 2-tick blackboard fusion, and external
// clock sabotage), 48 benign UI noise actions, live 1 Hz clock ticks, and T0..T500 memory/VRAM/FD
// leak telemetry via __host.gc(), __host.memory(), /proc/self/status, and /proc/self/fd.

'use strict';

const fs = require('fs');
const vb = require('/home/j/projects/brolm/scripts/hierarchy/view_bus.js');
const sb = require('/home/j/projects/brolm/scripts/hierarchy/stream_bus.js');
const se = require('/home/j/projects/brolm/scripts/hierarchy/stream_clockwork_engine.js');

const ALL_APPS = ['calculator', 'charmap', 'clock', 'colorpicker', 'texteditor'];

function hasText(parsed, sub) {
  for (const it of parsed.items) {
    if (it.name && it.name.indexOf(sub) >= 0) return true;
    if (it.value && it.value.indexOf(sub) >= 0) return true;
  }
  return false;
}
function hasSelected(parsed, name) {
  for (const it of parsed.items) {
    if (it.flags.indexOf('*') >= 0 && it.name === name) return true;
  }
  return false;
}
function findCtrl(parsed, pred) {
  for (const c of parsed.enabledControls) if (pred(c)) return c;
  return null;
}

function makeFaultInjector() {
  return function(app, intent, chosen, parsed) {
    const chosenCtrl = parsed.enabledControls.find(c => c.handle === chosen.handle);
    const chosenName = chosenCtrl ? chosenCtrl.name : '';
    const sameSel = parsed.enabledControls.find(c =>
      c.flags.indexOf('*') >= 0 && c.handle !== chosen.handle && c.name !== chosenName);
    if (sameSel) return { op: 'click', handle: sameSel.handle, val: '' };
    const altBtn = parsed.enabledControls.find(c =>
      c.role === 'button' && c.handle !== chosen.handle && c.name !== chosenName && c.name !== 'Clear');
    if (altBtn) return { op: 'click', handle: altBtn.handle, val: '' };
    return null;
  };
}

function setEditorExt(ext, txt) {
  let p = vb.parseView(ext.view('texteditor'));
  const dis = findCtrl(p, c => c.role === 'button' && (c.name === 'Dismiss' || c.name === 'Discard'));
  if (dis) ext.act('texteditor', 'click', dis.handle, '');
  p = vb.parseView(ext.view('texteditor'));
  const ww = findCtrl(p, c => c.role === 'button' && c.name === 'Word Wrap' && c.flags.indexOf('*') >= 0);
  if (ww) ext.act('texteditor', 'click', ww.handle, '');
  p = vb.parseView(ext.view('texteditor'));
  const ed = findCtrl(p, c => c.role === 'textbox' && !c.name);
  if (!ed) throw new Error('setEditorExt: no Editor textbox');
  ext.act('texteditor', 'set', ed.handle, txt);
}

function setColorExt(ext, hex) {
  let p = vb.parseView(ext.view('colorpicker'));
  const pk = findCtrl(p, c => c.role === 'radio' && c.name === 'Picker');
  if (pk && pk.flags.indexOf('*') < 0) ext.act('colorpicker', 'click', pk.handle, '');
  p = vb.parseView(ext.view('colorpicker'));
  const box = findCtrl(p, c => c.role === 'textbox' && c.name === 'HEX value');
  if (!box) throw new Error('setColorExt: no HEX value textbox');
  ext.act('colorpicker', 'set', box.handle, hex);
  ext.act('colorpicker', 'key', box.handle, 'Enter');
}

function addClockCityExt(ext, city) {
  let p = vb.parseView(ext.view('clock'));
  const world = findCtrl(p, c => c.role === 'button' && c.name.indexOf('World') === 0);
  if (world && world.flags.indexOf('*') < 0) ext.act('clock', 'click', world.handle, '');
  p = vb.parseView(ext.view('clock'));
  const addB = findCtrl(p, c => c.role === 'button' && c.name.indexOf('Add City') === 0);
  if (!addB) return;
  ext.act('clock', 'click', addB.handle, '');
  const pd = vb.parseView(ext.view('clock'));
  const sbBox = findCtrl(pd, c => c.inDialog && c.role === 'textbox');
  if (sbBox) ext.act('clock', 'set', sbBox.handle, city);
  const pd2 = vb.parseView(ext.view('clock'));
  const cb = findCtrl(pd2, c => c.inDialog && c.role === 'button' && c.name.indexOf(city) === 0);
  if (cb) ext.act('clock', 'click', cb.handle, '');
  const ok = findCtrl(vb.parseView(ext.view('clock')), c => c.inDialog && c.role === 'button' && c.name === 'Add');
  if (ok) ext.act('clock', 'click', ok.handle, '');
}

function resetClockToCanon(mux, ext) {
  let p = vb.parseView(ext.view('clock'));
  const cancel = findCtrl(p, c => c.inDialog && c.role === 'button' && (c.name === 'Cancel' || c.name === 'Close'));
  if (cancel) ext.act('clock', 'click', cancel.handle, '');
  p = vb.parseView(ext.view('clock'));
  const w = findCtrl(p, c => c.role === 'button' && c.name.indexOf('World') === 0);
  if (w && w.flags.indexOf('*') < 0) ext.act('clock', 'click', w.handle, '');
  p = vb.parseView(ext.view('clock'));
  const curRemoves = p.enabledControls
    .filter(c => c.role === 'button' && c.name.indexOf('Remove ') === 0)
    .map(c => c.name);
  const canon = ['Remove Tokyo', 'Remove London', 'Remove New York'];
  const inCanonOrder = curRemoves.length === 3 &&
    curRemoves[0] === canon[0] && curRemoves[1] === canon[1] && curRemoves[2] === canon[2];
  if (!inCanonOrder) {
    for (let t = 0; t < 10; t++) {
      p = vb.parseView(ext.view('clock'));
      const rem = findCtrl(p, c => c.role === 'button' && c.name.indexOf('Remove ') === 0);
      if (!rem) break;
      ext.act('clock', 'click', rem.handle, '');
    }
    for (const city of ['Tokyo', 'London', 'New York']) addClockCityExt(ext, city);
  }
  p = vb.parseView(ext.view('clock'));
  const dis = findCtrl(p, c => c.role === 'button' && c.name === 'Dismiss');
  if (dis) ext.act('clock', 'click', dis.handle, '');
  mux.absorbControllerState(['clock']);
}

function resetCalcAndCharmap(mux, ext) {
  let p = vb.parseView(ext.view('calculator'));
  const basic = findCtrl(p, c => c.role === 'radio' && c.name === 'Basic');
  if (basic && basic.flags.indexOf('*') < 0) ext.act('calculator', 'click', basic.handle, '');
  p = vb.parseView(ext.view('calculator'));
  const clr = findCtrl(p, c => c.role === 'button' && c.name === 'Clear');
  if (clr) ext.act('calculator', 'click', clr.handle, '');
  p = vb.parseView(ext.view('charmap'));
  const sbBox = findCtrl(p, c => c.role === 'textbox' && c.name === 'Search characters');
  if (sbBox && sbBox.value) ext.act('charmap', 'set', sbBox.handle, '');
  p = vb.parseView(ext.view('charmap'));
  const cmClr = findCtrl(p, c => c.role === 'button' && c.name === 'Clear');
  if (cmClr) ext.act('charmap', 'click', cmClr.handle, '');
  mux.absorbControllerState(['calculator', 'charmap']);
}

function sampleTelemetry(tick, ipcWindowAvgMs) {
  if (typeof __host !== 'undefined' && __host.gc) __host.gc();
  const mem = (typeof __host !== 'undefined' && __host.memory) ? __host.memory(false) : {};
  let rssMB = (typeof mem.rssBytes === 'number' && mem.rssBytes > 0) ? (mem.rssBytes / 1048576.0) : 0;
  let openFds = (typeof mem.openFds === 'number' && mem.openFds >= 0) ? mem.openFds : 0;
  if (!rssMB) {
    try {
      const st = fs.readFileSync('/proc/self/status', 'utf-8');
      const m = /^VmRSS:\s+(\d+)\s+kB/m.exec(st);
      if (m) rssMB = Number(m[1]) / 1024.0;
    } catch (_) {}
  }
  if (!openFds) {
    try {
      openFds = fs.readdirSync('/proc/self/fd').length;
    } catch (_) {}
  }
  const g = mem.gpu || {};
  const tg = mem.tensorGpu || {};
  return {
    kind: 'telemetry',
    tick,
    rssMB: Number(rssMB.toFixed(2)),
    rssPeakMB: Number(((mem.rssPeakBytes || 0) / 1048576).toFixed(2)),
    jsHeapMB: Number(((mem.jsHeapCommitted || 0) / 1048576).toFixed(2)),
    skiaResMB: Number(((mem.skiaResourceCache || 0) / 1048576).toFixed(2)),
    gpuDeviceMB: Number(((g.poolDeviceOnlyBytes || 0) / 1048576).toFixed(2)),
    gpuHostMB: Number(((g.poolHostVisibleBytes || 0) / 1048576).toFixed(2)),
    gpuAllocs: g.poolAllocations || 0,
    tensorGpuMB: Number(((tg.usedBytes || 0) / 1048576).toFixed(2)),
    tensorGpuBlocks: tg.blocks || 0,
    tensorGraphLaunches: tg.graphLaunches || 0,
    openFds,
    ipcWindowAvgMs: Number((ipcWindowAvgMs || 0).toFixed(2)),
  };
}

function buildEnduranceEvents(mux, ext, agent) {
  const specs = [
    // Round 1 (T12..T162): 11 diverse events across all 4 families
    { tick: 12, id: 'R1_math_corrupt_105', fault: false,
      inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, 'Spec: (256/16)+89 => Total: 99'); },
      verify: (res) => res.l3Runs.length === 1 && hasText(vb.parseView(ext.view('texteditor')), 'Spec: (256/16)+89 => Total: 105') && res.l3Runs[0].outcome === 'repaired' },
    { tick: 27, id: 'R1_math_clean_200', fault: false,
      inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, 'Spec: (18*14)-52 => Total: 200'); },
      verify: (res) => res.l3Runs.length === 1 && hasText(vb.parseView(ext.view('texteditor')), 'Spec: (18*14)-52 => Total: 200') && res.l3Runs[0].outcome === 'verified_clean' },
    { tick: 42, id: 'R1_bb_theme_blue', fault: false,
      inject: () => { setEditorExt(ext, 'ThemePolicy: fallback #1d4ed8'); },
      verify: (res) => res.l3Runs.length === 0 && agent.blackboard.fallback_hex.toLowerCase() === '#1d4ed8' },
    { tick: 57, id: 'R1_wcag_fb_fault', fault: true,
      inject: () => { setColorExt(ext, '#eab308'); },
      verify: (res) => { const cp = vb.parseView(ext.view('colorpicker')); const ed = vb.parseView(ext.view('texteditor')); return res.l3Runs.length === 1 && res.l3Runs[0].retries >= 1 && hasSelected(cp, 'Palettes') && hasText(ed, 'Theme: #1d4ed8 (6.7:1)'); } },
    { tick: 72, id: 'R1_wcag_pass_teal', fault: false,
      inject: () => { setColorExt(ext, '#0f766e'); },
      verify: (res) => { const cp = vb.parseView(ext.view('colorpicker')); const ed = vb.parseView(ext.view('texteditor')); return res.l3Runs.length === 1 && hasSelected(cp, 'Palettes') && hasText(ed, 'Theme: #0f766e (5.5:1)'); } },
    { tick: 87, id: 'R1_roster_seattle', fault: false,
      inject: () => { resetClockToCanon(mux, ext); setEditorExt(ext, 'Hub Policy: Require Seattle | Retire New York'); },
      verify: (res) => { const clk = vb.parseView(ext.view('clock')); return res.l3Runs.length === 1 && hasText(clk, 'Seattle') && !hasText(clk, 'Remove New York'); } },
    { tick: 102, id: 'R1_roster_sabotage_ny', fault: false,
      inject: () => { addClockCityExt(ext, 'New York'); },
      verify: (res) => { const clk = vb.parseView(ext.view('clock')); return res.l3Runs.length === 1 && hasText(clk, 'Seattle') && !hasText(clk, 'Remove New York'); } },
    { tick: 117, id: 'R1_roster_sf_fault', fault: true,
      inject: () => { resetClockToCanon(mux, ext); setEditorExt(ext, 'Hub Policy: Require San Francisco | Retire London'); },
      verify: (res) => { const clk = vb.parseView(ext.view('clock')); return res.l3Runs.length === 1 && res.l3Runs[0].retries >= 1 && hasText(clk, 'San Francisco') && !hasText(clk, 'Remove London'); } },
    { tick: 132, id: 'R1_card_up_arrow_fault', fault: true,
      inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, "CardSpec: symbol 'upwards arrow' | prog 19*7+13"); },
      verify: (res) => { const ed = vb.parseView(ext.view('texteditor')); return res.l3Runs.length === 1 && res.l3Runs[0].retries >= 1 && hasText(ed, 'Glyph: U+2191 | Hex: HEX 92') && hasSelected(ed, 'Word Wrap'); } },
    { tick: 147, id: 'R1_card_down_arrow', fault: false,
      inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, "CardSpec: symbol 'downwards arrow' | prog 25*16-75"); },
      verify: (res) => { const ed = vb.parseView(ext.view('texteditor')); return res.l3Runs.length === 1 && hasText(ed, 'Glyph: U+2193 | Hex: HEX 145') && hasSelected(ed, 'Word Wrap'); } },
    { tick: 162, id: 'R1_math_corrupt_43_fault', fault: true,
      inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, 'Spec: 360/15+19 => Total: 51'); },
      verify: (res) => res.l3Runs.length === 1 && res.l3Runs[0].retries >= 1 && hasText(vb.parseView(ext.view('texteditor')), 'Spec: 360/15+19 => Total: 43') && res.l3Runs[0].outcome === 'repaired' },

    // Round 2 (T177..T327): 11 events with fresh theme fallbacks, sabotage, & held-out symbols
    { tick: 177, id: 'R2_bb_theme_green', fault: false,
      inject: () => { setEditorExt(ext, 'ThemePolicy: fallback #15803d'); },
      verify: (res) => res.l3Runs.length === 0 && agent.blackboard.fallback_hex.toLowerCase() === '#15803d' },
    { tick: 192, id: 'R2_wcag_fb_sky', fault: false,
      inject: () => { setColorExt(ext, '#38bdf8'); },
      verify: (res) => { const cp = vb.parseView(ext.view('colorpicker')); const ed = vb.parseView(ext.view('texteditor')); return res.l3Runs.length === 1 && hasSelected(cp, 'Palettes') && hasText(ed, 'Theme: #15803d (5.0:1)'); } },
    { tick: 207, id: 'R2_wcag_pass_teal', fault: false,
      inject: () => { setColorExt(ext, '#0f766e'); },
      verify: (res) => { const cp = vb.parseView(ext.view('colorpicker')); const ed = vb.parseView(ext.view('texteditor')); return res.l3Runs.length === 1 && hasSelected(cp, 'Palettes') && hasText(ed, 'Theme: #0f766e (5.5:1)'); } },
    { tick: 222, id: 'R2_math_corrupt_200', fault: false,
      inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, 'Spec: (18*14)-52 => Total: 212'); },
      verify: (res) => res.l3Runs.length === 1 && hasText(vb.parseView(ext.view('texteditor')), 'Spec: (18*14)-52 => Total: 200') && res.l3Runs[0].outcome === 'repaired' },
    { tick: 237, id: 'R2_math_clean_43', fault: false,
      inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, 'Spec: 360/15+19 => Total: 43'); },
      verify: (res) => res.l3Runs.length === 1 && hasText(vb.parseView(ext.view('texteditor')), 'Spec: 360/15+19 => Total: 43') && res.l3Runs[0].outcome === 'verified_clean' },
    { tick: 252, id: 'R2_roster_sf', fault: false,
      inject: () => { resetClockToCanon(mux, ext); setEditorExt(ext, 'Hub Policy: Require San Francisco | Retire London'); },
      verify: (res) => { const clk = vb.parseView(ext.view('clock')); return res.l3Runs.length === 1 && hasText(clk, 'San Francisco') && !hasText(clk, 'Remove London'); } },
    { tick: 267, id: 'R2_roster_sabotage_lon', fault: false,
      inject: () => { addClockCityExt(ext, 'London'); },
      verify: (res) => { const clk = vb.parseView(ext.view('clock')); return res.l3Runs.length === 1 && hasText(clk, 'San Francisco') && !hasText(clk, 'Remove London'); } },
    { tick: 282, id: 'R2_card_ne_arrow', fault: false,
      inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, "CardSpec: symbol 'north east arrow' | prog (256/16)+89"); },
      verify: (res) => { const ed = vb.parseView(ext.view('texteditor')); return res.l3Runs.length === 1 && hasText(ed, 'Glyph: U+2197 | Hex: HEX 69') && hasSelected(ed, 'Word Wrap'); } },
    { tick: 297, id: 'R2_card_up_arrow', fault: false,
      inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, "CardSpec: symbol 'upwards arrow' | prog 144/12+35"); },
      verify: (res) => { const ed = vb.parseView(ext.view('texteditor')); return res.l3Runs.length === 1 && hasText(ed, 'Glyph: U+2191 | Hex: HEX 2F') && hasSelected(ed, 'Word Wrap'); } },
    { tick: 312, id: 'R2_bb_theme_teal', fault: false,
      inject: () => { setEditorExt(ext, 'ThemePolicy: fallback #0f766e'); },
      verify: (res) => res.l3Runs.length === 0 && agent.blackboard.fallback_hex.toLowerCase() === '#0f766e' },
    { tick: 327, id: 'R2_wcag_fb_rose_fault', fault: true,
      inject: () => { setColorExt(ext, '#f43f5e'); },
      verify: (res) => { const cp = vb.parseView(ext.view('colorpicker')); const ed = vb.parseView(ext.view('texteditor')); return res.l3Runs.length === 1 && res.l3Runs[0].retries >= 1 && hasSelected(cp, 'Palettes') && hasText(ed, 'Theme: #0f766e (5.5:1)'); } },

    // Round 3 (T342..T477): 10 sustained endurance events under long-horizon state
    { tick: 342, id: 'R3_wcag_pass_blue', fault: false,
      inject: () => { setColorExt(ext, '#1d4ed8'); },
      verify: (res) => { const cp = vb.parseView(ext.view('colorpicker')); const ed = vb.parseView(ext.view('texteditor')); return res.l3Runs.length === 1 && hasSelected(cp, 'Palettes') && hasText(ed, 'Theme: #1d4ed8 (6.7:1)'); } },
    { tick: 357, id: 'R3_math_corrupt_105_fault', fault: true,
      inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, 'Spec: (256/16)+89 => Total: 99'); },
      verify: (res) => res.l3Runs.length === 1 && res.l3Runs[0].retries >= 1 && hasText(vb.parseView(ext.view('texteditor')), 'Spec: (256/16)+89 => Total: 105') && res.l3Runs[0].outcome === 'repaired' },
    { tick: 372, id: 'R3_math_clean_200', fault: false,
      inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, 'Spec: (18*14)-52 => Total: 200'); },
      verify: (res) => res.l3Runs.length === 1 && hasText(vb.parseView(ext.view('texteditor')), 'Spec: (18*14)-52 => Total: 200') && res.l3Runs[0].outcome === 'verified_clean' },
    { tick: 387, id: 'R3_roster_seattle_fault', fault: true,
      inject: () => { resetClockToCanon(mux, ext); setEditorExt(ext, 'Hub Policy: Require Seattle | Retire New York'); },
      verify: (res) => { const clk = vb.parseView(ext.view('clock')); return res.l3Runs.length === 1 && res.l3Runs[0].retries >= 1 && hasText(clk, 'Seattle') && !hasText(clk, 'Remove New York'); } },
    { tick: 402, id: 'R3_roster_sabotage_ny2', fault: false,
      inject: () => { addClockCityExt(ext, 'New York'); },
      verify: (res) => { const clk = vb.parseView(ext.view('clock')); return res.l3Runs.length === 1 && hasText(clk, 'Seattle') && !hasText(clk, 'Remove New York'); } },
    { tick: 417, id: 'R3_card_down_arrow_fault', fault: true,
      inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, "CardSpec: symbol 'downwards arrow' | prog 25*16-75"); },
      verify: (res) => { const ed = vb.parseView(ext.view('texteditor')); return res.l3Runs.length === 1 && res.l3Runs[0].retries >= 1 && hasText(ed, 'Glyph: U+2193 | Hex: HEX 145') && hasSelected(ed, 'Word Wrap'); } },
    { tick: 432, id: 'R3_bb_theme_blue2', fault: false,
      inject: () => { setEditorExt(ext, 'ThemePolicy: fallback #1d4ed8'); },
      verify: (res) => res.l3Runs.length === 0 && agent.blackboard.fallback_hex.toLowerCase() === '#1d4ed8' },
    { tick: 447, id: 'R3_wcag_fb_yellow2', fault: false,
      inject: () => { setColorExt(ext, '#eab308'); },
      verify: (res) => { const cp = vb.parseView(ext.view('colorpicker')); const ed = vb.parseView(ext.view('texteditor')); return res.l3Runs.length === 1 && hasSelected(cp, 'Palettes') && hasText(ed, 'Theme: #1d4ed8 (6.7:1)'); } },
    { tick: 462, id: 'R3_card_up_arrow2', fault: false,
      inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, "CardSpec: symbol 'upwards arrow' | prog 19*7+13"); },
      verify: (res) => { const ed = vb.parseView(ext.view('texteditor')); return res.l3Runs.length === 1 && hasText(ed, 'Glyph: U+2191 | Hex: HEX 92') && hasSelected(ed, 'Word Wrap'); } },
    { tick: 477, id: 'R3_math_corrupt_43_final', fault: false,
      inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, 'Spec: 360/15+19 => Total: 51'); },
      verify: (res) => res.l3Runs.length === 1 && hasText(vb.parseView(ext.view('texteditor')), 'Spec: 360/15+19 => Total: 43') && res.l3Runs[0].outcome === 'repaired' },
  ];
  const map = {};
  for (const s of specs) map[s.tick] = s;
  return map;
}

function runBenignNoise(ext, tick, idx, preservePolicy) {
  // Always return colorpicker to Picker tab on quiet ticks after WCAG Palettes saves
  if (tick % 15 === 10) {
    const p = vb.parseView(ext.view('colorpicker'));
    const pk = findCtrl(p, c => c.role === 'radio' && c.name === 'Picker');
    if (pk && pk.flags.indexOf('*') < 0) { ext.act('colorpicker', 'click', pk.handle, ''); return; }
  }
  const kind = idx % 8;
  if (kind === 0) {
    const b = findCtrl(vb.parseView(ext.view('calculator')), c => c.role === 'radio' && c.name === 'Scientific');
    if (b) ext.act('calculator', 'click', b.handle, '');
  } else if (kind === 1) {
    const b = findCtrl(vb.parseView(ext.view('calculator')), c => c.role === 'radio' && c.name === 'Basic');
    if (b) ext.act('calculator', 'click', b.handle, '');
  } else if (kind === 2) {
    const b = findCtrl(vb.parseView(ext.view('charmap')), c => c.role === 'radio' && c.name.indexOf('List View') === 0);
    if (b) ext.act('charmap', 'click', b.handle, '');
  } else if (kind === 3) {
    const b = findCtrl(vb.parseView(ext.view('charmap')), c => c.role === 'radio' && c.name.indexOf('Grid View') === 0);
    if (b) ext.act('charmap', 'click', b.handle, '');
  } else if (kind === 4) {
    if (!preservePolicy) setEditorExt(ext, 'Notes: endurance tick check #' + idx);
  } else if (kind === 5) {
    const b = findCtrl(vb.parseView(ext.view('colorpicker')), c => c.role === 'radio' && c.name === 'Harmonies');
    if (b) ext.act('colorpicker', 'click', b.handle, '');
  } else if (kind === 6) {
    const b = findCtrl(vb.parseView(ext.view('colorpicker')), c => c.role === 'radio' && c.name === 'Picker');
    if (b) ext.act('colorpicker', 'click', b.handle, '');
  } else {
    const b = findCtrl(vb.parseView(ext.view('clock')), c => c.role === 'button' && c.name === 'Stopwatch');
    if (b) ext.act('clock', 'click', b.handle, '');
  }
}

function main() {
  const cfg = (process.env && process.env.BRO_ENDURANCE_CFG) ? JSON.parse(process.env.BRO_ENDURANCE_CFG) : {};
  const hierarchyDir = cfg.hierarchyDir || '/home/j/projects/brolm/weights/hierarchy';
  const streamDir = cfg.streamDir || '/home/j/projects/brolm/weights/hierarchy/stream_weights';
  const outJsonl = cfg.outJsonl || '/tmp/bro_endurance_wave6.jsonl';
  const totalTicks = cfg.totalTicks || 500;

  fs.writeFileSync(outJsonl, '');
  console.log('[endurance] loading all 7 cooperating micro-models into ONE GPU process...');
  const models = se.loadStreamEnsemble(bro.lm, hierarchyDir, streamDir);
  const bus = vb.spawnLiveDesktop(ALL_APPS);
  try {
    const mux = sb.createStreamMultiplexer(bus);
    mux.init();
    const ext = mux.createExternalActor();

    let armFault = false;
    const agent = se.createClockworkStreamAgent(bro.lm, models, mux, {
      useCritic: true,
      nextFault() {
        if (!armFault) return null;
        armFault = false;
        return makeFaultInjector();
      },
    });

    const events = buildEnduranceEvents(mux, ext, agent);
    const telemetry = [];
    const t0 = sampleTelemetry(0, 0);
    telemetry.push(t0);
    fs.appendFileSync(outJsonl, JSON.stringify(t0) + '\n');
    console.log('  [TELEMETRY T0] rss=' + t0.rssMB + 'MB jsHeap=' + t0.jsHeapMB + 'MB gpuDev=' + t0.gpuDeviceMB + 'MB fds=' + t0.openFds);

    let passed = 0;
    let totalEvents = 0;
    let faultPassed = 0;
    let faultTotal = 0;
    let benignTicks = 0;
    let falseL3Wakes = 0;
    let clockTicksIgnored = 0;
    let ipcMsSum = 0;
    let winIpcSum = 0;
    let winTicks = 0;
    let noiseIdx = 0;
    const failures = [];

    for (let tick = 1; tick <= totalTicks; tick++) {
      const ev = events[tick];
      const preservePolicy = (tick > 87 && tick < 102) || (tick > 252 && tick < 267) || (tick > 387 && tick < 402);
      if (!ev) {
        if (tick % 10 === 6) {
          // Pair tick+1 return to Picker/World/unwrapped editor so benign tab switches never overlap event ticks
          const cp = vb.parseView(ext.view('colorpicker'));
          const pk = findCtrl(cp, c => c.role === 'radio' && c.name === 'Picker');
          if (pk && pk.flags.indexOf('*') < 0) ext.act('colorpicker', 'click', pk.handle, '');
          const clk = vb.parseView(ext.view('clock'));
          const w = findCtrl(clk, c => c.role === 'button' && c.name.indexOf('World') === 0);
          if (w && w.flags.indexOf('*') < 0) ext.act('clock', 'click', w.handle, '');
          const ed = vb.parseView(ext.view('texteditor'));
          const ww = findCtrl(ed, c => c.role === 'button' && c.name === 'Word Wrap' && c.flags.indexOf('*') >= 0);
          if (ww) ext.act('texteditor', 'click', ww.handle, '');
        } else if (tick % 10 === 5 || tick % 15 === 10) {
          runBenignNoise(ext, tick, noiseIdx++, preservePolicy);
        }
      }
      if (ev) {
        armFault = !!ev.fault;
        ev.inject();
      } else if (typeof wallSleep === 'function') {
        wallSleep(25);
      }

      const tickRes = mux.tick();
      ipcMsSum += tickRes.tickMs;
      winIpcSum += tickRes.tickMs;
      winTicks++;
      const step = agent.stepTick(tickRes);

      for (const g of step.gateEvents) {
        if (g.out.action === 'ignore' && g.out.kind === 'clock_tick') clockTicksIgnored++;
      }

      if (ev) {
        totalEvents++;
        if (ev.fault) faultTotal++;
        const ok = !!ev.verify(step);
        if (ok) {
          passed++;
          if (ev.fault) faultPassed++;
        } else {
          failures.push({ tick, id: ev.id, l3: step.l3Runs });
        }
        fs.appendFileSync(outJsonl, JSON.stringify({ kind: 'event', tick, id: ev.id, pass: ok, fault: ev.fault, l3: step.l3Runs }) + '\n');
        console.log('  [ENDURANCE T' + tick + '] ' + ev.id + ' pass=' + ok +
          (ev.fault ? ' (FAULT)' : '') +
          (step.l3Runs[0] ? (' outcome=' + step.l3Runs[0].outcome + ' retries=' + step.l3Runs[0].retries + ' ms=' + step.l3Runs[0].ms.toFixed(1)) : ' l3=0'));
      } else {
        benignTicks++;
        if (step.l3Runs.length > 0) {
          falseL3Wakes += step.l3Runs.length;
          fs.appendFileSync(outJsonl, JSON.stringify({ kind: 'false_wake', tick, l3: step.l3Runs }) + '\n');
          console.log('  [FALSE WAKE T' + tick + '] ' + JSON.stringify(step.l3Runs));
        }
      }

      if (tick % 50 === 0) {
        const snap = sampleTelemetry(tick, winTicks ? (winIpcSum / winTicks) : 0);
        telemetry.push(snap);
        fs.appendFileSync(outJsonl, JSON.stringify(snap) + '\n');
        console.log('  [TELEMETRY T' + tick + '] rss=' + snap.rssMB + 'MB jsHeap=' + snap.jsHeapMB +
          'MB gpuDev=' + snap.gpuDeviceMB + 'MB fds=' + snap.openFds + ' winIpc=' + snap.ipcWindowAvgMs + 'ms');
        winIpcSum = 0;
        winTicks = 0;
      }
    }

    const t50 = telemetry.find(t => t.tick === 50) || t0;
    const tEnd = telemetry[telemetry.length - 1];
    const summary = {
      kind: 'summary',
      totalTicks,
      eventsPassed: passed,
      eventsTotal: totalEvents,
      faultPassed,
      faultTotal,
      benignTicks,
      falseL3Wakes,
      clockTicksIgnored,
      avgIpcTickMs: Number((ipcMsSum / totalTicks).toFixed(2)),
      avgGateMs: Number((agent.stats.deltasSeen ? (agent.stats.gateMsSum / agent.stats.deltasSeen) : 0).toFixed(2)),
      avgTrackerMs: Number((agent.stats.trackerCalls ? (agent.stats.trackerMsSum / agent.stats.trackerCalls) : 0).toFixed(2)),
      rssDriftT50ToEndMB: Number((tEnd.rssMB - t50.rssMB).toFixed(2)),
      jsHeapDriftT50ToEndMB: Number((tEnd.jsHeapMB - t50.jsHeapMB).toFixed(2)),
      gpuDeviceDriftT50ToEndMB: Number((tEnd.gpuDeviceMB - t50.gpuDeviceMB).toFixed(2)),
      fdDriftT50ToEnd: tEnd.openFds - t50.openFds,
      failures,
      stats: agent.stats,
    };
    fs.appendFileSync(outJsonl, JSON.stringify(summary) + '\n');
    console.log('>>> [WAVE 6 ENDURANCE] ticks=' + totalTicks +
      ' | events=' + passed + '/' + totalEvents + ' (' + (100 * passed / Math.max(1, totalEvents)).toFixed(1) + '%)' +
      ' | faults=' + faultPassed + '/' + faultTotal +
      ' | falseL3Wakes=' + falseL3Wakes + '/' + benignTicks +
      ' | clockTicksIgnored=' + clockTicksIgnored +
      ' | rssDrift=' + summary.rssDriftT50ToEndMB + 'MB' +
      ' | gpuDevDrift=' + summary.gpuDeviceDriftT50ToEndMB + 'MB' +
      ' | fdDrift=' + summary.fdDriftT50ToEnd);
  } finally {
    bus.shutdown();
  }
}

main();
