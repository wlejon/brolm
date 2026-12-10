// Continuous 120-Tick Live 5-Window Clockwork Stream Benchmark (Wave 4).
// Runs ALL 7 cooperating micro-models in ONE GPU process (< 180 MB VRAM, zero 35B LLM):
//   s0_gate:2 -> s2_tracker:6+copy -> l3_meta:8+copy -> l2_skill:6+copy -> l1_act:4 <-> l1_critic:4 + l1_observe:6+copy
// Watches live @view --since=rN deltas over persistent pipelined brolink sockets across 5 live helmapps
// with real 1 Hz clock second-ticks, benign UI focus/mode noise, 12 strictly held-out asynchronous
// cross-window perturbations (including 2-tick stateful blackboard fusion & external clock sabotage),
// and injected actuation faults!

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

function main() {
  const cfg = (process.env && process.env.BRO_STREAM_EVAL_CFG) ? JSON.parse(process.env.BRO_STREAM_EVAL_CFG) : {};
  const hierarchyDir = cfg.hierarchyDir || '/home/j/projects/brolm/weights/hierarchy';
  const streamDir = cfg.streamDir || '/home/j/projects/brolm/weights/hierarchy/stream_weights';
  const outJsonl = cfg.outJsonl || '/tmp/bro_stream_eval_wave4.jsonl';
  const totalTicks = cfg.totalTicks || 120;

  fs.writeFileSync(outJsonl, '');
  console.log('[stream-eval] loading all 7 cooperating micro-models into ONE GPU process...');
  const models = se.loadStreamEnsemble(bro.lm, hierarchyDir, streamDir);
  const s0Ms = models.s0_gate.model.benchStepMs(64);
  const s2Ms = models.s2_tracker.model.benchStepMs(64);
  console.log('[stream-eval] s0_gate:2 = ' + s0Ms.toFixed(4) + ' ms/tok (' + (1000 / s0Ms).toFixed(0) + ' tok/s)' +
    ' | s2_tracker:6+copy = ' + s2Ms.toFixed(4) + ' ms/tok (' + (1000 / s2Ms).toFixed(0) + ' tok/s)');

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

    // Benign UI noise schedule (should cause ZERO L3 wakes!)
    const benignSchedule = {
      4: () => { const p = vb.parseView(ext.view('calculator')); const b = findCtrl(p, c => c.role === 'radio' && c.name === 'Scientific'); if (b) ext.act('calculator', 'click', b.handle, ''); },
      6: () => { const p = vb.parseView(ext.view('calculator')); const b = findCtrl(p, c => c.role === 'radio' && c.name === 'Basic'); if (b) ext.act('calculator', 'click', b.handle, ''); },
      13: () => { const p = vb.parseView(ext.view('charmap')); const b = findCtrl(p, c => c.role === 'radio' && c.name.indexOf('List View') === 0); if (b) ext.act('charmap', 'click', b.handle, ''); },
      14: () => { const p = vb.parseView(ext.view('charmap')); const b = findCtrl(p, c => c.role === 'radio' && c.name.indexOf('Grid View') === 0); if (b) ext.act('charmap', 'click', b.handle, ''); },
      21: () => { setEditorExt(ext, 'Notes: standup moved to 11am'); },
      29: () => { const p = vb.parseView(ext.view('colorpicker')); const b = findCtrl(p, c => c.role === 'radio' && c.name === 'Harmonies'); if (b) ext.act('colorpicker', 'click', b.handle, ''); },
      30: () => { const p = vb.parseView(ext.view('colorpicker')); const b = findCtrl(p, c => c.role === 'radio' && c.name === 'Picker'); if (b) ext.act('colorpicker', 'click', b.handle, ''); },
      40: () => { const p = vb.parseView(ext.view('colorpicker')); const b = findCtrl(p, c => c.role === 'radio' && c.name === 'Picker'); if (b) ext.act('colorpicker', 'click', b.handle, ''); },
      48: () => { setEditorExt(ext, 'Draft: verify build logs later'); },
      58: () => { const p = vb.parseView(ext.view('colorpicker')); const b = findCtrl(p, c => c.role === 'radio' && c.name === 'Picker'); if (b) ext.act('colorpicker', 'click', b.handle, ''); },
      66: () => { const p = vb.parseView(ext.view('clock')); const b = findCtrl(p, c => c.role === 'button' && c.name === 'Stopwatch'); if (b) ext.act('clock', 'click', b.handle, ''); },
      67: () => { const p = vb.parseView(ext.view('clock')); const b = findCtrl(p, c => c.role === 'button' && c.name.indexOf('World') === 0); if (b) ext.act('clock', 'click', b.handle, ''); },
    };

    // 12 Strictly Held-Out Asynchronous Cross-Window Perturbations (ZERO human prompts!)
    const events = {
      8: {
        id: 'E01_math_corrupt_stream', expectL3: true, fault: false,
        inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, 'Spec: (256/16)+89 => Total: 99'); },
        verify: (res) => {
          const ed = vb.parseView(ext.view('texteditor'));
          return res.l3Runs.length === 1 && hasText(ed, 'Spec: (256/16)+89 => Total: 105') && res.l3Runs[0].outcome === 'repaired';
        },
      },
      16: {
        id: 'E02_math_clean_stream', expectL3: true, fault: false,
        inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, 'Spec: (18*14)-52 => Total: 200'); },
        verify: (res) => {
          const ed = vb.parseView(ext.view('texteditor'));
          return res.l3Runs.length === 1 && hasText(ed, 'Spec: (18*14)-52 => Total: 200') && res.l3Runs[0].outcome === 'verified_clean';
        },
      },
      24: {
        id: 'E03_bb_theme_policy_1', expectL3: false, fault: false,
        inject: () => { setEditorExt(ext, 'ThemePolicy: fallback #1d4ed8'); },
        verify: (res) => res.l3Runs.length === 0 && agent.blackboard.fallback_hex.toLowerCase() === '#1d4ed8',
      },
      32: {
        id: 'E04_wcag_fallback_fault', expectL3: true, fault: true,
        inject: () => { setColorExt(ext, '#eab308'); },
        verify: (res) => {
          const cp = vb.parseView(ext.view('colorpicker'));
          const ed = vb.parseView(ext.view('texteditor'));
          return res.l3Runs.length === 1 && res.l3Runs[0].retries >= 1 &&
            hasSelected(cp, 'Palettes') && cp.windowTitle.toLowerCase().indexOf('#1d4ed8') >= 0 &&
            hasText(ed, 'Theme: #1d4ed8 (6.7:1)');
        },
      },
      42: {
        id: 'E05_wcag_primary_pass', expectL3: true, fault: false,
        inject: () => { setColorExt(ext, '#0f766e'); },
        verify: (res) => {
          const cp = vb.parseView(ext.view('colorpicker'));
          const ed = vb.parseView(ext.view('texteditor'));
          return res.l3Runs.length === 1 &&
            hasSelected(cp, 'Palettes') && cp.windowTitle.toLowerCase().indexOf('#0f766e') >= 0 &&
            hasText(ed, 'Theme: #0f766e (5.5:1)');
        },
      },
      52: {
        id: 'E06_bb_theme_policy_2', expectL3: false, fault: false,
        inject: () => { setEditorExt(ext, 'ThemePolicy: fallback #15803d'); },
        verify: (res) => res.l3Runs.length === 0 && agent.blackboard.fallback_hex.toLowerCase() === '#15803d',
      },
      60: {
        id: 'E07_wcag_fallback_2', expectL3: true, fault: false,
        inject: () => { setColorExt(ext, '#38bdf8'); },
        verify: (res) => {
          const cp = vb.parseView(ext.view('colorpicker'));
          const ed = vb.parseView(ext.view('texteditor'));
          return res.l3Runs.length === 1 &&
            hasSelected(cp, 'Palettes') && cp.windowTitle.toLowerCase().indexOf('#15803d') >= 0 &&
            hasText(ed, 'Theme: #15803d (5.0:1)');
        },
      },
      70: {
        id: 'E08_roster_policy_seattle', expectL3: true, fault: false,
        inject: () => { resetClockToCanon(mux, ext); setEditorExt(ext, 'Hub Policy: Require Seattle | Retire New York'); },
        verify: (res) => {
          const clk = vb.parseView(ext.view('clock'));
          return res.l3Runs.length === 1 &&
            agent.blackboard.hub_policy.indexOf('Seattle') >= 0 &&
            hasText(clk, 'Seattle') && !hasText(clk, 'Remove New York');
        },
      },
      80: {
        id: 'E09_roster_sabotage_selfheal', expectL3: true, fault: false,
        inject: () => { addClockCityExt(ext, 'New York'); },
        verify: (res) => {
          const clk = vb.parseView(ext.view('clock'));
          return res.l3Runs.length === 1 && hasText(clk, 'Seattle') && !hasText(clk, 'Remove New York');
        },
      },
      90: {
        id: 'E10_roster_sf_fault', expectL3: true, fault: true,
        inject: () => { resetClockToCanon(mux, ext); setEditorExt(ext, 'Hub Policy: Require San Francisco | Retire London'); },
        verify: (res) => {
          const clk = vb.parseView(ext.view('clock'));
          return res.l3Runs.length === 1 && res.l3Runs[0].retries >= 1 &&
            hasText(clk, 'San Francisco') && !hasText(clk, 'Remove London');
        },
      },
      100: {
        id: 'E11_cardspec_up_arrow_fault', expectL3: true, fault: true,
        inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, "CardSpec: symbol 'upwards arrow' | prog 19*7+13"); },
        verify: (res) => {
          const ed = vb.parseView(ext.view('texteditor'));
          return res.l3Runs.length === 1 && res.l3Runs[0].retries >= 1 &&
            hasText(ed, 'Glyph: U+2191 | Hex: HEX 92') && hasSelected(ed, 'Word Wrap');
        },
      },
      110: {
        id: 'E12_cardspec_down_arrow', expectL3: true, fault: false,
        inject: () => { resetCalcAndCharmap(mux, ext); setEditorExt(ext, "CardSpec: symbol 'downwards arrow' | prog 25*16-75"); },
        verify: (res) => {
          const ed = vb.parseView(ext.view('texteditor'));
          return res.l3Runs.length === 1 &&
            hasText(ed, 'Glyph: U+2193 | Hex: HEX 145') && hasSelected(ed, 'Word Wrap');
        },
      },
    };

    const eventResults = [];
    let benignTicks = 0;
    let falseL3Wakes = 0;
    let clockTicksIgnored = 0;
    let ipcMsSum = 0;

    for (let tick = 1; tick <= totalTicks; tick++) {
      if (benignSchedule[tick]) benignSchedule[tick]();
      const ev = events[tick];
      if (ev) {
        armFault = !!ev.fault;
        ev.inject();
      } else if (typeof wallSleep === 'function') {
        wallSleep(45);
      }

      const tickRes = mux.tick();
      ipcMsSum += tickRes.tickMs;
      const step = agent.stepTick(tickRes);

      for (const g of step.gateEvents) {
        if (g.out.action === 'ignore' && g.out.kind === 'clock_tick') clockTicksIgnored++;
      }

      if (ev) {
        const pass = !!ev.verify(step);
        eventResults.push({
          tick, id: ev.id, pass, fault: ev.fault,
          l3Runs: step.l3Runs,
          gateEvents: step.gateEvents,
          trackerEvents: step.trackerEvents,
          blackboard: Object.assign({}, agent.blackboard),
        });
        fs.appendFileSync(outJsonl, JSON.stringify({ kind: 'event', tick, id: ev.id, pass, step, blackboard: agent.blackboard }) + '\n');
        console.log('  [STREAM T' + tick + '] ' + ev.id + ' pass=' + pass +
          ' l3=' + step.l3Runs.length +
          (step.l3Runs[0] ? (' outcome=' + step.l3Runs[0].outcome + ' retries=' + step.l3Runs[0].retries + ' ms=' + step.l3Runs[0].ms.toFixed(1)) : '') +
          ' bb=' + JSON.stringify(agent.blackboard));
      } else {
        benignTicks++;
        if (step.l3Runs.length > 0) {
          falseL3Wakes += step.l3Runs.length;
          fs.appendFileSync(outJsonl, JSON.stringify({ kind: 'false_wake', tick, step }) + '\n');
          console.log('  [FALSE WAKE T' + tick + '] ' + JSON.stringify(step.l3Runs));
        }
      }
    }

    const passed = eventResults.filter(e => e.pass).length;
    const summary = {
      kind: 'summary',
      totalTicks,
      eventsPassed: passed,
      eventsTotal: eventResults.length,
      benignTicks,
      falseL3Wakes,
      clockTicksIgnored,
      avgIpcTickMs: ipcMsSum / totalTicks,
      avgGateMs: agent.stats.deltasSeen ? (agent.stats.gateMsSum / agent.stats.deltasSeen) : 0,
      avgTrackerMs: agent.stats.trackerCalls ? (agent.stats.trackerMsSum / agent.stats.trackerCalls) : 0,
      s0StepMs: s0Ms,
      s2StepMs: s2Ms,
      stats: agent.stats,
    };
    fs.appendFileSync(outJsonl, JSON.stringify(summary) + '\n');
    console.log('>>> [CLOCKWORK STREAM] events=' + passed + '/' + eventResults.length +
      ' (' + (100 * passed / eventResults.length).toFixed(1) + '%)' +
      ' | falseL3Wakes=' + falseL3Wakes + '/' + benignTicks +
      ' | clockTicksIgnored=' + clockTicksIgnored +
      ' | avgIpcMs=' + summary.avgIpcTickMs.toFixed(2) +
      ' | avgGateMs=' + summary.avgGateMs.toFixed(2) +
      ' | avgTrackerMs=' + summary.avgTrackerMs.toFixed(2));
  } finally {
    bus.shutdown();
  }
}

main();
