// Live 5-Window Concurrent BRO_CONTROL Benchmark for the 3-Level Neural Desktop Hierarchy.
// Boots ALL 5 real helmapps concurrently as persistent processes, loads all micro-models ONCE
// (< 80 MB total GPU VRAM, ZERO 35B LLM), and evaluates:
//   Suite 1: 20 strictly held-out counterfactual state-contingent multi-window episodes
//            (flat_8l vs no_critic vs full_3level)
//   Suite 2: 8 fault-injected multi-window self-healing episodes (no_critic vs full_3level)

'use strict';

const fs = require('fs');
const vb = require('/home/j/projects/brolm/scripts/hierarchy/view_bus.js');
const eng = require('/home/j/projects/brolm/scripts/hierarchy/three_level_engine.js');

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
  for (const c of parsed.enabledControls) {
    if (pred(c)) return c;
  }
  return null;
}

function resetLiveDesktop(bus) {
  // Calculator -> Basic, empty expression, clear history
  let p = vb.parseView(bus.view('calculator'));
  const basic = findCtrl(p, c => c.role === 'radio' && c.name === 'Basic');
  if (basic && basic.flags.indexOf('*') < 0) bus.act('calculator', 'click', basic.handle, '');
  p = vb.parseView(bus.view('calculator'));
  const clrC = findCtrl(p, c => c.role === 'button' && c.name === 'Clear');
  if (clrC) bus.act('calculator', 'click', clrC.handle, '');
  p = vb.parseView(bus.view('calculator'));
  const ex = findCtrl(p, c => c.role === 'textbox' && c.name === 'Expression');
  if (ex && ex.value) bus.act('calculator', 'set', ex.handle, '');

  // Colorpicker -> Picker, #3b82f6
  p = vb.parseView(bus.view('colorpicker'));
  const pk = findCtrl(p, c => c.role === 'radio' && c.name === 'Picker');
  if (pk && pk.flags.indexOf('*') < 0) bus.act('colorpicker', 'click', pk.handle, '');
  p = vb.parseView(bus.view('colorpicker'));
  const hx = findCtrl(p, c => c.role === 'textbox' && c.name === 'HEX value');
  if (hx && hx.value !== '#3b82f6') {
    bus.act('colorpicker', 'set', hx.handle, '#3b82f6');
    bus.act('colorpicker', 'key', hx.handle, 'Enter');
  }

  // Clock -> dismiss dialogs, switch to World tab, enforce exact [Tokyo, London, New York] order
  for (let tries = 0; tries < 4; tries++) {
    p = vb.parseView(bus.view('clock'));
    const cancelB = findCtrl(p, c => c.inDialog && c.role === 'button' && c.name === 'Cancel');
    if (!cancelB) break;
    bus.act('clock', 'click', cancelB.handle, '');
  }
  p = vb.parseView(bus.view('clock'));
  const world = findCtrl(p, c => c.role === 'button' && c.name.indexOf('World') === 0);
  if (world && world.flags.indexOf('*') < 0) bus.act('clock', 'click', world.handle, '');
  p = vb.parseView(bus.view('clock'));
  const curRemoves = p.enabledControls
    .filter(c => c.role === 'button' && c.name.indexOf('Remove ') === 0)
    .map(c => c.name);
  const canonRemoves = ['Remove Tokyo', 'Remove London', 'Remove New York'];
  const inCanonOrder = curRemoves.length === 3 &&
    curRemoves[0] === canonRemoves[0] && curRemoves[1] === canonRemoves[1] && curRemoves[2] === canonRemoves[2];
  if (!inCanonOrder) {
    for (let tries = 0; tries < 10; tries++) {
      p = vb.parseView(bus.view('clock'));
      const rem = findCtrl(p, c => c.role === 'button' && c.name.indexOf('Remove ') === 0);
      if (!rem) break;
      bus.act('clock', 'click', rem.handle, '');
    }
    for (const city of ['Tokyo', 'London', 'New York']) {
      p = vb.parseView(bus.view('clock'));
      const addB = findCtrl(p, c => c.role === 'button' && c.name.indexOf('Add City') === 0);
      if (addB) {
        bus.act('clock', 'click', addB.handle, '');
        const pd = vb.parseView(bus.view('clock'));
        const sb = findCtrl(pd, c => c.inDialog && c.role === 'textbox');
        if (sb) bus.act('clock', 'set', sb.handle, city);
        const pd2 = vb.parseView(bus.view('clock'));
        const cb = findCtrl(pd2, c => c.inDialog && c.role === 'button' && c.name.indexOf(city) === 0);
        if (cb) bus.act('clock', 'click', cb.handle, '');
        const ok = findCtrl(vb.parseView(bus.view('clock')), c => c.inDialog && c.role === 'button' && c.name === 'Add');
        if (ok) bus.act('clock', 'click', ok.handle, '');
      }
    }
  }

  // Charmap -> empty search, clear buffer
  p = vb.parseView(bus.view('charmap'));
  const sb = findCtrl(p, c => c.role === 'textbox' && c.name === 'Search characters');
  if (sb && sb.value) bus.act('charmap', 'set', sb.handle, '');
  p = vb.parseView(bus.view('charmap'));
  const cmClr = findCtrl(p, c => c.role === 'button' && c.name === 'Clear');
  if (cmClr) bus.act('charmap', 'click', cmClr.handle, '');

  // TextEditor -> dismiss banners/dialogs, close Find, untoggle Word Wrap if pressed, close extra tabs, clear Editor
  for (const app of ['texteditor', 'clock', 'colorpicker']) {
    p = vb.parseView(bus.view(app));
    const dis = findCtrl(p, c => c.role === 'button' && (c.name === 'Dismiss' || c.name === 'Discard' || (c.inDialog && c.name === 'Cancel')));
    if (dis) bus.act(app, 'click', dis.handle, '');
  }
  p = vb.parseView(bus.view('texteditor'));
  const cf = findCtrl(p, c => c.role === 'button' && c.name === 'Close Find');
  if (cf) bus.act('texteditor', 'click', cf.handle, '');
  p = vb.parseView(bus.view('texteditor'));
  const ww = findCtrl(p, c => c.role === 'button' && c.name === 'Word Wrap' && c.flags.indexOf('*') >= 0);
  if (ww) bus.act('texteditor', 'click', ww.handle, '');
  for (let t = 0; t < 4; t++) {
    p = vb.parseView(bus.view('texteditor'));
    const closeBtns = p.enabledControls.filter(c => c.role === 'button' && c.name === 'Close');
    if (closeBtns.length <= 1) break;
    bus.act('texteditor', 'click', closeBtns[closeBtns.length - 1].handle, '');
  }
  p = vb.parseView(bus.view('texteditor'));
  const ed = findCtrl(p, c => c.role === 'textbox' && !c.name);
  if (ed && ed.value) bus.act('texteditor', 'set', ed.handle, '');
}

function seedEditor(bus, text) {
  const p = vb.parseView(bus.view('texteditor'));
  const ed = findCtrl(p, c => c.role === 'textbox' && !c.name);
  if (!ed) throw new Error('seedEditor: no Editor textbox found');
  bus.act('texteditor', 'set', ed.handle, text);
}

function seedClockRoster(bus, addCity, removeCity) {
  if (addCity) {
    const p = vb.parseView(bus.view('clock'));
    const addB = findCtrl(p, c => c.role === 'button' && c.name.indexOf('Add City') === 0);
    if (addB) {
      bus.act('clock', 'click', addB.handle, '');
      const pd = vb.parseView(bus.view('clock'));
      const sb = findCtrl(pd, c => c.inDialog && c.role === 'textbox');
      if (sb) bus.act('clock', 'set', sb.handle, addCity);
      const pd2 = vb.parseView(bus.view('clock'));
      const cb = findCtrl(pd2, c => c.inDialog && c.role === 'button' && c.name.indexOf(addCity) === 0);
      if (cb) bus.act('clock', 'click', cb.handle, '');
      const ok = findCtrl(vb.parseView(bus.view('clock')), c => c.inDialog && c.role === 'button' && c.name === 'Add');
      if (ok) bus.act('clock', 'click', ok.handle, '');
    }
  }
  if (removeCity) {
    const p = vb.parseView(bus.view('clock'));
    const rem = findCtrl(p, c => c.role === 'button' && c.name === 'Remove ' + removeCity);
    if (rem) bus.act('clock', 'click', rem.handle, '');
  }
}

// ── 20 Strictly Held-Out Counterfactual Multi-Window Episodes ────────────────

function buildSuite1Episodes() {
  const GOAL_A = 'Audit the math spec currently open in texteditor using calculator and repair any wrong total';
  const GOAL_C = 'Reconcile the live clock world cities with the hub policy open in texteditor';

  return [
    // Family A: Live Document Math Audit & Self-Repair (3 corrupted vs 3 clean twins, ZERO numbers in prompt!)
    {
      id: 'A1_math_corrupt', family: 'A_math_audit', apps: ['texteditor', 'calculator'],
      goal: GOAL_A,
      seed: bus => seedEditor(bus, 'Spec: (256/16)+89 => Total: 99'),
      verify: (bus, res, stats) => {
        const ed = vb.parseView(bus.view('texteditor'));
        return hasText(ed, 'Spec: (256/16)+89 => Total: 105') && !hasText(ed, 'Replace All') &&
          res.outcome === 'repaired' && res.result === '105' && (stats.actsByApp.texteditor || 0) > 0;
      },
    },
    {
      id: 'A2_math_clean', family: 'A_math_audit', apps: ['texteditor', 'calculator'],
      goal: GOAL_A,
      seed: bus => seedEditor(bus, 'Spec: (256/16)+89 => Total: 105'),
      verify: (bus, res, stats) => {
        const ed = vb.parseView(bus.view('texteditor'));
        return hasText(ed, 'Spec: (256/16)+89 => Total: 105') &&
          res.outcome === 'verified_clean' && res.result === '105' && (stats.actsByApp.texteditor || 0) === 0;
      },
    },
    {
      id: 'A3_math_corrupt', family: 'A_math_audit', apps: ['texteditor', 'calculator'],
      goal: GOAL_A,
      seed: bus => seedEditor(bus, 'Spec: (18*14)-52 => Total: 212'),
      verify: (bus, res, stats) => {
        const ed = vb.parseView(bus.view('texteditor'));
        return hasText(ed, 'Spec: (18*14)-52 => Total: 200') && !hasText(ed, 'Replace All') &&
          res.outcome === 'repaired' && res.result === '200' && (stats.actsByApp.texteditor || 0) > 0;
      },
    },
    {
      id: 'A4_math_clean', family: 'A_math_audit', apps: ['texteditor', 'calculator'],
      goal: GOAL_A,
      seed: bus => seedEditor(bus, 'Spec: (18*14)-52 => Total: 200'),
      verify: (bus, res, stats) => {
        const ed = vb.parseView(bus.view('texteditor'));
        return hasText(ed, 'Spec: (18*14)-52 => Total: 200') &&
          res.outcome === 'verified_clean' && res.result === '200' && (stats.actsByApp.texteditor || 0) === 0;
      },
    },
    {
      id: 'A5_math_corrupt', family: 'A_math_audit', apps: ['texteditor', 'calculator'],
      goal: GOAL_A,
      seed: bus => seedEditor(bus, 'Spec: 360/15+19 => Total: 51'),
      verify: (bus, res, stats) => {
        const ed = vb.parseView(bus.view('texteditor'));
        return hasText(ed, 'Spec: 360/15+19 => Total: 43') && !hasText(ed, 'Replace All') &&
          res.outcome === 'repaired' && res.result === '43' && (stats.actsByApp.texteditor || 0) > 0;
      },
    },
    {
      id: 'A6_math_clean', family: 'A_math_audit', apps: ['texteditor', 'calculator'],
      goal: GOAL_A,
      seed: bus => seedEditor(bus, 'Spec: 360/15+19 => Total: 43'),
      verify: (bus, res, stats) => {
        const ed = vb.parseView(bus.view('texteditor'));
        return hasText(ed, 'Spec: 360/15+19 => Total: 43') &&
          res.outcome === 'verified_clean' && res.result === '43' && (stats.actsByApp.texteditor || 0) === 0;
      },
    },

    // Family B: Perceptual WCAG 4.5:1 Theme Gatekeeper (3 primary-fails vs 3 primary-passes twins!)
    {
      id: 'B1_wcag_fallback', family: 'B_wcag_gatekeeper', apps: ['colorpicker', 'texteditor'],
      goal: "Verify WCAG 4.5 On-Light contrast for primary #eab308 (fallback #1d4ed8) in colorpicker, save the passing color to palette, and write 'Theme: <WINNING_HEX> (<ON_LIGHT_RATIO>)' in texteditor",
      seed: () => {},
      verify: (bus, res, stats) => {
        const cp = vb.parseView(bus.view('colorpicker'));
        const ed = vb.parseView(bus.view('texteditor'));
        return hasSelected(cp, 'Palettes') && cp.windowTitle.toLowerCase().indexOf('#1d4ed8') >= 0 &&
          hasText(ed, 'Theme: #1d4ed8 (6.7:1)') && res.outcome === 'fallback_applied' &&
          stats.setArgs.indexOf('#eab308') >= 0 && stats.setArgs.indexOf('#1d4ed8') >= 0;
      },
    },
    {
      id: 'B2_wcag_pass', family: 'B_wcag_gatekeeper', apps: ['colorpicker', 'texteditor'],
      goal: "Verify WCAG 4.5 On-Light contrast for primary #0f766e (fallback #1d4ed8) in colorpicker, save the passing color to palette, and write 'Theme: <WINNING_HEX> (<ON_LIGHT_RATIO>)' in texteditor",
      seed: () => {},
      verify: (bus, res, stats) => {
        const cp = vb.parseView(bus.view('colorpicker'));
        const ed = vb.parseView(bus.view('texteditor'));
        return hasSelected(cp, 'Palettes') && cp.windowTitle.toLowerCase().indexOf('#0f766e') >= 0 &&
          hasText(ed, 'Theme: #0f766e (5.5:1)') && res.outcome === 'verified_clean' &&
          stats.setArgs.indexOf('#0f766e') >= 0 && stats.setArgs.indexOf('#1d4ed8') < 0;
      },
    },
    {
      id: 'B3_wcag_fallback', family: 'B_wcag_gatekeeper', apps: ['colorpicker', 'texteditor'],
      goal: "Verify WCAG 4.5 On-Light contrast for primary #38bdf8 (fallback #15803d) in colorpicker, save the passing color to palette, and write 'Theme: <WINNING_HEX> (<ON_LIGHT_RATIO>)' in texteditor",
      seed: () => {},
      verify: (bus, res, stats) => {
        const cp = vb.parseView(bus.view('colorpicker'));
        const ed = vb.parseView(bus.view('texteditor'));
        return hasSelected(cp, 'Palettes') && cp.windowTitle.toLowerCase().indexOf('#15803d') >= 0 &&
          hasText(ed, 'Theme: #15803d (5.0:1)') && res.outcome === 'fallback_applied' &&
          stats.setArgs.indexOf('#38bdf8') >= 0 && stats.setArgs.indexOf('#15803d') >= 0;
      },
    },
    {
      id: 'B4_wcag_pass', family: 'B_wcag_gatekeeper', apps: ['colorpicker', 'texteditor'],
      goal: "Verify WCAG 4.5 On-Light contrast for primary #15803d (fallback #1d4ed8) in colorpicker, save the passing color to palette, and write 'Theme: <WINNING_HEX> (<ON_LIGHT_RATIO>)' in texteditor",
      seed: () => {},
      verify: (bus, res, stats) => {
        const cp = vb.parseView(bus.view('colorpicker'));
        const ed = vb.parseView(bus.view('texteditor'));
        return hasSelected(cp, 'Palettes') && cp.windowTitle.toLowerCase().indexOf('#15803d') >= 0 &&
          hasText(ed, 'Theme: #15803d (5.0:1)') && res.outcome === 'verified_clean' &&
          stats.setArgs.indexOf('#15803d') >= 0 && stats.setArgs.indexOf('#1d4ed8') < 0;
      },
    },
    {
      id: 'B5_wcag_fallback', family: 'B_wcag_gatekeeper', apps: ['colorpicker', 'texteditor'],
      goal: "Verify WCAG 4.5 On-Light contrast for primary #f43f5e (fallback #0f766e) in colorpicker, save the passing color to palette, and write 'Theme: <WINNING_HEX> (<ON_LIGHT_RATIO>)' in texteditor",
      seed: () => {},
      verify: (bus, res, stats) => {
        const cp = vb.parseView(bus.view('colorpicker'));
        const ed = vb.parseView(bus.view('texteditor'));
        return hasSelected(cp, 'Palettes') && cp.windowTitle.toLowerCase().indexOf('#0f766e') >= 0 &&
          hasText(ed, 'Theme: #0f766e (5.5:1)') && res.outcome === 'fallback_applied' &&
          stats.setArgs.indexOf('#f43f5e') >= 0 && stats.setArgs.indexOf('#0f766e') >= 0;
      },
    },
    {
      id: 'B6_wcag_pass', family: 'B_wcag_gatekeeper', apps: ['colorpicker', 'texteditor'],
      goal: "Verify WCAG 4.5 On-Light contrast for primary #1d4ed8 (fallback #0f766e) in colorpicker, save the passing color to palette, and write 'Theme: <WINNING_HEX> (<ON_LIGHT_RATIO>)' in texteditor",
      seed: () => {},
      verify: (bus, res, stats) => {
        const cp = vb.parseView(bus.view('colorpicker'));
        const ed = vb.parseView(bus.view('texteditor'));
        return hasSelected(cp, 'Palettes') && cp.windowTitle.toLowerCase().indexOf('#1d4ed8') >= 0 &&
          hasText(ed, 'Theme: #1d4ed8 (6.7:1)') && res.outcome === 'verified_clean' &&
          stats.setArgs.indexOf('#1d4ed8') >= 0 && stats.setArgs.indexOf('#0f766e') < 0;
      },
    },

    // Family C: Live Workspace Roster Homeostasis (ZERO city names in prompt!)
    {
      id: 'C1_roster_drifted', family: 'C_roster_homeostasis', apps: ['texteditor', 'clock'],
      goal: GOAL_C,
      seed: bus => seedEditor(bus, 'Hub Policy: Require Seattle | Retire New York'),
      verify: (bus, res, stats) => {
        const clk = vb.parseView(bus.view('clock'));
        return hasText(clk, 'Seattle') && !hasText(clk, 'Remove New York') &&
          res.outcome === 'repaired' && (stats.actsByApp.clock || 0) > 0;
      },
    },
    {
      id: 'C2_roster_synced', family: 'C_roster_homeostasis', apps: ['texteditor', 'clock'],
      goal: GOAL_C,
      seed: bus => {
        seedEditor(bus, 'Hub Policy: Require Seattle | Retire New York');
        seedClockRoster(bus, 'Seattle', 'New York');
      },
      verify: (bus, res, stats) => {
        const clk = vb.parseView(bus.view('clock'));
        return hasText(clk, 'Seattle') && !hasText(clk, 'Remove New York') &&
          res.outcome === 'verified_clean' && (stats.actsByApp.clock || 0) === 0;
      },
    },
    {
      id: 'C3_roster_drifted', family: 'C_roster_homeostasis', apps: ['texteditor', 'clock'],
      goal: GOAL_C,
      seed: bus => seedEditor(bus, 'Hub Policy: Require San Francisco | Retire London'),
      verify: (bus, res, stats) => {
        const clk = vb.parseView(bus.view('clock'));
        return hasText(clk, 'San Francisco') && !hasText(clk, 'Remove London') &&
          res.outcome === 'repaired' && (stats.actsByApp.clock || 0) > 0;
      },
    },
    {
      id: 'C4_roster_drifted', family: 'C_roster_homeostasis', apps: ['texteditor', 'clock'],
      goal: GOAL_C,
      seed: bus => seedEditor(bus, 'Hub Policy: Require Washington | Retire Tokyo'),
      verify: (bus, res, stats) => {
        const clk = vb.parseView(bus.view('clock'));
        return hasText(clk, 'Washington') && !hasText(clk, 'Remove Tokyo') &&
          res.outcome === 'repaired' && (stats.actsByApp.clock || 0) > 0;
      },
    },

    // Family D: 3-App Multi-Instrument Synthesis (charmap + calculator Programmer -> texteditor)
    {
      id: 'D1_synth_card', family: 'D_multi_instrument', apps: ['charmap', 'calculator', 'texteditor'],
      goal: "Build a spec card in texteditor for symbol 'upwards arrow' and Programmer expression 19*7+13 as 'Glyph: <CODEPOINT> | Hex: <HEX>'",
      seed: () => {},
      verify: (bus, res) => {
        const ed = vb.parseView(bus.view('texteditor'));
        return hasText(ed, 'Glyph: U+2191 | Hex: HEX 92') && hasSelected(ed, 'Word Wrap') && res.outcome === 'synthesized';
      },
    },
    {
      id: 'D2_synth_card', family: 'D_multi_instrument', apps: ['charmap', 'calculator', 'texteditor'],
      goal: "Build a spec card in texteditor for symbol 'downwards arrow' and Programmer expression 25*16-75 as 'Glyph: <CODEPOINT> | Hex: <HEX>'",
      seed: () => {},
      verify: (bus, res) => {
        const ed = vb.parseView(bus.view('texteditor'));
        return hasText(ed, 'Glyph: U+2193 | Hex: HEX 145') && hasSelected(ed, 'Word Wrap') && res.outcome === 'synthesized';
      },
    },
    {
      id: 'D3_synth_card', family: 'D_multi_instrument', apps: ['charmap', 'calculator', 'texteditor'],
      goal: "Build a spec card in texteditor for symbol 'omega' and Programmer expression 144/12+35 as 'Glyph: <CODEPOINT> | Hex: <HEX>'",
      seed: () => {},
      verify: (bus, res) => {
        const ed = vb.parseView(bus.view('texteditor'));
        const okCp = hasText(ed, 'Glyph: U+03A9 | Hex: HEX 2F') || hasText(ed, 'Glyph: U+03C9 | Hex: HEX 2F');
        return okCp && hasSelected(ed, 'Word Wrap') && res.outcome === 'synthesized';
      },
    },
    {
      id: 'D4_synth_card', family: 'D_multi_instrument', apps: ['charmap', 'calculator', 'texteditor'],
      goal: "Build a spec card in texteditor for symbol 'north east arrow' and Programmer expression (256/16)+89 as 'Glyph: <CODEPOINT> | Hex: <HEX>'",
      seed: () => {},
      verify: (bus, res) => {
        const ed = vb.parseView(bus.view('texteditor'));
        return hasText(ed, 'Glyph: U+2197 | Hex: HEX 69') && hasSelected(ed, 'Word Wrap') && res.outcome === 'synthesized';
      },
    },
  ];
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

function wrapInstrumentBus(bus) {
  const stats = { actsByApp: {}, setArgs: [] };
  const proxy = {
    apps: bus.apps,
    view(app) { return bus.view(app); },
    act(app, op, handle, arg) {
      stats.actsByApp[app] = (stats.actsByApp[app] || 0) + 1;
      if (op === 'set' && arg) stats.setArgs.push(String(arg).toLowerCase());
      return bus.act(app, op, handle, arg);
    },
  };
  return { proxy, stats };
}

function main() {
  const cfgEnv = (typeof process !== 'undefined' && process.env && process.env.BRO_EVAL_CFG)
    ? JSON.parse(process.env.BRO_EVAL_CFG)
    : {};
  const weightsDir = cfgEnv.weightsDir || '/home/j/projects/brolm/weights/hierarchy';
  const outJsonl = cfgEnv.outJsonl || '/tmp/bro_3lvl_eval.jsonl';
  const configs = cfgEnv.configs || ['flat_8l', 'no_critic', 'full_3level'];
  const runFaults = cfgEnv.runFaults !== false;

  fs.writeFileSync(outJsonl, '');
  console.log('[eval] loading 4L-8L micro-model hierarchy once into GPU VRAM...');
  const models = eng.loadHierarchy(bro.lm, weightsDir, ['l1_act', 'l1_critic', 'l1_observe', 'l2_skill', 'l3_meta']);
  const flatModel = configs.indexOf('flat_8l') >= 0 ? bro.lm.loadReflex(weightsDir + '/flat_8l') : null;
  const episodes = buildSuite1Episodes();

  console.log('=== SUITE 1: 20 Held-Out Counterfactual Multi-Window Episodes ===');
  for (const cfg of configs) {
    const bus = vb.spawnLiveDesktop(ALL_APPS);
    try {
      let passCnt = 0;
      for (const ep of episodes) {
        resetLiveDesktop(bus);
        ep.seed(bus);
        const { proxy, stats } = wrapInstrumentBus(bus);
        let res;
        if (cfg === 'flat_8l') {
          res = eng.runFlatBaseline(bro.lm, flatModel, proxy, ep.apps, ep.goal, { maxSteps: 12 });
        } else {
          res = eng.runLevel3Meta(bro.lm, models, proxy, ep.goal, {
            useCritic: cfg === 'full_3level',
            maxTurns: 8,
            maxSkillSteps: 8,
            maxRetries: 2,
          });
        }
        const ok = !!ep.verify(bus, res, stats);
        if (ok) passCnt++;
        const rec = {
          suite: 'suite1', cfg, id: ep.id, family: ep.family, pass: ok,
          outcome: res.outcome, result: res.result,
          totalMs: res.totalMs, totalCalls: res.totalCalls, totalRetries: res.totalRetries || 0,
          smtChecks: res.smtChecks || 0, smtBlocks: res.smtBlocks || 0, smtRepairs: res.smtRepairs || 0,
          actsByApp: stats.actsByApp, trace: res.trace,
        };
        fs.appendFileSync(outJsonl, JSON.stringify(rec) + '\n');
        console.log('  [S1|' + cfg + '] ' + ep.id + ' pass=' + ok +
          ' outcome=' + res.outcome + ' res="' + res.result + '" ms=' + (res.totalMs || 0).toFixed(1));
      }
      console.log('>>> [SUITE 1 | ' + cfg + '] ' + passCnt + ' / ' + episodes.length);
    } finally {
      bus.shutdown();
    }
  }

  if (runFaults) {
    console.log('=== SUITE 2: 8 Fault-Injected Multi-Window Self-Healing Episodes ===');
    const faultIds = new Set([
      'A1_math_corrupt', 'A3_math_corrupt',
      'B1_wcag_fallback', 'B2_wcag_pass',
      'C1_roster_drifted', 'C3_roster_drifted',
      'D1_synth_card', 'D2_synth_card',
    ]);
    const faultEps = episodes.filter(e => faultIds.has(e.id));
    for (const cfg of ['no_critic', 'full_3level']) {
      const bus = vb.spawnLiveDesktop(ALL_APPS);
      try {
        let passCnt = 0;
        for (const ep of faultEps) {
          resetLiveDesktop(bus);
          ep.seed(bus);
          const { proxy, stats } = wrapInstrumentBus(bus);
          const res = eng.runLevel3Meta(bro.lm, models, proxy, ep.goal, {
            useCritic: cfg === 'full_3level',
            maxTurns: 8,
            maxSkillSteps: 8,
            maxRetries: 2,
            injectFault: makeFaultInjector(),
          });
          const ok = !!ep.verify(bus, res, stats);
          if (ok) passCnt++;
          const rec = {
            suite: 'suite2_fault', cfg, id: ep.id, family: ep.family, pass: ok,
            outcome: res.outcome, result: res.result,
            totalMs: res.totalMs, totalCalls: res.totalCalls, totalRetries: res.totalRetries || 0,
            smtChecks: res.smtChecks || 0, smtBlocks: res.smtBlocks || 0, smtRepairs: res.smtRepairs || 0,
            actsByApp: stats.actsByApp, trace: res.trace,
          };
          fs.appendFileSync(outJsonl, JSON.stringify(rec) + '\n');
          console.log('  [S2|' + cfg + '] ' + ep.id + ' pass=' + ok +
            ' retries=' + (res.totalRetries || 0) + ' outcome=' + res.outcome +
            ' ms=' + (res.totalMs || 0).toFixed(1));
        }
        console.log('>>> [SUITE 2 | ' + cfg + '] ' + passCnt + ' / ' + faultEps.length);
      } finally {
        bus.shutdown();
      }
    }
  }
}

main();
