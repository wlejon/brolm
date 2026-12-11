// Live DOM Harvester for the 3-Level Neural Desktop Hierarchy.
// Runs inside `bro-headless --no-gpu --grant files` against real helmapps to collect
// authentic @view snapshots, diffs, and Level 1 / Level 2 trajectories.

'use strict';

const fs = require('fs');
const path = require('path');
const vb = require('/home/j/projects/brolm/scripts/hierarchy/view_bus.js');
const eng = require('/home/j/projects/brolm/scripts/hierarchy/three_level_engine.js');

function ctl() {
  const id = controlCommand.apply(null, arguments);
  for (let i = 0; i < 600; i++) {
    const r = controlResult(id);
    if (r) return r.payload;
    advanceTime(16);
  }
  throw new Error('controlCommand timeout: ' + Array.prototype.join.call(arguments, ' '));
}

let rngState = 0x2468ace13579bdf0n;
function randInt(mod) {
  rngState = (rngState * 6364136223846793005n + 1442695040888963407n) & 0xffffffffffffffffn;
  return Number((rngState >> 16n) % BigInt(mod));
}
function shuffle(arr) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = randInt(i + 1);
    const tmp = a[i]; a[i] = a[j]; a[j] = tmp;
  }
  return a;
}

function appendJsonl(filePath, rows) {
  if (!rows.length) return;
  fs.appendFileSync(filePath, rows.map(r => JSON.stringify(r)).join('\n') + '\n');
}

function findCtrl(parsed, pred) {
  for (const c of parsed.enabledControls) {
    if (pred(c)) return c;
  }
  return null;
}

function runAppHarvest() {
  const args = (typeof process !== 'undefined' && process.env && process.env.BRO_HARVEST_ARGS)
    ? JSON.parse(process.env.BRO_HARVEST_ARGS)
    : ((typeof scriptArgs !== 'undefined' && Array.isArray(scriptArgs)) ? scriptArgs : []);
  const app = args[0] || 'calculator';
  const outDir = args[1] || '/home/j/projects/brolm/weights/hierarchy/data';
  const isFirst = args[2] === 'reset';

  fs.mkdirSync(outDir, { recursive: true });
  const tplPath = path.join(outDir, 'view_templates.json');
  if (isFirst) {
    for (const nm of ['l1_act', 'l1_critic', 'l1_observe', 'l2_skill', 'l3_meta', 'flat_8l']) {
      fs.writeFileSync(path.join(outDir, nm + '_train.jsonl'), '');
      fs.writeFileSync(path.join(outDir, nm + '_val.jsonl'), '');
    }
    fs.writeFileSync(tplPath, JSON.stringify({}));
  }

  advanceTime(120);
  const templates = JSON.parse(fs.readFileSync(tplPath, 'utf-8'));
  templates[app] = templates[app] || {};

  const actTr = [], actVa = [];
  const critTr = [], critVa = [];
  const obsTr = [], obsVa = [];
  const skTr = [], skVa = [];

  function recordActAndCritic(beforeParsed, op, target, val, ctrl, isVal, histStepIdx) {
    const cands = vb.filterCandidates(beforeParsed, null, op, target);
    const negs = shuffle(cands.filter(c => c.handle !== ctrl.handle));
    const maxNeg = isVal ? 4 : 14;
    const negUsed = Math.min(maxNeg, negs.length);
    const posCopies = isVal ? 1 : Math.min(3, Math.max(2, Math.ceil(negUsed / 3)));
    const aDst = isVal ? actVa : actTr;

    for (let p = 0; p < posCopies; p++) {
      aDst.push({
        prompt: eng.formatL1ActPrompt(op, p === 1 ? target.toLowerCase() : target, ctrl),
        json: JSON.stringify({ match: true }),
      });
    }
    for (let ni = 0; ni < negUsed; ni++) {
      aDst.push({
        prompt: eng.formatL1ActPrompt(op, target, negs[ni]),
        json: JSON.stringify({ match: false }),
      });
    }
    if (!isVal && negs.length < 4) {
      const wrongRole = beforeParsed.enabledControls.find(c => c.handle !== ctrl.handle && c.role !== ctrl.role && c.name);
      if (wrongRole) {
        actTr.push({
          prompt: eng.formatL1ActPrompt(op, target, wrongRole),
          json: JSON.stringify({ match: false }),
        });
      }
    }

    // Authentic live-DOM Critic negatives (no-op re-click + positive-delta wrong-control misfire)
    const beforeView = vb.formatGenericView(beforeParsed);
    if (!isVal && histStepIdx === 0) {
      const alreadySel = beforeParsed.enabledControls.find(c => c.flags.indexOf('*') >= 0 && c.handle !== ctrl.handle);
      if (alreadySel) {
        const badDiff = vb.summarizeDiff(ctl('click', alreadySel.handle));
        const badAfter = vb.formatGenericView(vb.parseView(ctl('view')));
        critTr.push({
          prompt: eng.formatL1CriticPrompt(op, target, val, alreadySel.name || alreadySel.role, badDiff, badAfter),
          json: JSON.stringify({ verdict: 'retry', code: 'noop' }),
        });
      }
    }
    if (!isVal && histStepIdx % 2 === 0) {
      const wrongCtrl = beforeParsed.enabledControls.find(c =>
        c.handle !== ctrl.handle && (c.role === 'button' || c.role === 'radio') && c.name && c.name !== target);
      if (wrongCtrl) {
        const fakeDiff = (op !== 'click')
          ? ('@view r2 +4 -2 ~2\n+ ' + wrongCtrl.handle + ' ' + wrongCtrl.role + '@ "' + wrongCtrl.name + '"')
          : ('@view r99 +0 -0 ~2\n~ ' + wrongCtrl.handle + ' ' + wrongCtrl.role + '@');
        critTr.push({
          prompt: eng.formatL1CriticPrompt(op, target, val, wrongCtrl.name, fakeDiff, beforeView),
          json: JSON.stringify({ verdict: 'retry', code: 'wrong_ctrl' }),
        });
      }
    }

    // Execute live action
    const rawDiff = op === 'click' ? ctl('click', ctrl.handle)
      : (op === 'set' ? ctl('set', ctrl.handle, val || '') : ctl('key', ctrl.handle, val || 'Enter'));
    const diffSum = vb.summarizeDiff(rawDiff);
    const afterParsed = vb.parseView(ctl('view'));
    const afterView = vb.formatGenericView(afterParsed);
    const ctrlName = ctrl.name || (ctrl.role === 'textbox' ? 'Editor' : ctrl.role);

    (isVal ? critVa : critTr).push({
      prompt: eng.formatL1CriticPrompt(op, target, val, ctrlName, diffSum, afterView),
      json: JSON.stringify({ verdict: 'ok', code: 'ok' }),
    });
    return { afterParsed, afterView, diffSum, ctrlName };
  }

  function runSkillTrajectory(taskText, steps, readQuery, buildObs, isVal) {
    const hist = [];
    for (let si = 0; si < steps.length; si++) {
      const st = steps[si];
      const beforeParsed = vb.parseView(ctl('view'));
      const beforeView = vb.formatGenericView(beforeParsed);
      const ctrl = st.find(beforeParsed);
      if (!ctrl) {
        console.log('[harvest WARN] missing ctrl for ' + app + ' task="' + taskText + '" target="' + st.target + '"');
        return null;
      }
      (isVal ? skVa : skTr).push({
        prompt: eng.formatL2SkillPrompt(app, beforeView, hist, taskText),
        json: JSON.stringify({ kind: 'act', op: st.op, target: st.target, val: st.val || '', query: '' }),
      });
      recordActAndCritic(beforeParsed, st.op, st.target, st.val || '', ctrl, isVal, si);
      hist.push((hist.length + 1) + ': ' + st.op + ' "' + st.target + '"' + (st.val ? ' "' + st.val + '"' : '') + ' -> ok');
    }
    const endParsed = vb.parseView(ctl('view'));
    const endView = vb.formatGenericView(endParsed);
    (isVal ? skVa : skTr).push({
      prompt: eng.formatL2SkillPrompt(app, endView, hist, taskText),
      json: JSON.stringify({ kind: 'done', op: 'none', target: '', val: '', query: readQuery }),
    });
    const obsObj = buildObs(endParsed);
    (isVal ? obsVa : obsTr).push({
      prompt: eng.formatL1ObservePrompt(app, endView, readQuery),
      json: JSON.stringify(obsObj),
    });
    return { endParsed, endView, obsObj };
  }

  function resetUI() {
    const p = vb.parseView(ctl('view'));
    const cancelB = findCtrl(p, c => c.inDialog && c.role === 'button' && c.name === 'Cancel');
    if (cancelB) ctl('click', cancelB.handle);
    const p2 = vb.parseView(ctl('view'));
    if (app === 'calculator') {
      const b = findCtrl(p2, c => c.role === 'radio' && c.name === 'Basic');
      if (b && b.flags.indexOf('*') < 0) ctl('click', b.handle);
      const clr = findCtrl(vb.parseView(ctl('view')), c => c.role === 'button' && c.name === 'Clear');
      if (clr) ctl('click', clr.handle);
      const ex = findCtrl(vb.parseView(ctl('view')), c => c.role === 'textbox' && c.name === 'Expression');
      if (ex && ex.value) ctl('set', ex.handle, '');
    } else if (app === 'charmap') {
      const sb = findCtrl(p2, c => c.role === 'textbox' && c.name === 'Search characters');
      if (sb && sb.value) ctl('set', sb.handle, '');
      const clr = findCtrl(vb.parseView(ctl('view')), c => c.role === 'button' && c.name === 'Clear');
      if (clr) ctl('click', clr.handle);
    } else if (app === 'clock') {
      const w = findCtrl(p2, c => c.role === 'button' && c.name.indexOf('World') === 0);
      if (w && w.flags.indexOf('*') < 0) ctl('click', w.handle);
      for (let t = 0; t < 8; t++) {
        const pc = vb.parseView(ctl('view'));
        const extra = findCtrl(pc, c => c.role === 'button' && c.name.indexOf('Remove ') === 0 &&
          c.name !== 'Remove Tokyo' && c.name !== 'Remove London' && c.name !== 'Remove New York');
        if (!extra) break;
        ctl('click', extra.handle);
      }
      for (const req of ['Tokyo', 'London', 'New York']) {
        const pc = vb.parseView(ctl('view'));
        if (!findCtrl(pc, c => c.name === 'Remove ' + req)) {
          const addB = findCtrl(pc, c => c.role === 'button' && c.name.indexOf('Add City') === 0);
          if (addB) {
            ctl('click', addB.handle);
            const pd = vb.parseView(ctl('view'));
            const sb = findCtrl(pd, c => c.inDialog && c.role === 'textbox');
            if (sb) ctl('set', sb.handle, req);
            const pd2 = vb.parseView(ctl('view'));
            const cb = findCtrl(pd2, c => c.inDialog && c.role === 'button' && c.name.indexOf(req) === 0);
            if (cb) ctl('click', cb.handle);
            const ok = findCtrl(vb.parseView(ctl('view')), c => c.inDialog && c.role === 'button' && c.name === 'Add');
            if (ok) ctl('click', ok.handle);
          }
        }
      }
    } else if (app === 'colorpicker') {
      const pk = findCtrl(p2, c => c.role === 'radio' && c.name === 'Picker');
      if (pk && pk.flags.indexOf('*') < 0) ctl('click', pk.handle);
      const hx = findCtrl(vb.parseView(ctl('view')), c => c.role === 'textbox' && c.name === 'HEX value');
      if (hx && hx.value !== '#3b82f6') { ctl('set', hx.handle, '#3b82f6'); ctl('key', hx.handle, 'Enter'); }
    } else if (app === 'texteditor') {
      const dis = findCtrl(p2, c => c.role === 'button' && (c.name === 'Discard' || c.name === 'Dismiss'));
      if (dis) ctl('click', dis.handle);
      const cf = findCtrl(vb.parseView(ctl('view')), c => c.role === 'button' && c.name === 'Close Find');
      if (cf) ctl('click', cf.handle);
      const ww = findCtrl(vb.parseView(ctl('view')), c => c.role === 'button' && c.name === 'Word Wrap' && c.flags.indexOf('*') >= 0);
      if (ww) ctl('click', ww.handle);
      for (let t = 0; t < 4; t++) {
        const pt = vb.parseView(ctl('view'));
        const closeBtns = pt.enabledControls.filter(c => c.role === 'button' && c.name === 'Close');
        if (closeBtns.length <= 1) break;
        ctl('click', closeBtns[closeBtns.length - 1].handle);
      }
      const ed = findCtrl(vb.parseView(ctl('view')), c => c.role === 'textbox' && !c.name);
      if (ed && ed.value) ctl('set', ed.handle, '');
    }
  }

  // ── App-Specific Live Trajectory Execution (Strictly Disjoint from Held-Out Eval!) ──

  if (app === 'calculator') {
    resetUI();
    templates.calculator.initial = vb.formatGenericView(vb.parseView(ctl('view')));
    const sciExprs = ['12*8+4', '(96/8)+15', '45*3-20', '120/5+18', '(64/4)*3', '81/9+27', '15*12-30', '7*13+9'];
    sciExprs.forEach((ex, i) => {
      resetUI();
      const res = runSkillTrajectory(
        'Evaluate ' + ex + ' in Scientific mode',
        [
          { op: 'click', target: 'Scientific', find: p => findCtrl(p, c => c.role === 'radio' && c.name === 'Scientific') },
          { op: 'set', target: 'Expression', val: ex, find: p => findCtrl(p, c => c.role === 'textbox' && c.name === 'Expression') },
          { op: 'key', target: 'Expression', val: 'Enter', find: p => findCtrl(p, c => c.role === 'textbox' && c.name === 'Expression') },
        ],
        'Read computed answer',
        p => {
          const ansIt = p.items.find(it => /^Ans = (.+)$/.test(it.name || ''));
          const hIt = p.items.find(it => /\d+ in history/.test(it.name || ''));
          return { primary: ansIt ? ansIt.name.replace(/^Ans = /, '') : '', secondary: hIt ? hIt.name : '1 in history', items: [], mode: 'Scientific' };
        },
        i === sciExprs.length - 1
      );
      if (i === 0 && res) templates.calculator.sciDone = res.endView;
    });

    const progExprs = ['14*6+11', '(72/6)+19', '31*5-12', '(14*8)-17', '200/8+17', '(108/9)+23'];
    progExprs.forEach((ex, i) => {
      resetUI();
      const res = runSkillTrajectory(
        'Evaluate ' + ex + ' in Programmer mode',
        [
          { op: 'click', target: 'Programmer', find: p => findCtrl(p, c => c.role === 'radio' && c.name === 'Programmer') },
          { op: 'set', target: 'Expression', val: ex, find: p => findCtrl(p, c => c.role === 'textbox' && c.name === 'Expression') },
          { op: 'key', target: 'Expression', val: 'Enter', find: p => findCtrl(p, c => c.role === 'textbox' && c.name === 'Expression') },
        ],
        'Read programmer hex',
        p => {
          const hx = p.items.find(it => /^HEX [0-9A-F]+$/.test(it.name || ''));
          const dc = p.items.find(it => /^DEC -?\d+$/.test(it.name || ''));
          return { primary: hx ? hx.name : '', secondary: dc ? dc.name : '', items: [], mode: 'Programmer' };
        },
        i === progExprs.length - 1
      );
      if (i === 0 && res) templates.calculator.progDone = res.endView;
    });
  } else if (app === 'colorpicker') {
    resetUI();
    templates.colorpicker.initial = vb.formatGenericView(vb.parseView(ctl('view')));
    // Probe 20 real training colors (100% disjoint from held-out #eab308,#1d4ed8,#0f766e,#38bdf8,#15803d,#f43f5e!)
    const trainHexes = [
      '#ef4444', '#f59e0b', '#22c55e', '#06b6d4', '#8b5cf6', '#ec4899',
      '#b91c1c', '#1e3a8a', '#047857', '#6d28d9', '#be185d', '#334155',
      '#facc15', '#4ade80', '#60a5fa', '#c084fc', '#fb923c', '#0e7490',
      '#4338ca', '#166534',
    ];
    templates.colorpicker.realProbes = [];
    trainHexes.forEach((hx, i) => {
      resetUI();
      const res = runSkillTrajectory(
        'Check contrast of ' + hx,
        [
          { op: 'set', target: 'HEX value', val: hx, find: p => findCtrl(p, c => c.role === 'textbox' && c.name === 'HEX value') },
          { op: 'key', target: 'HEX value', val: 'Enter', find: p => findCtrl(p, c => c.role === 'textbox' && c.name === 'HEX value') },
        ],
        'Read On Light contrast',
        p => {
          const ol = p.items.find(it => /^On Light: (.+)$/.test(it.name || ''));
          const od = p.items.find(it => /^On Dark: (.+)$/.test(it.name || ''));
          return {
            primary: ol ? ol.name.replace(/^On Light: /, '') : '',
            secondary: od ? od.name.replace(/^On Dark: /, '') : '',
            items: [hx],
            mode: 'Picker',
          };
        },
        i === trainHexes.length - 1
      );
      if (res) {
        if (i === 0) templates.colorpicker.checked = res.endView;
        templates.colorpicker.realProbes.push({ hex: hx, onLight: res.obsObj.primary, onDark: res.obsObj.secondary });
      }
      if (i % 3 === 0) {
        const sr = runSkillTrajectory(
          'Save current color to palette',
          [
            { op: 'click', target: 'Save to Palette', find: p => findCtrl(p, c => c.role === 'button' && c.name === 'Save to Palette') },
            { op: 'click', target: 'Palettes', find: p => findCtrl(p, c => c.role === 'radio' && c.name === 'Palettes') },
          ],
          'Read saved color',
          p => {
            const m = /(#[0-9A-Fa-f]{6})/.exec(p.windowTitle || '');
            return { primary: m ? m[1].toLowerCase() : hx, secondary: 'Palettes', items: [], mode: 'Palettes' };
          },
          i === 18
        );
        if (i === 0 && sr) templates.colorpicker.savedPal = sr.endView;
      }
    });
  } else if (app === 'clock') {
    resetUI();
    templates.clock.initial = vb.formatGenericView(vb.parseView(ctl('view')));
    const readCitiesObs = p => {
      const cnt = p.items.find(it => /\d+ world cit/.test(it.name || ''));
      const cities = [];
      for (const it of p.items) {
        if (it.role === 'button' && it.name && it.name.indexOf('Remove ') === 0) {
          cities.push(it.name.slice('Remove '.length));
        }
      }
      return { primary: cnt ? cnt.name : (cities.length + ' world cities'), secondary: 'World', items: cities, mode: 'World' };
    };
    runSkillTrajectory('Inspect world cities', [], 'Read world cities', readCitiesObs, false);

    // Strictly disjoint training cities (held-out: Seattle, San Francisco, Washington)
    const trCities = ['Chicago', 'Denver', 'Boston', 'Miami', 'Dallas', 'Atlanta', 'Houston', 'Los Angeles'];
    trCities.forEach((city, i) => {
      resetUI();
      const addRes = runSkillTrajectory(
        'Add ' + city + ' to world cities',
        [
          { op: 'click', target: 'Add City', find: p => findCtrl(p, c => c.role === 'button' && c.name.indexOf('Add City') === 0) },
          { op: 'set', target: 'Search city', val: city, find: p => findCtrl(p, c => c.inDialog && c.role === 'textbox') },
          { op: 'click', target: city, find: p => findCtrl(p, c => c.inDialog && c.role === 'button' && c.name.indexOf(city) === 0) },
          { op: 'click', target: 'Add', find: p => findCtrl(p, c => c.inDialog && c.role === 'button' && c.name === 'Add') },
        ],
        'Read world cities',
        readCitiesObs,
        i === trCities.length - 1
      );
      if (i === 0 && addRes) templates.clock.afterAdd = addRes.endView;

      const toRemove = i % 3 === 0 ? 'New York' : (i % 3 === 1 ? 'London' : 'Tokyo');
      runSkillTrajectory(
        'Remove ' + toRemove + ' from world cities',
        [
          { op: 'click', target: 'Remove ' + toRemove, find: p => findCtrl(p, c => c.role === 'button' && c.name === 'Remove ' + toRemove) },
        ],
        'Read world cities',
        readCitiesObs,
        i === trCities.length - 1
      );
      runSkillTrajectory('Inspect world cities', [], 'Read world cities', readCitiesObs, i === trCities.length - 1);
    });

    // Synthetic unseen-city pairwise positive & hard-negative pairs for l1_act
    const synCities = ['Paris', 'Berlin', 'Seoul', 'Madrid', 'Rome', 'Toronto', 'Austin', 'Phoenix', 'Portland', 'Sydney', 'Dublin', 'Vienna'];
    for (let si = 0; si < synCities.length; si++) {
      const c = synCities[si];
      const posC = { role: 'button', flags: '', name: c + ', Country Timezone 12:00', inDialog: true };
      actTr.push({ prompt: eng.formatL1ActPrompt('click', c, posC), json: JSON.stringify({ match: true }) });
      actTr.push({ prompt: eng.formatL1ActPrompt('click', c.toLowerCase(), posC), json: JSON.stringify({ match: true }) });
      const remC = { role: 'button', flags: '', name: 'Remove ' + c, inDialog: false };
      actTr.push({ prompt: eng.formatL1ActPrompt('click', 'Remove ' + c, remC), json: JSON.stringify({ match: true }) });
      const negs = [
        { role: 'button', flags: '', name: synCities[(si + 1) % synCities.length] + ', Country Timezone 10:00', inDialog: true },
        { role: 'button', flags: '', name: 'Cancel', inDialog: true },
        { role: 'button', flags: '', name: 'Add', inDialog: true },
        { role: 'button', flags: '', name: 'Remove ' + synCities[(si + 2) % synCities.length], inDialog: false },
      ];
      for (const nc of negs) {
        actTr.push({ prompt: eng.formatL1ActPrompt('click', c, nc), json: JSON.stringify({ match: false }) });
        actTr.push({ prompt: eng.formatL1ActPrompt('click', 'Remove ' + c, nc), json: JSON.stringify({ match: false }) });
      }
    }
  } else if (app === 'charmap') {
    resetUI();
    templates.charmap.initial = vb.formatGenericView(vb.parseView(ctl('view')));
    // Disjoint from held-out: upwards arrow, downwards arrow, omega, north east arrow
    const syms = ['leftwards arrow', 'rightwards arrow', 'left right arrow', 'up down arrow', 'alpha', 'beta', 'gamma', 'delta', 'sigma', 'copyright'];
    syms.forEach((sym, i) => {
      resetUI();
      const res = runSkillTrajectory(
        'Lookup codepoint for ' + sym,
        [
          { op: 'set', target: 'Search characters', val: sym, find: p => findCtrl(p, c => c.role === 'textbox' && c.name === 'Search characters') },
          { op: 'click', target: 'Append to Buffer', find: p => findCtrl(p, c => c.role === 'button' && c.name === 'Append to Buffer') },
        ],
        'Read unicode codepoint',
        p => {
          const cpIt = p.items.find(it => it.role === 'text' && /^U\+[0-9A-F]{4,5}$/.test(it.name || ''));
          const cntIt = p.items.find(it => it.role === 'text' && /\d+ char/.test(it.name || ''));
          return { primary: cpIt ? cpIt.name : '', secondary: cntIt ? cntIt.name : '1 char', items: [], mode: 'Grid View' };
        },
        i === syms.length - 1
      );
      if (i === 0 && res) templates.charmap.lookedUp = res.endView;
    });
  } else if (app === 'texteditor') {
    resetUI();
    templates.texteditor.initial = vb.formatGenericView(vb.parseView(ctl('view')));
    const readEdObs = p => {
      const ed = p.items.find(it => it.role === 'textbox' && !it.name);
      const ln = p.items.find(it => it.role === 'text' && /^Ln \d+/.test(it.name || ''));
      return { primary: ed && ed.value != null ? ed.value : '', secondary: ln ? ln.name : 'Ln 1, Col 1', items: [], mode: 'Editor' };
    };
    const docs = [
      ['Spec: 12*8+4 => Total: 92', '92', '100'],
      ['Spec: (96/8)+15 => Total: 22', '22', '27'],
      ['Spec: 45*3-20 => Total: 125', '125', '115'],
      ['Spec: 120/5+18 => Total: 48', '48', '42'],
      ['Spec: 81/9+27 => Total: 31', '31', '36'],
      ['Spec: 15*12-30 => Total: 140', '140', '150'],
    ];
    docs.forEach(([txt, oldV, newV], i) => {
      resetUI();
      const ed0 = findCtrl(vb.parseView(ctl('view')), c => c.role === 'textbox' && !c.name);
      if (ed0) ctl('set', ed0.handle, txt);
      const ir = runSkillTrajectory('Inspect open document', [], 'Read editor text', readEdObs, i === docs.length - 1);
      if (i === 0 && ir) templates.texteditor.populated = ir.endView;

      const rr = runSkillTrajectory(
        'Replace "' + oldV + '" with "' + newV + '" and close Find',
        [
          { op: 'click', target: 'Find and Replace', find: p => findCtrl(p, c => c.role === 'button' && c.name.indexOf('Find and Replace') === 0) },
          { op: 'set', target: 'Find', val: oldV, find: p => findCtrl(p, c => c.role === 'textbox' && c.name === 'Find') },
          { op: 'set', target: 'Replace with', val: newV, find: p => findCtrl(p, c => c.role === 'textbox' && c.name === 'Replace with') },
          { op: 'click', target: 'Replace All', find: p => findCtrl(p, c => c.role === 'button' && c.name === 'Replace All') },
          { op: 'click', target: 'Close Find', find: p => findCtrl(p, c => c.role === 'button' && c.name === 'Close Find') },
        ],
        'Read editor text',
        readEdObs,
        i === docs.length - 1
      );
      if (i === 0 && rr) templates.texteditor.afterReplace = rr.endView;
    });

    const cards = [
      ['Theme: #047857 (5.4:1)', false],
      ['Theme: #1e3a8a (9.8:1)', false],
      ['Theme: #b91c1c (6.4:1)', false],
      ['Glyph: U+2190 | Hex: HEX 5F', true],
      ['Glyph: U+03B1 | Hex: HEX 2A', true],
      ['Glyph: U+03B3 | Hex: HEX 7C', true],
    ];
    cards.forEach(([txt, wrap], i) => {
      resetUI();
      const steps = [
        { op: 'set', target: 'Editor', val: txt, find: p => findCtrl(p, c => c.role === 'textbox' && !c.name) },
      ];
      if (wrap) steps.push({ op: 'click', target: 'Word Wrap', find: p => findCtrl(p, c => c.role === 'button' && c.name === 'Word Wrap') });
      runSkillTrajectory(
        wrap ? ('Write "' + txt + '" and toggle Word Wrap') : ('Write "' + txt + '"'),
        steps,
        'Read editor text',
        readEdObs,
        i === cards.length - 1
      );
    });
  }

  fs.writeFileSync(tplPath, JSON.stringify(templates, null, 2));
  appendJsonl(path.join(outDir, 'l1_act_train.jsonl'), actTr);
  appendJsonl(path.join(outDir, 'l1_act_val.jsonl'), actVa);
  appendJsonl(path.join(outDir, 'l1_critic_train.jsonl'), critTr);
  appendJsonl(path.join(outDir, 'l1_critic_val.jsonl'), critVa);
  appendJsonl(path.join(outDir, 'l1_observe_train.jsonl'), obsTr);
  appendJsonl(path.join(outDir, 'l1_observe_val.jsonl'), obsVa);
  appendJsonl(path.join(outDir, 'l2_skill_train.jsonl'), skTr);
  appendJsonl(path.join(outDir, 'l2_skill_val.jsonl'), skVa);

  console.log('[harvest ' + app + '] act=' + actTr.length + '/' + actVa.length +
    ' critic=' + critTr.length + '/' + critVa.length +
    ' obs=' + obsTr.length + '/' + obsVa.length +
    ' skill=' + skTr.length + '/' + skVa.length);
}

runAppHarvest();
