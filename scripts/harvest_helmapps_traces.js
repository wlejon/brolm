// Live @view Trajectory Harvester for real helmapps (runs inside bro-headless --no-gpu --grant files).
// Emits 1-token control slot pointers (0..31) with random slot permutation augmentation + $0..$3 literal registers.

'use strict';

const fs = require('fs');
const path = require('path');
const cw = require('/home/j/projects/brolm/scripts/sliver_clockwork.js');
const sc = require('/home/j/projects/brolm/scripts/helmapps_scenarios.js');

function ctl() {
  const id = controlCommand.apply(null, arguments);
  for (let i = 0; i < 600; i++) {
    const r = controlResult(id);
    if (r) return r.payload;
    advanceTime(16);
  }
  throw new Error('controlCommand timeout: ' + Array.prototype.join.call(arguments, ' '));
}

function appendJsonl(filePath, rows) {
  if (!rows.length) return;
  fs.appendFileSync(filePath, rows.map(r => JSON.stringify(r)).join('\n') + '\n');
}

let rngState = 0x13579bdf2468ace0n;
function nextRand(mod) {
  rngState = (rngState * 6364136223846793005n + 1442695040888963407n) & 0xffffffffffffffffn;
  return Number((rngState >> 16n) % BigInt(mod));
}

function randomPerm(n) {
  const a = [];
  for (let i = 0; i < n; i++) a.push(i);
  for (let i = n - 1; i > 0; i--) {
    const j = nextRand(i + 1);
    const tmp = a[i]; a[i] = a[j]; a[j] = tmp;
  }
  return a;
}

function runHarvest() {
  const args = (typeof scriptArgs !== 'undefined' && Array.isArray(scriptArgs)) ? scriptArgs : [];
  const app = args[0] || 'calculator';
  const outDir = args[1] || '/home/j/projects/brolm/weights/slivers/data';
  const isFirst = args[2] === 'reset';

  fs.mkdirSync(outDir, { recursive: true });
  if (isFirst) {
    for (const f of ['router', 'plan', 'act', 'critic', 'mono']) {
      fs.writeFileSync(path.join(outDir, f + '_train.jsonl'), '');
      fs.writeFileSync(path.join(outDir, f + '_val.jsonl'), '');
    }
    const rtv = sc.buildRouterTrainVal();
    const rTr = rtv.train.map(x => ({ prompt: cw.formatRouterPrompt(x.goal), json: x.json }));
    const rVa = rtv.val.map(x => ({ prompt: cw.formatRouterPrompt(x.goal), json: x.json }));
    appendJsonl(path.join(outDir, 'router_train.jsonl'), rTr);
    appendJsonl(path.join(outDir, 'router_val.jsonl'), rVa);
    console.log('[harvest] router: train=' + rTr.length + ' val=' + rVa.length);
  }

  advanceTime(120);
  const workflows = sc.buildTrainWorkflows(app);
  const planTr = [], planVa = [];
  const actTr = [], actVa = [];
  const criticTr = [], criticVa = [];
  const monoTr = [], monoVa = [];

  function resetAppUI() {
    const p = cw.parseAndExpandView(ctl('view'));
    for (const it of p.enabledControls) {
      if (it.inDialog && it.role === 'button' && it.name === 'Cancel') { ctl('click', it.handle); break; }
    }
    const p2 = cw.parseAndExpandView(ctl('view'));
    if (app === 'calculator') {
      const b = p2.enabledControls.find(c => c.role === 'radio' && c.name === 'Basic');
      if (b && b.flags.indexOf('*') < 0) ctl('click', b.handle);
      const clr = p2.enabledControls.find(c => c.role === 'button' && c.name === 'Clear');
      if (clr) ctl('click', clr.handle);
      const ex = p2.enabledControls.find(c => c.role === 'textbox' && c.name === 'Expression');
      if (ex && ex.value) ctl('set', ex.handle, '');
    } else if (app === 'charmap') {
      const gv = p2.enabledControls.find(c => c.role === 'radio' && c.name.indexOf('Grid View') === 0);
      if (gv && gv.flags.indexOf('*') < 0) ctl('click', gv.handle);
      const sb = p2.enabledControls.find(c => c.role === 'textbox' && c.name === 'Search characters');
      if (sb && sb.value) ctl('set', sb.handle, '');
      const clr = p2.enabledControls.find(c => c.role === 'button' && c.name === 'Clear');
      if (clr) ctl('click', clr.handle);
    } else if (app === 'clock') {
      const w = p2.enabledControls.find(c => c.role === 'button' && c.name.indexOf('World') === 0);
      if (w && w.flags.indexOf('*') < 0) ctl('click', w.handle);
      for (let tries = 0; tries < 8; tries++) {
        const pc = cw.parseAndExpandView(ctl('view'));
        const extra = pc.enabledControls.find(c =>
          c.role === 'button' && c.name.indexOf('Remove ') === 0 &&
          c.name !== 'Remove Tokyo' && c.name !== 'Remove London' && c.name !== 'Remove New York');
        if (!extra) break;
        ctl('click', extra.handle);
      }
      let pc = cw.parseAndExpandView(ctl('view'));
      if (!pc.enabledControls.find(c => c.name === 'Remove New York')) {
        const addB = pc.enabledControls.find(c => c.role === 'button' && c.name.indexOf('Add City') === 0);
        if (addB) {
          ctl('click', addB.handle);
          const pd = cw.parseAndExpandView(ctl('view'));
          const ny = pd.enabledControls.find(c => c.inDialog && c.role === 'button' && c.name.indexOf('New York') === 0);
          if (ny) ctl('click', ny.handle);
          const okB = pd.enabledControls.find(c => c.inDialog && c.role === 'button' && c.name === 'Add');
          if (okB) ctl('click', okB.handle);
        }
      }
      pc = cw.parseAndExpandView(ctl('view'));
      const moveTokyoUp = pc.enabledControls.find(c => c.role === 'button' && c.name === 'Move Tokyo up');
      if (moveTokyoUp) ctl('click', moveTokyoUp.handle);
    } else if (app === 'colorpicker') {
      const pk = p2.enabledControls.find(c => c.role === 'radio' && c.name === 'Picker');
      if (pk && pk.flags.indexOf('*') < 0) ctl('click', pk.handle);
      const p3 = cw.parseAndExpandView(ctl('view'));
      const hx = p3.enabledControls.find(c => c.role === 'textbox' && c.name === 'HEX value');
      if (hx && hx.value !== '#3b82f6') { ctl('set', hx.handle, '#3b82f6'); ctl('key', hx.handle, 'Enter'); }
    } else if (app === 'texteditor') {
      const cf = p2.enabledControls.find(c => c.role === 'button' && c.name === 'Close Find');
      if (cf) ctl('click', cf.handle);
      const p3 = cw.parseAndExpandView(ctl('view'));
      const ed = p3.enabledControls.find(c => c.role === 'textbox' && !c.name);
      if (ed && ed.value) ctl('set', ed.handle, '');
    }
  }

  let okSteps = 0;
  let negSteps = 0;

  for (let wi = 0; wi < workflows.length; wi++) {
    resetAppUI();
    const w = workflows[wi];
    const isValWf = (wi === workflows.length - 1);
    const hist = [];
    const monoHist = [];
    let aborted = false;

    for (let si = 0; si < w.steps.length; si++) {
      const st = w.steps[si];
      const beforeParsed = cw.parseAndExpandView(ctl('view'));
      const beforeState = cw.buildStateSummary(beforeParsed);
      const sel = cw.selectControls(beforeParsed, null, 32, null);
      const act = st.resolve(beforeParsed);
      if (!act) {
        console.log('[harvest WARN] unresolved step ' + w.id + '#' + si + ' target=' + st.target);
        aborted = true;
        break;
      }
      const slotIdx = sel.controls.findIndex(c => c.handle === act.handle);
      if (slotIdx < 0) {
        console.log('[harvest WARN] target handle not in selected 32 controls: ' + w.id + '#' + si);
        aborted = true;
        break;
      }

      const g0Args = cw.extractGoalArgs(w.goals[0], '');
      const tTarget0 = cw.templatizeVal(st.target, g0Args.argsMap);
      const tVal0 = cw.templatizeVal(st.val, g0Args.argsMap);
      const subForAct = cw.formatSubgoalStr(st.op, st.target, tVal0);
      const subForHist = cw.formatSubgoalStr(st.op, tTarget0, tVal0);

      // 1. Planner samples across all phrasings (using universal $0..$3 registers!)
      for (const g of w.goals) {
        const ga = cw.extractGoalArgs(g, '');
        const planJson = JSON.stringify({
          status: 'act',
          op: st.op,
          target: cw.templatizeVal(st.target, ga.argsMap),
          val: cw.templatizeVal(st.val, ga.argsMap),
        });
        (isValWf ? planVa : planTr).push({
          prompt: cw.formatPlanPrompt(g, beforeParsed.appId, ga.argsMap, beforeState, hist),
          json: planJson,
        });
      }

      // 2. Loop 0 Pairwise Binary Neural Candidate-Scanner Actuator samples:
      //    (TARGET, CAND) -> {"match":true} | {"match":false}
      const cands = cw.filterActCandidates(beforeParsed.enabledControls, null, st.op, st.target);
      if (!cands.some(c => c.handle === act.handle)) {
        console.log('[harvest WARN] target handle not in filtered act candidates: ' + w.id + '#' + si + ' target=' + st.target);
      }
      const negCands = cands.filter(c => c.handle !== act.handle);
      const negPerm = randomPerm(negCands.length);
      const maxNeg = isValWf ? 4 : 16;
      const negUsed = Math.min(maxNeg, negPerm.length);
      const actDst = isValWf ? actVa : actTr;
      // Keep balanced positive:negative ratio (~1:3, capped at 3 copies)
      const posCopies = isValWf ? 1 : Math.min(3, Math.max(2, Math.ceil(negUsed / 3)));
      for (let pi = 0; pi < posCopies; pi++) {
        actDst.push({
          prompt: cw.formatActPairPrompt(st.op, pi === 1 ? st.target.toLowerCase() : st.target, act.ctrl),
          json: JSON.stringify({ match: true }),
        });
      }
      for (let ni = 0; ni < negUsed; ni++) {
        actDst.push({
          prompt: cw.formatActPairPrompt(st.op, st.target, negCands[negPerm[ni]]),
          json: JSON.stringify({ match: false }),
        });
      }
      if (!isValWf && negCands.length < 4) {
        const wrongRole = beforeParsed.enabledControls.find(c => c.handle !== act.handle && c.role !== act.ctrl.role && c.name);
        if (wrongRole) {
          actTr.push({
            prompt: cw.formatActPairPrompt(st.op, st.target, wrongRole),
            json: JSON.stringify({ match: false }),
          });
        }
      }

      // 3. Fair Mono baseline samples (identical 1-token slots + $0..$3 registers + shuffled slot perm!)
      for (const g of w.goals) {
        const ga = cw.extractGoalArgs(g, '');
        const mv = cw.templatizeVal(st.val, ga.argsMap);
        (isValWf ? monoVa : monoTr).push({
          prompt: cw.formatMonoPrompt(g, beforeParsed.appId, ga.argsLine, monoHist, sel.text),
          json: JSON.stringify({ op: st.op, id: String(slotIdx), val: mv }),
        });
        if (!isValWf) {
          const perm = randomPerm(sel.controls.length);
          const selP = cw.selectControls(beforeParsed, null, 32, perm);
          const newIdx = selP.controls.findIndex(c => c.handle === act.handle);
          monoTr.push({
            prompt: cw.formatMonoPrompt(g, beforeParsed.appId, ga.argsLine, monoHist, selP.text),
            json: JSON.stringify({ op: st.op, id: String(newIdx), val: mv }),
          });
        }
      }

      // 4. Authentic Live-DOM Critic negatives (no-op re-click + wrong-button misfire)
      if (!isValWf && si === 0) {
        const alreadySel = beforeParsed.enabledControls.find(c => c.flags.indexOf('*') >= 0 && c.handle !== act.handle);
        if (alreadySel) {
          const badDiff = cw.summarizeDiff(ctl('click', alreadySel.handle));
          const badAfter = cw.buildStateSummary(cw.parseAndExpandView(ctl('view')));
          const badDesc = 'click "' + (alreadySel.name || alreadySel.role) + '"';
          criticTr.push({
            prompt: cw.formatCriticPrompt(w.goals[0], subForAct, badDesc, badDiff, badAfter),
            json: JSON.stringify({ verdict: 'retry', goalDone: false, code: 'noop' }),
          });
          negSteps++;
        }
      }
      if (!isValWf && si % 2 === 0) {
        const wrongCtrl = beforeParsed.enabledControls.find(c => c.handle !== act.handle && (c.role === 'button' || c.role === 'textbox') && c.name && c.name !== st.target);
        if (wrongCtrl) {
          const fakeDesc = 'click "' + wrongCtrl.name + '"';
          // Include no-op, focus-only, AND positive-delta wrong-control diffs (e.g., clicking New Tab instead of set Editor!)
          const fakeDiff = (st.op !== 'click')
            ? ('@view r2 +4 -2 ~2\n+ ' + wrongCtrl.handle + ' ' + wrongCtrl.role + '@ "' + wrongCtrl.name + '"')
            : ((si % 4 === 0)
              ? ('@view r99 +0 -0 ~2\n~ ' + wrongCtrl.handle + ' ' + wrongCtrl.role + '@')
              : ('@view r99 =\n~ ' + wrongCtrl.handle + ' button@'));
          criticTr.push({
            prompt: cw.formatCriticPrompt(w.goals[0], subForAct, fakeDesc, fakeDiff, beforeState),
            json: JSON.stringify({ verdict: 'retry', goalDone: false, code: 'wrong_ctrl' }),
          });
          negSteps++;
        }
      }

      // 5. Execute the true action on the live DOM!
      const rawDiff = cw.execAction(ctl, act.op, act.handle, act.arg);
      const diffSum = cw.summarizeDiff(rawDiff);
      const afterParsed = cw.parseAndExpandView(ctl('view'));
      const afterState = cw.buildStateSummary(afterParsed);
      const ctrlName = act.ctrl.name || (act.ctrl.role === 'textbox' ? 'Editor' : act.ctrl.role);
      const actDesc = act.op + ' "' + ctrlName + '"' + (act.arg ? ' "' + act.arg + '"' : '');
      const isLast = (si === w.steps.length - 1);

      // 6. Critic positive sample (crisp enum code!)
      const criticJson = JSON.stringify({ verdict: 'ok', goalDone: isLast, code: isLast ? 'done' : 'ok' });
      for (const g of w.goals) {
        (isValWf ? criticVa : criticTr).push({
          prompt: cw.formatCriticPrompt(g, subForAct, actDesc, diffSum, afterState),
          json: criticJson,
        });
      }

      hist.push((hist.length + 1) + ': ' + subForHist + ' -> ok');
      monoHist.push((monoHist.length + 1) + ': ' + act.op + ' "' + ctrlName + '"' + (tVal0 ? ' ' + tVal0 : '') + ' | ' + diffSum.split('\n')[0]);
      okSteps++;
    }

    if (!aborted) {
      const finalParsed = cw.parseAndExpandView(ctl('view'));
      const finalState = cw.buildStateSummary(finalParsed);
      const finalSel = cw.selectControls(finalParsed, null, 32, null);
      const planDone = JSON.stringify({ status: 'done', op: 'none', target: '', val: '' });
      const monoDone = JSON.stringify({ op: 'done', id: 'none', val: '' });
      for (const g of w.goals) {
        const ga = cw.extractGoalArgs(g, '');
        (isValWf ? planVa : planTr).push({
          prompt: cw.formatPlanPrompt(g, finalParsed.appId, ga.argsMap, finalState, hist),
          json: planDone,
        });
        (isValWf ? monoVa : monoTr).push({
          prompt: cw.formatMonoPrompt(g, finalParsed.appId, ga.argsLine, monoHist, finalSel.text),
          json: monoDone,
        });
      }
    }
  }

  // Synthetic unseen-city pairwise positive & hard-negative curriculum for `act`
  if (app === 'clock') {
    const synCities = ['Paris', 'Berlin', 'Seoul', 'Madrid', 'Rome', 'Toronto', 'Austin', 'Phoenix', 'Portland', 'Sydney', 'Dublin', 'Vienna'];
    for (let sc_i = 0; sc_i < synCities.length; sc_i++) {
      const targetCity = synCities[sc_i];
      const posCtrl = { role: 'button', name: targetCity + ', Country Timezone 12:00', inDialog: true };
      actTr.push({
        prompt: cw.formatActPairPrompt('click', targetCity, posCtrl),
        json: JSON.stringify({ match: true }),
      });
      actTr.push({
        prompt: cw.formatActPairPrompt('click', targetCity.toLowerCase(), posCtrl),
        json: JSON.stringify({ match: true }),
      });
      const negList = [
        { role: 'button', name: synCities[(sc_i + 1) % synCities.length] + ', Country Timezone 10:00', inDialog: true },
        { role: 'button', name: synCities[(sc_i + 3) % synCities.length] + ', Country Timezone 08:00', inDialog: true },
        { role: 'button', name: 'Cancel', inDialog: true },
        { role: 'button', name: 'Add', inDialog: true },
        { role: 'textbox', name: 'Search city, country, or timezone…', inDialog: true },
      ];
      for (const nc of negList) {
        actTr.push({
          prompt: cw.formatActPairPrompt('click', targetCity, nc),
          json: JSON.stringify({ match: false }),
        });
      }
    }
  }

  appendJsonl(path.join(outDir, 'plan_train.jsonl'), planTr);
  appendJsonl(path.join(outDir, 'plan_val.jsonl'), planVa);
  appendJsonl(path.join(outDir, 'act_train.jsonl'), actTr);
  appendJsonl(path.join(outDir, 'act_val.jsonl'), actVa);
  appendJsonl(path.join(outDir, 'critic_train.jsonl'), criticTr);
  appendJsonl(path.join(outDir, 'critic_val.jsonl'), criticVa);
  appendJsonl(path.join(outDir, 'mono_train.jsonl'), monoTr);
  appendJsonl(path.join(outDir, 'mono_val.jsonl'), monoVa);
  console.log('[harvest ' + app + '] workflows=' + workflows.length + ' okSteps=' + okSteps + ' negCritic=' + negSteps +
    ' | plan=' + planTr.length + '/' + planVa.length +
    ' act=' + actTr.length + '/' + actVa.length +
    ' critic=' + criticTr.length + '/' + criticVa.length +
    ' mono=' + monoTr.length + '/' + monoVa.length);
}

runHarvest();
