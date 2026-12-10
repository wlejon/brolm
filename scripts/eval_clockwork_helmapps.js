// Live GPU Evaluation Harness for Stacked 3-Layer Sliver Clockwork Loops on real helmapps.
// Modes (passed via scriptArgs):
//   single <app> <taskIndex> <configName> <sliverDir>   (configName: open|mono|two|clockwork)
//   fault  <app> <faultIndex> <configName> <sliverDir>  (configName: two|clockwork)
//   router <sliverDir>                                  (evaluates sliver-router on 5 cross-app goals)
//   stage  <app> <goalText> <carry> <sliverDir>         (executes 1 stage of cross-app pipeline + prints extracted value)

'use strict';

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

function makeFaultInjector(app) {
  return function(step, chosen, parsed) {
    if (step !== 0) return null;
    const chosenCtrl = parsed.enabledControls.find(c => c.handle === chosen.handle);
    const chosenName = chosenCtrl ? chosenCtrl.name : '';
    // Inject a genuine misfire on step 0: click an already-selected radio/button (no-op)
    // or an unrelated button whose name differs from the intended target!
    const sameSel = parsed.enabledControls.find(c => c.flags.indexOf('*') >= 0 && c.handle !== chosen.handle && c.name !== chosenName);
    if (sameSel) return { op: 'click', handle: sameSel.handle, arg: '' };
    const altBtn = parsed.enabledControls.find(c => c.role === 'button' && c.handle !== chosen.handle && c.name !== chosenName && c.name !== 'Clear');
    if (altBtn) return { op: 'click', handle: altBtn.handle, arg: '' };
    return null;
  };
}

function clearAppArgPollution(app) {
  if (app !== 'charmap') return;
  const p = cw.parseAndExpandView(ctl('view'));
  const sb = p.enabledControls.find(c => c.role === 'textbox' && c.name === 'Search characters');
  if (sb && sb.value) ctl('set', sb.handle, '');
}

function main() {
  const args = (typeof process !== 'undefined' && process.env && process.env.BRO_EVAL_ARGS)
    ? JSON.parse(process.env.BRO_EVAL_ARGS)
    : ((typeof scriptArgs !== 'undefined' && Array.isArray(scriptArgs)) ? scriptArgs : []);
  const mode = args[0] || 'single';
  advanceTime(120);

  if (mode === 'router') {
    const dir = args[1] || '/home/j/projects/brolm/weights/slivers';
    const router = bro.lm.loadReflex(dir + '/router');
    const g = cw.buildRouterGrammar(bro.lm);
    const suite = sc.buildCrossAppSuite();
    const out = [];
    for (const item of suite) {
      const r = cw.runSliver(router, cw.formatRouterPrompt(item.goal), g, 64);
      out.push({ id: item.id, goal: item.goal, ms: r.ms, margin: r.margin, parsed: r.parsed });
    }
    console.log('RESULT_JSON:' + JSON.stringify(out));
    return;
  }

  if (mode === 'stage') {
    const app = args[1];
    clearAppArgPollution(app);
    const goal = args[2];
    const carry = args[3] || '';
    const dir = args[4] || '/home/j/projects/brolm/weights/slivers';
    const stack = cw.loadSliverStack(bro.lm, dir, ['plan', 'act', 'critic']);
    const effGoal = carry ? goal.replace(/\{CARRY\}/g, carry) : goal;
    const res = cw.runAppClockwork(bro.lm, stack, ctl, effGoal, { useCritic: true, carry, maxSteps: 9, maxRetries: 2 });
    const suite = sc.buildCrossAppSuite();
    const cid = args[5] || '';
    const stNum = parseInt(args[6] || '1', 10);
    let pass = false;
    const found = suite.find(x => x.id === cid);
    if (found) pass = stNum === 1 ? found.verify1(res.finalView) : found.verify2(res.finalView);
    console.log('RESULT_JSON:' + JSON.stringify({
      id: cid, stage: stNum, app, effGoal, pass,
      status: res.status, steps: res.steps, retries: res.retries,
      modelMs: res.modelMs, sliverCalls: res.sliverCalls,
      extracted: res.extracted,
      summary: cw.buildStateSummary(res.finalView),
      trace: res.trace,
    }));
    return;
  }

  const app = args[1];
  clearAppArgPollution(app);
  const taskIdx = parseInt(args[2] || '0', 10);
  const cfg = args[3] || 'clockwork';
  const dir = args[4] || '/home/j/projects/brolm/weights/slivers';
  const allSuites = sc.buildHeldOutSingleAppSuite();
  const tasks = allSuites[app] || [];
  const task = tasks[taskIdx];
  if (!task) throw new Error('invalid task ' + app + '#' + taskIdx);

  let res;
  const injectFault = (mode === 'fault') ? makeFaultInjector(app) : null;
  if (cfg === 'open' || cfg === 'mono') {
    const mono = bro.lm.loadReflex(dir + '/mono');
    res = cw.runMonoLoop(bro.lm, mono, ctl, task.goal, { openLoop: (cfg === 'open'), maxSteps: 9 });
  } else if (cfg === 'two') {
    const stack = cw.loadSliverStack(bro.lm, dir, ['plan', 'act']);
    res = cw.runAppClockwork(bro.lm, stack, ctl, task.goal, { useCritic: false, injectFault, maxSteps: 9, maxRetries: 0 });
  } else {
    const stack = cw.loadSliverStack(bro.lm, dir, ['plan', 'act', 'critic']);
    res = cw.runAppClockwork(bro.lm, stack, ctl, task.goal, { useCritic: true, injectFault, maxSteps: 9, maxRetries: 2 });
  }

  const pass = !!task.verify(res.finalView);
  console.log('RESULT_JSON:' + JSON.stringify({
    mode, app, id: task.id, cfg, goal: task.goal, pass,
    status: res.status, steps: res.steps, retries: res.retries || 0,
    modelMs: res.modelMs, sliverCalls: res.sliverCalls,
    finalSummary: cw.buildStateSummary(res.finalView),
    trace: res.trace,
  }));
}

main();
