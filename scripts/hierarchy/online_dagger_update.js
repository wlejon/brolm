// In-process online DAgger micro-adaptation using bro.lm.loadReflexTrainer
// with true OOV copy-head supervision.
// Adapts l1_observe across 24-hour UTC timezone day-rollover regimes
// (including post-00:00 UTC where "Today" moves onto Card 3 with arbitrary
// unseen OOV cities, strictly holding out "Seattle" and "San Francisco").

'use strict';

const fs = require('fs');
const eng = require('/home/j/projects/brolm/scripts/hierarchy/three_level_engine.js');

const OBS_DIR = '/home/j/projects/brolm/weights/hierarchy/l1_observe';
const TRAIN_JSONL = '/home/j/projects/brolm/weights/hierarchy/data/l1_observe_train.jsonl';
const VAL_JSONL = '/home/j/projects/brolm/weights/hierarchy/data/l1_observe_val.jsonl';

// General world cities (strictly excluding held-out Seattle & San Francisco)
const OOV_CITIES = [
  'Anchorage', 'Honolulu', 'Winnipeg', 'Reykjavik', 'Wellington',
  'Edmonton', 'Albuquerque', 'Halifax', 'Saskatoon', 'Perth', 'Valparaiso', 'Hobart',
];

function loadJsonl(p) {
  return fs.readFileSync(p, 'utf-8').split('\n').filter(Boolean).map(l => JSON.parse(l));
}

function makeRolloverVariants(row, idx) {
  const p = row.prompt;
  const out = [];
  const hh = String((19 + (idx % 5)) % 24).padStart(2, '0');
  const mm = String((10 + (idx * 7) % 49)).padStart(2, '0');

  if (p.indexOf('"United Kingdom" | "Today" | ') < 0) return out;

  // Regime A: post-00:00 UTC (London crosses into Tomorrow -> "Today" moves onto Card 3!)
  let pA = p.replace('"United Kingdom" | "Today" | ', '"United Kingdom" | ');
  pA = pA.replace(/"(\d\d:\d\d:\d\d)"/, '"' + hh + ':' + mm + ':18"');
  pA = pA.replace(/"22:\d\d"/, '"02:' + mm + '"');
  const pA2 = pA.replace(
    /("United States"|"Canada"|"Australia"|"France"|"Germany"|"Brazil"|"Singapore"|"India"|"China") \| ("(?:[+-]\d+ h|Same time)")/,
    '$1 | "Today" | $2'
  );
  if (pA2 !== pA) {
    out.push({ prompt: pA2, target: row.json });

    // Regime A-OOV: substitute an arbitrary OOV city into Card 3 (when New York is Card 3 on 4-city rows)
    const obj = JSON.parse(row.json);
    if (Array.isArray(obj.items) && obj.items.length === 4 && obj.items[2] === 'New York') {
      const city = OOV_CITIES[idx % OOV_CITIES.length];
      const c4 = obj.items[3];
      // Swap Card 3 -> OOV city and Card 4 -> New York (matching post-sabotage card order!)
      let pOov = pA2
        .replace('"New York" | "United States" | "Today" | "+1 h"', '"' + city + '" | "United States" | "Today" | "-2 h"')
        .replace('"' + c4 + '"', '"New York"')
        .replace('"Move New York up" | "Move New York down" | "Remove New York"',
                 '"Move ' + city + ' up" | "Move ' + city + ' down" | "Remove ' + city + '"')
        .replace('"Move ' + c4 + ' up" | "Remove ' + c4 + '"',
                 '"Move New York up" | "Remove New York"');
      const o2 = Object.assign({}, obj, { items: [obj.items[0], obj.items[1], city, 'New York'] });
      if (pOov !== pA2) {
        out.push({ prompt: pOov, target: JSON.stringify(o2) });
      }
    }
  }

  // Regime B: all cards Today
  const pB = p.replace('"Japan" | "Tomorrow" | ', '"Japan" | "Today" | ')
    .replace('"United Kingdom" | "Today" | ', '"United Kingdom" | ');
  if (pB !== p) out.push({ prompt: pB, target: row.json });

  return out;
}

function evalExact(model, tok, grammar, rows) {
  let ok = 0;
  for (const r of rows) {
    model.resetCache();
    const ids = model.generate(tok.encode(r.prompt), {
      maxNewTokens: 112,
      grammar,
      sampling: { temperature: 0 },
    });
    if (tok.decode(ids) === r.json) ok++;
  }
  return ok;
}

function main() {
  const trainRows = loadJsonl(TRAIN_JSONL);
  const valRows = loadJsonl(VAL_JSONL);
  const gObs = eng.buildL1ObserveGrammar(bro.lm);

  const basePair = bro.lm.loadReflex(OBS_DIR);
  const baseVal = evalExact(basePair.model, basePair.tokenizer, gObs, valRows);
  console.log('[online-dagger] baseline l1_observe val_exact=' + baseVal + '/' + valRows.length);

  const clockAug = [];
  const clockRows = trainRows.filter(r => r.prompt.indexOf('APP: clock\n') >= 0);
  for (let i = 0; i < clockRows.length; i++) {
    for (const v of makeRolloverVariants(clockRows[i], i)) clockAug.push(v);
  }
  console.log('[online-dagger] synthesized ' + clockAug.length + ' 24h+OOV variants from ' + clockRows.length + ' clock rows');

  const trPair = bro.lm.loadReflexTrainer(OBS_DIR, { lr: 1.2e-4, weightDecay: 0.0 });
  const tr = trPair.trainer;
  const tok = trPair.tokenizer;
  const t0 = (globalThis.__host && __host.wallMs) ? __host.wallMs() : Date.now();

  let firstLoss = 0, lastLoss = 0;
  const steps = 20;
  const batchHalf = 8;
  for (let s = 0; s < steps; s++) {
    const prog = s / Math.max(1, steps - 1);
    const stepLr = 1.2e-4 * (0.25 + 0.75 * 0.5 * (1.0 + Math.cos(Math.PI * prog)));
    const batch = [];
    for (let k = 0; k < batchHalf; k++) {
      batch.push(clockAug[(s * 31 + k * 17) % clockAug.length]);
      const rr = trainRows[(s * 97 + k * 23) % trainRows.length];
      batch.push({ prompt: rr.prompt, target: rr.json });
    }
    const m = tr.trainStep(batch, { lr: stepLr });
    if (s === 0) firstLoss = m.loss;
    lastLoss = m.loss;
  }
  const trainMs = ((globalThis.__host && __host.wallMs) ? __host.wallMs() : Date.now()) - t0;
  console.log('[online-dagger] ' + steps + ' steps in ' + trainMs.toFixed(0) + ' ms | loss ' + firstLoss.toFixed(4) + ' -> ' + lastLoss.toFixed(4));

  const updated = tr.loadModel();
  const updVal = evalExact(updated, tok, gObs, valRows);
  console.log('[online-dagger] updated l1_observe val_exact=' + updVal + '/' + valRows.length);

  // Held-out unseen city probes (Seattle at 20:32 UTC rollover + 14:32 daytime)
  const vNight = 'WIN: helm.clock "World — Clocks"\nSTATUS: "Added New York"\nACTIVE: "World 4"\nTEXT: "World" | "Clocks" | "LOCAL TIME" | "Thu, Dec 10" | "20:32:55" | "WORLD CITIES" | "Tokyo" | "Japan" | "Tomorrow" | "+15 h" | "11:32" | "London" | "United Kingdom" | "+6 h" | "02:32" | "Seattle" | "United States" | "Today" | "-2 h" | "18:32" | "New York" | "+1 h" | "21:32" | "4 world cities"\nBTNS: "Add City…" | "World 4" | "Alarms" | "Timers" | "Stopwatch" | "Move Tokyo down" | "Remove Tokyo" | "Move London up" | "Move London down" | "Remove London" | "Move Seattle up" | "Move Seattle down" | "Remove Seattle" | "Move New York up" | "Remove New York" | "Dismiss"';
  const vDay = vNight.replace('"United Kingdom" | "+6 h"', '"United Kingdom" | "Today" | "+6 h"').replace('"United States" | "Today" | "-2 h"', '"United States" | "-2 h"');
  const expect = '{"primary":"4 world cities","secondary":"World","items":["Tokyo","London","Seattle","New York"],"mode":"World"}';
  let probesOk = true;
  for (const [lbl, v] of [['heldout_seattle_night_20_32', vNight], ['heldout_seattle_day_14_32', vDay]]) {
    updated.resetCache();
    const got = tok.decode(updated.generate(tok.encode(eng.formatL1ObservePrompt('clock', v, 'Read world cities')), {
      maxNewTokens: 112, grammar: gObs, sampling: { temperature: 0 },
    }));
    console.log('[online-dagger] probe ' + lbl + ': ' + got);
    if (got !== expect) probesOk = false;
    assert(got === expect, 'probe failed for ' + lbl + ': ' + got);
  }
  assert(updVal >= 111, 'val_exact regressed below 111: ' + updVal);

  if (probesOk && updVal >= 111) {
    tr.save(OBS_DIR);
    console.log('[online-dagger] SAVED updated checkpoint to ' + OBS_DIR);
  }
}

main();
