'use strict';

// Synthetic multi-institution dataset generator for the 6 Iron Doctrine slivers:
//   d0_gate (3L), d2_command (+copy 4L), d1_quartermaster (+copy 4L),
//   d1_vanguard (+copy 4L pure order synthesis), d1_scorer (2L packed varlen),
//   d3_critic (2L).
// All training squad/anchor names use multi-subword compound words so copy_wk_next
// masters multi-subword open-vocabulary span copying; held-out OOV names
// ("Bastion Kestrel", "Span Helios", "Quarry Obsidian", "Citadel Vesper",
// "Squad Talos", "Squad Zephyr", "Squad Orion") stay strictly excluded from
// both train and val JSONL.

const fs = require('fs');
const path = require('path');
const P = require('/home/j/projects/brolm/scripts/iron_doctrine/prompts.js');

const OUT_DIR = '/home/j/projects/brolm/weights/iron_doctrine/data';
const TOK_PATH = fs.existsSync('/home/j/projects/brolm/weights/Qwen4-35B-A3B/tokenizer.json')
  ? '/home/j/projects/brolm/weights/Qwen4-35B-A3B/tokenizer.json'
  : '/home/j/projects/brolm/weights/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json';

function makeRng(seed) {
  let s = seed >>> 0;
  return function () {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pick(rng, arr) { return arr[Math.floor(rng() * arr.length)]; }
function randInt(rng, lo, hi) { return lo + Math.floor(rng() * (hi - lo + 1)); }

const TRAIN_NORTH = [
  'Bastion North', 'Ridge Sentinel', 'Fortress Anvil', 'Gate Ironwood',
  'Peak Warden', 'Pass Halberd', 'Redoubt Thornwall', 'Watchtower Frostpeak',
  'Rampart Coldridge', 'Bulwark Stonehelm', 'Outpost Greyspire', 'Bastion Ironforge',
];
const TRAIN_SPAN = [
  'Span Alpha', 'Bridge Crossing', 'Causeway Two', 'Archway Delta',
  'Viaduct Echo', 'Ford Meridian', 'Span Coldwater', 'Bridge Valmont',
  'Trestle Ashbrook', 'Span Timberline', 'Crossing Silverrun', 'Archway Rivermark',
];
const TRAIN_QUARRY = [
  'Quarry Cinder', 'Pit Foundry', 'Mine Slag', 'Crater Basalt',
  'Deep Forge', 'Excavation Red', 'Quarry Brimstone', 'Pit Redstone',
  'Mine Coppervein', 'Shaft Ironseam', 'Quarry Shalebreak', 'Foundry Kilnworks',
];
const TRAIN_CITADEL = [
  'Citadel Core', 'Keep Bastion', 'Depot Prime', 'Hub Sovereign',
  'Command Spire', 'Vault Central', 'Citadel Hearthstone', 'Keep Highwatch',
  'Depot Railhead', 'Fortress Crossroads', 'Citadel Keystone', 'Stronghold Crown',
];

// Rich multi-subword squad names (so "Squad <2-to-4-subword>" is heavily trained in copy head!)
const TRAIN_SQUAD_A = [
  'Squad Ironfang', 'Squad Stormwatch', 'Squad Grimward', 'Squad Frostpike',
  'Squad Stoneguard', 'Squad Dreadnought', 'Squad Shieldbearer', 'Squad Halberdier',
  'Squad Steelcrest', 'Squad Dawnbreaker', 'Squad Oathkeeper', 'Squad Highguard',
];
const TRAIN_SQUAD_B = [
  'Squad Windrunner', 'Squad Nighthawk', 'Squad Outrider', 'Squad Skirmisher',
  'Squad Shadowfox', 'Squad Cloudstrider', 'Squad Swiftarrow', 'Squad Wildlynx',
  'Squad Starstalker', 'Squad Ridgehunter', 'Squad Mistwalker', 'Squad Thornrider',
];
const TRAIN_SQUAD_C = [
  'Squad Ashbringer', 'Squad Hellfire', 'Squad Starbreaker', 'Squad Howitzer',
  'Squad Trebuchet', 'Squad Sunburst', 'Squad Firebrand', 'Squad Ironcannon',
  'Squad Thunderclap', 'Squad Brimstone', 'Squad Earthshaker', 'Squad Skyhammer',
];

const WEATHERS = ['clear', 'overcast', 'rain', 'gusts'];
const AMBIENTS = ['patrol', 'mining', 'sweep', 'radar'];
const DOCTRINES = ['BULWARK', 'ELASTIC_AMBUSH', 'SCORCHED_SPAN'];
const HISTORIES = [
  'steady -> steady',
  'patrol -> north_probe',
  'resupply -> steady',
  'span_repair -> steady',
  'flank_screen -> steady',
  'quarry_haul -> steady',
];

function sampleNames(rng) {
  return {
    north: pick(rng, TRAIN_NORTH),
    span: pick(rng, TRAIN_SPAN),
    quarry: pick(rng, TRAIN_QUARRY),
    citadel: pick(rng, TRAIN_CITADEL),
  };
}

function sampleSquads(rng) {
  return {
    a: pick(rng, TRAIN_SQUAD_A),
    b: pick(rng, TRAIN_SQUAD_B),
    c: pick(rng, TRAIN_SQUAD_C),
  };
}

function sectorCallsign(names, sector) {
  if (sector === 'north_pass') return names.north;
  if (sector === 'river_span') return names.span;
  if (sector === 'iron_quarry') return names.quarry;
  return names.citadel;
}

function makeGateSample(rng) {
  const tick = randInt(rng, 1, 600);
  const weather = pick(rng, WEATHERS);
  const s = {
    tick,
    weather,
    north: { raiders: randInt(rng, 0, 2), dRaiders: 0, ammo: randInt(rng, 58, 95), ambient: pick(rng, AMBIENTS) },
    span: { raiders: randInt(rng, 0, 1), dRaiders: 0, spanPct: randInt(rng, 78, 100), dSpan: 0, ambient: pick(rng, AMBIENTS) },
    quarry: { raiders: randInt(rng, 0, 1), dRaiders: 0, ammo: randInt(rng, 58, 95), convoy: pick(rng, ['enroute', 'docked']), ambient: pick(rng, AMBIENTS) },
    citadel: { depot: randInt(rng, 60, 115), convoyHit: 0, breakthrough: 0 },
  };
  let target = { wake: false, urgency: 0, sector: 'none', event: 'steady' };

  const roll = rng();
  if (roll < 0.44) {
    if (rng() < 0.3) s.north.dRaiders = 1;
    if (rng() < 0.3) s.span.dSpan = -1;
  } else if (roll < 0.56) {
    s.north.raiders = randInt(rng, 6, 12);
    s.north.dRaiders = randInt(rng, 3, 7);
    target = { wake: true, urgency: 2, sector: 'north_pass', event: 'ambush' };
  } else if (roll < 0.68) {
    s.span.raiders = randInt(rng, 5, 10);
    s.span.dRaiders = randInt(rng, 3, 6);
    s.span.spanPct = randInt(rng, 18, 48);
    s.span.dSpan = -randInt(rng, 18, 40);
    target = { wake: true, urgency: 3, sector: 'river_span', event: 'bridge_damage' };
  } else if (roll < 0.78) {
    s.span.raiders = randInt(rng, 6, 11);
    s.span.dRaiders = randInt(rng, 3, 6);
    s.span.spanPct = randInt(rng, 74, 98);
    s.span.dSpan = -randInt(rng, 1, 4);
    target = { wake: true, urgency: 2, sector: 'river_span', event: 'ambush' };
  } else if (roll < 0.87) {
    const sec = rng() < 0.5 ? 'north_pass' : 'iron_quarry';
    if (sec === 'north_pass') s.north.ammo = randInt(rng, 8, 22);
    else s.quarry.ammo = randInt(rng, 8, 22);
    target = { wake: true, urgency: 2, sector: sec, event: 'ammo_starve' };
  } else if (roll < 0.94) {
    s.quarry.raiders = randInt(rng, 5, 9);
    s.quarry.dRaiders = randInt(rng, 2, 5);
    s.quarry.convoy = 'ambushed';
    s.citadel.convoyHit = 1;
    target = { wake: true, urgency: 3, sector: 'iron_quarry', event: 'flank_feint' };
  } else {
    s.citadel.breakthrough = 1;
    s.north.raiders = randInt(rng, 9, 14);
    s.north.dRaiders = randInt(rng, 4, 7);
    target = { wake: true, urgency: 3, sector: 'citadel', event: 'breakthrough' };
  }
  return { prompt: P.formatGatePrompt(s), json: JSON.stringify(target) };
}

function solveCommand(s) {
  const focus = sectorCallsign(s.names, s.sector);
  if (s.criticFault === 'convoy_ambushed') {
    return { posture: 'counter_flank', focus, reserveMin: 25, priority: 'vanguard' };
  }
  if (s.criticFault === 'span_collapsed') {
    return { posture: 'bridge_denial', focus: s.names.span, reserveMin: 25, priority: 'engineers' };
  }
  if (s.criticFault === 'ammo_critical' || s.event === 'ammo_starve') {
    return { posture: 'surge_resupply', focus, reserveMin: 15, priority: 'quartermaster' };
  }
  if (s.event === 'bridge_damage') {
    if (s.doctrine === 'SCORCHED_SPAN') {
      return { posture: 'bridge_denial', focus: s.names.span, reserveMin: 35, priority: 'vanguard' };
    }
    return { posture: 'fortify', focus: s.names.span, reserveMin: 25, priority: 'engineers' };
  }
  if (s.event === 'flank_feint') {
    if (s.doctrine === 'ELASTIC_AMBUSH') {
      return { posture: 'elastic_lure', focus, reserveMin: 25, priority: 'vanguard' };
    }
    return { posture: 'counter_flank', focus, reserveMin: 25, priority: 'vanguard' };
  }
  if (s.event === 'breakthrough') {
    return { posture: 'fortify', focus: s.names.citadel, reserveMin: 15, priority: 'vanguard' };
  }
  if (s.doctrine === 'ELASTIC_AMBUSH') {
    return { posture: 'elastic_lure', focus, reserveMin: 25, priority: 'vanguard' };
  }
  if (s.doctrine === 'SCORCHED_SPAN' && s.sector === 'river_span') {
    return { posture: 'bridge_denial', focus: s.names.span, reserveMin: 35, priority: 'vanguard' };
  }
  return { posture: 'fortify', focus, reserveMin: 25, priority: 'vanguard' };
}

function makeCommandSample(rng) {
  const names = sampleNames(rng);
  const doctrine = pick(rng, DOCTRINES);
  const events = ['ambush', 'bridge_damage', 'ammo_starve', 'flank_feint', 'breakthrough'];
  const event = pick(rng, events);
  let sector = 'north_pass';
  if (event === 'bridge_damage') sector = 'river_span';
  else if (event === 'breakthrough') sector = 'citadel';
  else if (event === 'flank_feint') sector = pick(rng, ['iron_quarry', 'river_span']);
  else if (event === 'ammo_starve') sector = pick(rng, ['north_pass', 'iron_quarry']);
  else sector = pick(rng, ['north_pass', 'river_span']);
  const criticFault = rng() < 0.22 ? pick(rng, ['convoy_ambushed', 'span_collapsed', 'ammo_critical']) : 'none';
  const s = {
    doctrine,
    event,
    sector,
    urgency: event === 'bridge_damage' || event === 'breakthrough' ? 3 : 2,
    names,
    depot: randInt(rng, 45, 110),
    spanPct: event === 'bridge_damage' ? randInt(rng, 20, 48) : randInt(rng, 68, 100),
    frontAmmo: event === 'ammo_starve' ? randInt(rng, 10, 24) : randInt(rng, 45, 90),
    freeConvoys: randInt(rng, 1, 3),
    history: pick(rng, HISTORIES),
    criticFault,
  };
  return { prompt: P.formatCommandPrompt(s), json: JSON.stringify(solveCommand(s)) };
}

function solveQuartermaster(s) {
  const tier = s.maxSpend >= 50 ? 'high' : (s.maxSpend >= 35 ? 'mid' : 'low');
  const convoys = Math.max(1, Math.min(s.freeConvoys, tier === 'high' ? 2 : 1));
  let task = 'fortify_choke';
  if (s.criticFault === 'convoy_ambushed' || s.posture === 'counter_flank') task = 'escort_haul';
  else if (s.spanPct < 55 && s.posture !== 'bridge_denial') task = 'repair_span';
  else if (s.posture === 'surge_resupply' || s.frontAmmo < 30) task = 'resupply_front';

  let ammo = 10, fuel = 5, steel = 10;
  if (task === 'repair_span') {
    if (tier === 'high') { ammo = 15; fuel = 10; steel = 25; }
    else if (tier === 'mid') { ammo = 10; fuel = 5; steel = 20; }
    else { ammo = 5; fuel = 5; steel = 15; }
  } else if (task === 'resupply_front') {
    if (tier === 'high') { ammo = 30; fuel = 15; steel = 5; }
    else if (tier === 'mid') { ammo = 20; fuel = 10; steel = 5; }
    else { ammo = 15; fuel = 5; steel = 5; }
  } else if (task === 'escort_haul') {
    if (tier === 'high') { ammo = 25; fuel = 15; steel = 10; }
    else if (tier === 'mid') { ammo = 15; fuel = 10; steel = 10; }
    else { ammo = 10; fuel = 10; steel = 5; }
  } else {
    if (tier === 'high') { ammo = 20; fuel = 10; steel = 20; }
    else if (tier === 'mid') { ammo = 15; fuel = 5; steel = 15; }
    else { ammo = 10; fuel = 5; steel = 10; }
  }
  const target = task === 'repair_span' ? s.names.span : s.focus;
  return { ammo, fuel, steel, convoys, target, task };
}

function makeQuartermasterSample(rng) {
  const names = sampleNames(rng);
  const posture = pick(rng, ['fortify', 'counter_flank', 'elastic_lure', 'bridge_denial', 'surge_resupply']);
  const priority = pick(rng, ['vanguard', 'quartermaster', 'engineers']);
  const sector = pick(rng, ['north_pass', 'river_span', 'iron_quarry', 'citadel']);
  const focus = sectorCallsign(names, sector);
  const maxSpend = pick(rng, [25, 30, 35, 40, 45, 50, 55, 65, 75]);
  const freeConvoys = randInt(rng, 1, 3);
  const spanPct = posture === 'bridge_denial' ? randInt(rng, 25, 45) : (rng() < 0.32 ? randInt(rng, 22, 48) : randInt(rng, 68, 100));
  const frontAmmo = posture === 'surge_resupply' ? randInt(rng, 10, 24) : randInt(rng, 38, 90);
  const criticFault = rng() < 0.18 ? 'convoy_ambushed' : 'none';
  const s = { posture, priority, focus, names, maxSpend, freeConvoys, spanPct, frontAmmo, criticFault };
  return { prompt: P.formatQuartermasterPrompt(s), json: JSON.stringify(solveQuartermaster(s)) };
}

function solveVanguard(s) {
  if (s.convoyHit) {
    return { order: 'screen_convoy', anchor: s.names.quarry, squad: s.squads.b };
  }
  if (s.posture === 'elastic_lure') {
    return { order: 'fall_back_lure', anchor: s.names.north, squad: s.squads.a };
  }
  if (s.posture === 'bridge_denial') {
    return { order: 'flank_raid', anchor: s.names.span, squad: s.squads.c };
  }
  if (s.posture === 'counter_flank') {
    return { order: 'flank_raid', anchor: s.focus, squad: s.squads.b };
  }
  if (s.posture === 'surge_resupply') {
    return { order: 'screen_convoy', anchor: s.focus, squad: s.squads.b };
  }
  if (s.sector === 'citadel' || s.event === 'breakthrough') {
    return { order: 'counter_push', anchor: s.names.citadel, squad: s.squads.a };
  }
  return { order: 'hold_choke', anchor: s.focus, squad: s.squads.a };
}

function makeVanguardState(rng) {
  const names = sampleNames(rng);
  const squads = sampleSquads(rng);
  const doctrine = pick(rng, DOCTRINES);
  const posture = pick(rng, ['fortify', 'counter_flank', 'elastic_lure', 'bridge_denial', 'surge_resupply']);
  const sector = pick(rng, ['north_pass', 'river_span', 'iron_quarry', 'citadel']);
  const event = sector === 'citadel' ? 'breakthrough' : pick(rng, ['ambush', 'bridge_damage', 'flank_feint', 'ammo_starve']);
  const focus = sectorCallsign(names, sector);
  const convoyHit = rng() < 0.16;
  return {
    doctrine, posture, event, sector, focus, squads, names,
    spanPct: event === 'bridge_damage' ? randInt(rng, 22, 48) : randInt(rng, 68, 98),
    frontAmmo: event === 'ammo_starve' ? randInt(rng, 12, 26) : randInt(rng, 45, 90),
    convoyHit,
  };
}

function makeVanguardOrderSample(rng) {
  const s = makeVanguardState(rng);
  return { prompt: P.formatVanguardOrderPrompt(s), json: JSON.stringify(solveVanguard(s)) };
}

function makeScorerPair(rng) {
  const s = makeVanguardState(rng);
  const best = solveVanguard(s);
  const altOrders = ['hold_choke', 'flank_raid', 'screen_convoy', 'fall_back_lure', 'counter_push'].filter((o) => o !== best.order);
  const rivalPool = [
    { squad: s.squads.a, order: 'hold_choke', anchor: s.focus },
    { squad: s.squads.a, order: 'fall_back_lure', anchor: s.names.north },
    { squad: s.squads.b, order: 'flank_raid', anchor: s.focus },
    { squad: s.squads.b, order: 'screen_convoy', anchor: s.names.quarry },
    { squad: s.squads.b, order: 'screen_convoy', anchor: s.focus },
    { squad: s.squads.c, order: 'flank_raid', anchor: s.names.span },
    { squad: s.squads.a, order: 'counter_push', anchor: s.names.citadel },
  ].filter((c) => !(c.squad === best.squad && c.order === best.order && c.anchor === best.anchor));
  const negCross1 = pick(rng, rivalPool);
  const negCross2 = rivalPool[(rivalPool.indexOf(negCross1) + 1 + Math.floor(rng() * Math.max(1, rivalPool.length - 1))) % rivalPool.length];
  const negOrder = { squad: best.squad, order: pick(rng, altOrders), anchor: best.anchor };
  return [
    { prompt: P.formatVanguardScorePrompt(s, best), json: 'true' },
    { prompt: P.formatVanguardScorePrompt(s, best), json: 'true' },
    { prompt: P.formatVanguardScorePrompt(s, best), json: 'true' },
    { prompt: P.formatVanguardScorePrompt(s, negCross1), json: 'false' },
    { prompt: P.formatVanguardScorePrompt(s, negCross2), json: 'false' },
    { prompt: P.formatVanguardScorePrompt(s, negOrder), json: 'false' },
  ];
}

function makeCriticSample(rng) {
  const s = {
    posture: pick(rng, ['fortify', 'counter_flank', 'elastic_lure', 'bridge_denial', 'surge_resupply']),
    order: pick(rng, ['hold_choke', 'flank_raid', 'screen_convoy', 'fall_back_lure', 'counter_push']),
    task: pick(rng, ['repair_span', 'fortify_choke', 'escort_haul', 'resupply_front']),
    convoys: randInt(rng, 1, 3),
    convoyHit: 0,
    spanPctAfter: randInt(rng, 60, 100),
    frontAmmoAfter: randInt(rng, 45, 95),
    raidersRepelled: 1,
    breachRisk: 0,
  };
  let target = { verdict: 'verified', fault: 'none' };
  const r = rng();
  if (r < 0.36) {
  } else if (r < 0.54) {
    s.convoyHit = 1;
    s.raidersRepelled = 0;
    target = { verdict: 'replan_escort', fault: 'convoy_ambushed' };
  } else if (r < 0.70) {
    s.spanPctAfter = randInt(rng, 10, 32);
    s.raidersRepelled = 0;
    target = { verdict: 'replan_repair', fault: 'span_collapsed' };
  } else if (r < 0.85) {
    s.frontAmmoAfter = randInt(rng, 5, 22);
    s.raidersRepelled = 0;
    target = { verdict: 'escalate_reserve', fault: 'ammo_critical' };
  } else {
    s.breachRisk = 1;
    s.raidersRepelled = 0;
    target = { verdict: 'escalate_reserve', fault: 'choke_pressured' };
  }
  return { prompt: P.formatCriticPrompt(s), json: JSON.stringify(target) };
}

function writeJsonl(filePath, rows) {
  fs.writeFileSync(filePath, rows.map((r) => JSON.stringify(r)).join('\n') + '\n');
}

function main() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const rng = makeRng(20261212);

  const gateTr = [], gateVa = [];
  for (let i = 0; i < 960; i++) gateTr.push(makeGateSample(rng));
  for (let i = 0; i < 120; i++) gateVa.push(makeGateSample(rng));

  const cmdTr = [], cmdVa = [];
  for (let i = 0; i < 960; i++) cmdTr.push(makeCommandSample(rng));
  for (let i = 0; i < 120; i++) cmdVa.push(makeCommandSample(rng));

  const qmTr = [], qmVa = [];
  for (let i = 0; i < 960; i++) qmTr.push(makeQuartermasterSample(rng));
  for (let i = 0; i < 120; i++) qmVa.push(makeQuartermasterSample(rng));

  const vgTr = [], vgVa = [];
  for (let i = 0; i < 960; i++) vgTr.push(makeVanguardOrderSample(rng));
  for (let i = 0; i < 120; i++) vgVa.push(makeVanguardOrderSample(rng));

  const scTr = [], scVa = [];
  for (let i = 0; i < 400; i++) for (const row of makeScorerPair(rng)) scTr.push(row);
  for (let i = 0; i < 30; i++) for (const row of makeScorerPair(rng)) scVa.push(row);

  const crTr = [], crVa = [];
  for (let i = 0; i < 760; i++) crTr.push(makeCriticSample(rng));
  for (let i = 0; i < 120; i++) crVa.push(makeCriticSample(rng));

  writeJsonl(path.join(OUT_DIR, 'd0_gate_train.jsonl'), gateTr);
  writeJsonl(path.join(OUT_DIR, 'd0_gate_val.jsonl'), gateVa);
  writeJsonl(path.join(OUT_DIR, 'd2_command_train.jsonl'), cmdTr);
  writeJsonl(path.join(OUT_DIR, 'd2_command_val.jsonl'), cmdVa);
  writeJsonl(path.join(OUT_DIR, 'd1_quartermaster_train.jsonl'), qmTr);
  writeJsonl(path.join(OUT_DIR, 'd1_quartermaster_val.jsonl'), qmVa);
  writeJsonl(path.join(OUT_DIR, 'd1_vanguard_train.jsonl'), vgTr);
  writeJsonl(path.join(OUT_DIR, 'd1_vanguard_val.jsonl'), vgVa);
  writeJsonl(path.join(OUT_DIR, 'd1_scorer_train.jsonl'), scTr);
  writeJsonl(path.join(OUT_DIR, 'd1_scorer_val.jsonl'), scVa);
  writeJsonl(path.join(OUT_DIR, 'd3_critic_train.jsonl'), crTr);
  writeJsonl(path.join(OUT_DIR, 'd3_critic_val.jsonl'), crVa);

  const entityStrings = [].concat(
    TRAIN_NORTH, TRAIN_SPAN, TRAIN_QUARRY, TRAIN_CITADEL,
    TRAIN_SQUAD_A, TRAIN_SQUAD_B, TRAIN_SQUAD_C
  );
  const tok = bro.lm.loadTokenizer ? bro.lm.loadTokenizer(TOK_PATH) : new bro.lm.QwenTokenizer(TOK_PATH);
  let multiSubSquads = 0;
  for (const sq of [].concat(TRAIN_SQUAD_A, TRAIN_SQUAD_B, TRAIN_SQUAD_C)) {
    const suffix = sq.replace(/^Squad\s+/, ' ');
    if (tok.encode(suffix).length >= 2) multiSubSquads++;
  }
  const oovSet = new Set();
  for (const s of entityStrings) {
    for (const id of tok.encode(s)) oovSet.add(id);
    for (const id of tok.encode(' ' + s)) oovSet.add(id);
  }
  for (const keep of ['"', ':', ',', '{', '}', ' ', '|', '=', '\n']) {
    for (const id of tok.encode(keep)) oovSet.delete(id);
  }
  const oovIds = Array.from(oovSet).sort((a, b) => a - b);
  fs.writeFileSync(path.join(OUT_DIR, 'oov_ids.json'), JSON.stringify(oovIds));

  console.log('[gen_doctrine_data] wrote 6-sliver datasets to ' + OUT_DIR + ':');
  console.log('  d0_gate:          train=' + gateTr.length + ' val=' + gateVa.length);
  console.log('  d2_command:       train=' + cmdTr.length + ' val=' + cmdVa.length);
  console.log('  d1_quartermaster: train=' + qmTr.length + ' val=' + qmVa.length);
  console.log('  d1_vanguard:      train=' + vgTr.length + ' val=' + vgVa.length + ' (multi-subword squads=' + multiSubSquads + '/36)');
  console.log('  d1_scorer:        train=' + scTr.length + ' val=' + scVa.length);
  console.log('  d3_critic:        train=' + crTr.length + ' val=' + crVa.length);
  console.log('  oov_ids:          ' + oovIds.length + ' entity token IDs');
}

main();
