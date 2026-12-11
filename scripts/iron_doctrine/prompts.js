'use strict';

// Canonical ChatML prompt formatters, JSON grammars, VerifiedValidator builder,
// and packed varlen scoreCandidates framing for the 6 Iron Doctrine slivers.
// Mirrored in broworkshop/demos/iron-doctrine/prompts.js.

function wrapChatML(system, user) {
  return '<|im_start|>system\n' + system + '<|im_end|>\n<|im_start|>user\n' + user + '<|im_end|>\n<|im_start|>assistant\n';
}

const SYS_GATE = 'Iron Doctrine L0 sensory gate. Detect genuine frontier crises and ignore ambient noise. Reply with JSON only.';
const SYS_COMMAND = 'Iron Doctrine L2 high command blackboard. Choose strategic posture, focus callsign, reserve floor, and priority institution. Reply with JSON only.';
const SYS_QM = 'Iron Doctrine L1 quartermaster. Allocate ammo, fuel, steel (multiples of 5), convoys, target callsign, and engineering task within budget. Reply with JSON only.';
const SYS_SCORER = 'Iron Doctrine L1 vanguard scorer. Judge whether the candidate squad maneuver matches the posture and theater state. Reply true or false only.';
const SYS_VANGUARD_ORDER = 'Iron Doctrine L1 vanguard commander. Assign exact squad callsign, tactical maneuver, and target anchor callsign. Reply with JSON only.';
const SYS_CRITIC = 'Iron Doctrine L3 battlefield critic. Verify post-order outcomes and trigger self-healing replans on faults. Reply with JSON only.';

function formatGatePrompt(s) {
  const nTag = (s.north.raiders >= 5 && s.north.dRaiders >= 2) ? 'RAID' : 'CALM';
  const nAmmoTag = s.north.ammo < 26 ? 'LOW' : 'OK';
  const spTag = (s.span.spanPct < 55 && s.span.dSpan <= -10)
    ? 'DMG'
    : ((s.span.raiders >= 5 && s.span.dRaiders >= 2) ? 'RAID' : 'CALM');
  const qTag = s.citadel.convoyHit
    ? 'AMBUSH'
    : ((s.quarry.raiders >= 5 && s.quarry.dRaiders >= 2) ? 'RAID' : 'CALM');
  const qAmmoTag = s.quarry.ammo < 26 ? 'LOW' : 'OK';
  const user = [
    'TICK: ' + s.tick + ' | WEATHER: ' + s.weather,
    'NORTH_PASS: raiders=' + s.north.raiders + ' dRaiders=' + s.north.dRaiders + ' [' + nTag + '] ammo=' + s.north.ammo + ' [' + nAmmoTag + '] ambient=' + s.north.ambient,
    'RIVER_SPAN: raiders=' + s.span.raiders + ' dRaiders=' + s.span.dRaiders + ' spanPct=' + s.span.spanPct + ' dSpan=' + s.span.dSpan + ' [' + spTag + '] ambient=' + s.span.ambient,
    'IRON_QUARRY: raiders=' + s.quarry.raiders + ' dRaiders=' + s.quarry.dRaiders + ' [' + qTag + '] ammo=' + s.quarry.ammo + ' [' + qAmmoTag + '] convoy=' + s.quarry.convoy + ' ambient=' + s.quarry.ambient,
    'CITADEL: depot=' + s.citadel.depot + ' convoyHit=' + s.citadel.convoyHit + ' breakthrough=' + s.citadel.breakthrough,
  ].join('\n');
  return wrapChatML(SYS_GATE, user);
}

function formatCommandPrompt(s) {
  const user = [
    'DOCTRINE: ' + s.doctrine,
    'EVENT: ' + s.event + ' | SECTOR: ' + s.sector + ' | URGENCY: ' + s.urgency,
    'CALLSIGNS: NORTH="' + s.names.north + '" | SPAN="' + s.names.span + '" | QUARRY="' + s.names.quarry + '" | CITADEL="' + s.names.citadel + '"',
    'STATE: depot=' + s.depot + ' spanPct=' + s.spanPct + ' frontAmmo=' + s.frontAmmo + ' freeConvoys=' + s.freeConvoys,
    'HISTORY: ' + s.history,
    'CRITIC_FAULT: ' + (s.criticFault || 'none'),
  ].join('\n');
  return wrapChatML(SYS_COMMAND, user);
}

function formatQuartermasterPrompt(s) {
  const tier = s.maxSpend >= 50 ? 'HIGH' : (s.maxSpend >= 35 ? 'MID' : 'LOW');
  const spanTag = s.spanPct < 55 ? 'BROKEN' : 'INTACT';
  const ammoTag = s.frontAmmo < 30 ? 'LOW' : 'OK';
  const user = [
    'POSTURE: ' + s.posture + ' | PRIORITY: ' + s.priority,
    'FOCUS: "' + s.focus + '"',
    'CALLSIGNS: NORTH="' + s.names.north + '" | SPAN="' + s.names.span + '" | QUARRY="' + s.names.quarry + '" | CITADEL="' + s.names.citadel + '"',
    'BUDGET: maxSpend=' + s.maxSpend + ' TIER=' + tier + ' freeConvoys=' + s.freeConvoys + ' spanPct=' + s.spanPct + ' SPAN_STATE=' + spanTag + ' frontAmmo=' + s.frontAmmo + ' AMMO_STATE=' + ammoTag + ' fault=' + (s.criticFault || 'none'),
  ].join('\n');
  return wrapChatML(SYS_QM, user);
}

function escapeRegex(s) {
  return String(s).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function resolveCandidateRoles(s, cand) {
  let slot = cand.slot || 'A';
  if (!cand.slot && s && s.squads) {
    if (cand.squad === s.squads.b) slot = 'B';
    else if (cand.squad === s.squads.c) slot = 'C';
    else slot = 'A';
  }
  let targetRole = 'SPAN';
  if (s && s.names) {
    if (cand.anchor === s.names.north) targetRole = 'NORTH';
    else if (cand.anchor === s.names.span) targetRole = 'SPAN';
    else if (cand.anchor === s.names.quarry) targetRole = 'QUARRY';
    else if (cand.anchor === s.names.citadel) targetRole = 'CITADEL';
  }
  const isFocus = (s && cand.anchor === s.focus) ? 1 : 0;
  return { slot, targetRole, isFocus };
}

function formatVanguardScorePrefix(s) {
  const focusRole = s.focus === s.names.north ? 'NORTH'
    : (s.focus === s.names.span ? 'SPAN'
      : (s.focus === s.names.quarry ? 'QUARRY' : 'CITADEL'));
  const userHead = 'DOCTRINE: ' + s.doctrine + ' | POSTURE: ' + s.posture +
    ' | EVENT: ' + s.event + ' | SECTOR: ' + s.sector +
    ' | FOCUS_SLOT: ' + focusRole + ' | CONVOY_HIT: ' + (s.convoyHit ? 1 : 0) + '\n';
  return '<|im_start|>system\n' + SYS_SCORER + '<|im_end|>\n<|im_start|>user\n' + userHead;
}

function formatVanguardScoreCandidate(s, cand) {
  const { slot, targetRole, isFocus } = resolveCandidateRoles(s, cand);
  return 'CAND: slot=' + slot + ' order=' + cand.order + ' target=' + targetRole + ' isFocus=' + isFocus + '<|im_end|>\n<|im_start|>assistant\n';
}

function formatVanguardScorePrompt(s, cand) {
  return formatVanguardScorePrefix(s) + formatVanguardScoreCandidate(s, cand);
}

function formatVanguardOrderPrompt(s) {
  const user = [
    'MODE: order | DOCTRINE: ' + s.doctrine + ' | POSTURE: ' + s.posture,
    'EVENT: ' + s.event + ' | SECTOR: ' + s.sector + ' | FOCUS: "' + s.focus + '"',
    'SQUADS: A="' + s.squads.a + '" | B="' + s.squads.b + '" | C="' + s.squads.c + '"',
    'ANCHORS: NORTH="' + s.names.north + '" | SPAN="' + s.names.span + '" | QUARRY="' + s.names.quarry + '" | CITADEL="' + s.names.citadel + '"',
    'STATE: spanPct=' + s.spanPct + ' frontAmmo=' + s.frontAmmo + ' convoyHit=' + (s.convoyHit ? 1 : 0),
  ].join('\n');
  return wrapChatML(SYS_VANGUARD_ORDER, user);
}

function formatCriticPrompt(s) {
  const user = [
    'PLAN: posture=' + s.posture + ' order=' + s.order + ' task=' + s.task + ' convoys=' + s.convoys,
    'DELTA: convoyHit=' + (s.convoyHit ? 1 : 0) + ' spanPctAfter=' + s.spanPctAfter + ' frontAmmoAfter=' + s.frontAmmoAfter + ' raidersRepelled=' + (s.raidersRepelled ? 1 : 0) + ' breachRisk=' + (s.breachRisk ? 1 : 0),
  ].join('\n');
  return wrapChatML(SYS_CRITIC, user);
}

function buildGrammars(broLm, ctx) {
  const G = broLm.Grammar;
  const anchorPat = (ctx && ctx.names)
    ? '(' + [ctx.names.north, ctx.names.span, ctx.names.quarry, ctx.names.citadel].map(escapeRegex).join('|') + ')'
    : '[^"\\\\]+';
  const squadPat = (ctx && ctx.squads)
    ? '(' + [ctx.squads.a, ctx.squads.b, ctx.squads.c].map(escapeRegex).join('|') + ')'
    : '[^"\\\\]+';
  const step5 = '(0|5|10|15|20|25|30|35|40|45|50|55|60)';
  return {
    gate: G.regex('\\{"wake":(true|false),"urgency":(0|1|2|3),"sector":"(none|north_pass|river_span|iron_quarry|citadel)","event":"(steady|ambush|bridge_damage|ammo_starve|flank_feint|breakthrough)"\\}'),
    command: G.regex('\\{"posture":"(fortify|counter_flank|elastic_lure|bridge_denial|surge_resupply)","focus":"' + anchorPat + '","reserveMin":(15|25|35),"priority":"(vanguard|quartermaster|engineers)"\\}'),
    quartermaster: G.regex('\\{"ammo":' + step5 + ',"fuel":' + step5 + ',"steel":' + step5 + ',"convoys":(1|2|3),"target":"' + anchorPat + '","task":"(repair_span|fortify_choke|escort_haul|resupply_front)"\\}'),
    vanguardOrder: G.regex('\\{"order":"(hold_choke|flank_raid|screen_convoy|fall_back_lure|counter_push)","anchor":"' + anchorPat + '","squad":"' + squadPat + '"\\}'),
    critic: G.regex('\\{"verdict":"(verified|replan_escort|replan_repair|escalate_reserve)","fault":"(none|convoy_ambushed|span_collapsed|choke_pressured|ammo_critical)"\\}'),
  };
}

function createQuartermasterValidator(broLm, budget) {
  const maxSpend = Math.max(15, Math.min(120, Math.floor((budget.maxSpend || 45) / 5) * 5));
  const freeConvoys = Math.max(1, Math.min(3, budget.freeConvoys | 0));
  const minAmmo = Math.max(0, Math.min(maxSpend, Math.floor((budget.minAmmo || 0) / 5) * 5));
  const minSteel = Math.max(0, Math.min(maxSpend - minAmmo, Math.floor((budget.minSteel || 0) / 5) * 5));
  const constraints = [
    'ammo % 5 == 0',
    'fuel % 5 == 0',
    'steel % 5 == 0',
    'ammo + fuel + steel <= ' + maxSpend,
    'convoys >= 1',
    'convoys <= ' + freeConvoys,
  ];
  if (minAmmo > 0) constraints.push('ammo >= ' + minAmmo);
  if (minSteel > 0) constraints.push('steel >= ' + minSteel);
  return broLm.createVerifiedValidator({
    fields: {
      ammo: { type: 'int', min: 0, max: Math.min(60, maxSpend) },
      fuel: { type: 'int', min: 0, max: Math.min(60, maxSpend) },
      steel: { type: 'int', min: 0, max: Math.min(60, maxSpend) },
      convoys: { type: 'int', min: 1, max: freeConvoys },
    },
    constraints,
  });
}

function scoreVanguardCandidates(model, tok, state, candidates) {
  if (!candidates || !candidates.length) return { bestIndex: -1, scores: new Float32Array(0), margins: new Float32Array(0) };
  const seqs = candidates.map((c) => Array.from(tok.encode(formatVanguardScorePrompt(state, c))));
  let lcp = seqs[0].length;
  for (let i = 1; i < seqs.length; i++) {
    let k = 0;
    while (k < lcp && k < seqs[i].length && seqs[i][k] === seqs[0][k]) k++;
    lcp = k;
  }
  if (lcp >= seqs[0].length) lcp = Math.max(0, lcp - 1);
  const prefIds = seqs[0].slice(0, lcp);
  const suffixLists = seqs.map((s) => s.slice(lcp));
  return model.scoreCandidates(prefIds, suffixLists, { posToken: 'true', negToken: 'false' });
}

module.exports = {
  wrapChatML,
  formatGatePrompt,
  formatCommandPrompt,
  formatQuartermasterPrompt,
  formatVanguardScorePrefix,
  formatVanguardScoreCandidate,
  formatVanguardScorePrompt,
  formatVanguardOrderPrompt,
  formatCriticPrompt,
  buildGrammars,
  createQuartermasterValidator,
  scoreVanguardCandidates,
};
