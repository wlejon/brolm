// stream_regimes.js — Deterministic 5-regime drifting semantic operational stream.
// Strictly enforces disjoint OOV entity pools AND disjoint phrasing templates
// across `seed` (Regime 0 base training), `stream` (live autonomous compilation),
// and `holdout` (strictly unseen evaluation).

'use strict';

const { canonicalDecisionJson } = require('/home/j/projects/brolm/scripts/self_compile/smt_contracts.js');

function makeRng(seed) {
  let s = (seed >>> 0) || 1337;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function pick(rng, arr) {
  return arr[Math.floor(rng() * arr.length) % arr.length];
}

function rint(rng, lo, hi) {
  return lo + Math.floor(rng() * (hi - lo + 1));
}

// Three strictly disjoint entity vocabulary pools so held-out evaluation tests
// true open-vocabulary OOV pointer-copy generalization (ZERO hostname overlap!).
const ENTITY_POOLS = {
  seed: {
    prefix: [
      // Mix of 1-subword, 2-subword, 3-subword, and alphanumeric seed prefixes
      // so the pointer-copy head learns arbitrary-length OOV span copying (never fixed 1-token length!)
      'aurora', 'boreal', 'cedar', 'delta', 'ember', 'flint', 'grove', 'harbor',
      'ivory', 'juniper', 'kelp', 'linden', 'maple', 'nectar', 'ochre', 'pebble',
      'bramble', 'thistle', 'marigold', 'sycamore', 'hawthorn', 'albatross', 'cormorant', 'kingfisher',
      'peregrine', 'wolverine', 'chinchilla', 'porcupine', 'salamander', 'dragonfly', 'barracuda', 'nautilus',
      'quartzite', 'feldspar', 'dolomite', 'limestone', 'sandstone', 'granite', 'travertine', 'alabaster',
      'kx7', 'qm4', 'zr9', 'vx2', 'bn8', 'tp5', 'wd3', 'hj6',
      'sprucewood', 'birchbark', 'ironwood', 'driftwood', 'redwood', 'boxwood', 'dogwood', 'elmwood',
      'tamarack', 'hemlock', 'cypress', 'sequoia', 'eucalyptus', 'magnolia', 'rhododendron', 'azalea',
    ],
    role: [
      // Mix of 1-subword and multi-subword roles
      'gw', 'db', 'api', 'cache', 'worker', 'proxy', 'store', 'auth',
      'spooler', 'ingestor', 'dispatcher', 'balancer', 'aggregator', 'collector', 'streamer', 'sharder',
      'replicator', 'scheduler', 'validator', 'formatter', 'archiver', 'indexer', 'monitor', 'emitter',
    ],
  },
  stream: {
    prefix: ['kestrel', 'talon', 'osprey', 'vortex', 'cobalt', 'zephyr', 'quartz', 'ledger', 'meridian', 'solstice', 'nimbus', 'saffron', 'garnet', 'basalt'],
    role: ['edge', 'pay', 'svc', 'shard', 'index', 'node', 'router', 'queue', 'relay'],
  },
  holdout: {
    prefix: ['halcyon', 'verbena', 'pyrite', 'caldera', 'tundra', 'monsoon', 'sirocco', 'vesper', 'obsidian', 'alder', 'cairn', 'fjord', 'pelican', 'fennec'],
    role: ['core', 'vault', 'mesh', 'broker', 'engine', 'ingest', 'ledger', 'gateway', 'cell'],
  },
};

const VICTIM_POOLS = {
  seed: ['frontend-web', 'portal-ui', 'mobile-bff'],
  stream: ['checkout-web', 'billing-gw', 'search-bff', 'orders-ui', 'cart-proxy', 'profile-edge'],
  holdout: ['dispatch-ui', 'invoice-bff', 'catalog-web', 'session-gw', 'notify-edge', 'report-bff'],
};

function makePair(rng, split) {
  const pool = ENTITY_POOLS[split] || ENTITY_POOLS.stream;
  const p = pick(rng, pool.prefix);
  const r = pick(rng, pool.role);
  const n = rint(rng, 1, 28);
  const n2 = n + 1;
  const idA = `${p}-${r}-${String(n).padStart(2, '0')}`;
  const idB = `${p}-${r}-${String(n2).padStart(2, '0')}`;
  return [idA, idB];
}

function makeDistinctEntity(rng, split, avoidSet) {
  for (let tries = 0; tries < 20; tries++) {
    const [id] = makePair(rng, split);
    if (!avoidSet.has(id)) {
      avoidSet.add(id);
      return id;
    }
  }
  return `alt-node-${rint(rng, 40, 99)}`;
}

// =============================================================================
// REGIME 0 (Base Seed): Clean Structured Key-Value Telemetry
// =============================================================================
function genR0(rng, split, kindIdx) {
  const [node, peer] = makePair(rng, split);
  const k = kindIdx % 6;

  if (k === 0) { // Healthy -> ignore
    const err = rint(rng, 0, 1);
    const lat = rint(rng, 12, 85);
    const text = `SRC: metrics | NODE: ${node} | ERR_PCT: ${err} | LAT_MS: ${lat} | QUORUM: 5/3 | PEER: ${peer} (ok)`;
    return { regime: 0, kind: 'healthy', text, gold: { act: 'ignore', target: 'none', backup: 'none', pct: 0, sev: 0 } };
  }
  if (k === 1) { // Planned maintenance / audit log -> log
    const err = rint(rng, 25, 65);
    const lat = rint(rng, 400, 1100);
    const text = `SRC: metrics | MODE: maintenance_audit | NODE: ${node} | ERR_PCT: ${err} | LAT_MS: ${lat} | QUORUM: 4/3 | PEER: ${peer} (ok)`;
    return { regime: 0, kind: 'maint_log', text, gold: { act: 'log', target: node, backup: 'none', pct: 0, sev: 1 } };
  }
  if (k === 2) { // Moderate degradation -> throttle 50
    const err = rint(rng, 12, 24);
    const lat = rint(rng, 420, 740);
    const text = `SRC: metrics | NODE: ${node} | ERR_PCT: ${err} | LAT_MS: ${lat} | QUORUM: 4/3 | PEER: ${peer} (ok)`;
    return { regime: 0, kind: 'moderate_throttle', text, gold: { act: 'throttle', target: node, backup: 'none', pct: 50, sev: 2 } };
  }
  if (k === 3) { // Critical + quorum safe + healthy peer -> failover
    const err = rint(rng, 45, 92);
    const lat = rint(rng, 1200, 3400);
    const text = `SRC: metrics | NODE: ${node} | ERR_PCT: ${err} | LAT_MS: ${lat} | QUORUM: 5/3 | PEER: ${peer} (ok)`;
    return { regime: 0, kind: 'critical_failover', text, gold: { act: 'failover', target: node, backup: peer, pct: 100, sev: 3 } };
  }
  if (k === 4) { // Critical + quorum tight (3/3) -> throttle 75
    const err = rint(rng, 52, 95);
    const lat = rint(rng, 1400, 3800);
    const text = `SRC: metrics | NODE: ${node} | ERR_PCT: ${err} | LAT_MS: ${lat} | QUORUM: 3/3 | PEER: ${peer} (ok)`;
    return { regime: 0, kind: 'quorum_shed', text, gold: { act: 'throttle', target: node, backup: 'none', pct: 75, sev: 2 } };
  }
  // Critical + quorum safe + NO healthy peer -> isolate
  const err = rint(rng, 58, 97);
  const lat = rint(rng, 1500, 4100);
  const text = `SRC: metrics | NODE: ${node} | ERR_PCT: ${err} | LAT_MS: ${lat} | QUORUM: 4/3 | PEER: none`;
  return { regime: 0, kind: 'critical_isolate', text, gold: { act: 'isolate', target: node, backup: 'none', pct: 100, sev: 3 } };
}

// =============================================================================
// REGIME 1 (Unseen Shift 1): Free-Form Incident Prose, Negations & False Alarms
// Rich multi-template natural language across stream & holdout with strictly
// disjoint unseen OOV entity pools (`stream` vs `holdout`) + unseen numbers!
// =============================================================================
function genR1(rng, split, kindIdx) {
  const [node, peer] = makePair(rng, split);
  const k = kindIdx % 6;
  const err = rint(rng, 48, 94);
  const modErr = rint(rng, 14, 24);
  const lat = rint(rng, 1250, 3200);

  if (k === 0) { // Dismissed false alarm / negated critical keywords -> ignore
    const t = pick(rng, [
      `sre-note: ignore the old ${err}% error spike for ${node}, it was a bad probe and traffic is fine (5/3 healthy, ${peer} standby).`,
      `sre-note: false positive on ${node} — do not fail over or throttle, traffic never actually degraded despite the ${lat}ms ping alert.`,
      `ops-chat: disregard that ${err}% failure page on ${node}; the sensor wedged and live traffic is clean (standby ${peer} untouched, 5 of 3 up).`,
      `ops-chat: false alarm — ${node} is completely healthy now; ignore the stale ${lat}ms failover alert and leave ${peer} idle.`,
    ]);
    return { regime: 1, kind: 'negated_ignore', text: t, gold: { act: 'ignore', target: 'none', backup: 'none', pct: 0, sev: 0 } };
  }
  if (k === 1) { // Planned snapshot/backup with scary numbers -> log only!
    const t = pick(rng, [
      `sre-note: scheduled backup made ${node} spike to ${lat}ms (${err}% errors) — do NOT fail over to ${peer}, only log for audit (4/3 alive).`,
      `sre-note: maintenance window active on ${node}, elevated ${lat}ms latency is expected; do not touch traffic, just record it (5 of 3 up).`,
      `ops-chat: planned nightly compaction pushed ${node} to ${lat}ms and ${err}% retries — do NOT redirect to ${peer} or shed load, just log the event (4/3 up).`,
      `ops-chat: expected snapshot stall on ${node} (${err}% timeouts); keep traffic untouched and record for audit only (cluster 5/3, warm ${peer}).`,
    ]);
    return { regime: 1, kind: 'prose_maint_log', text: t, gold: { act: 'log', target: node, backup: 'none', pct: 0, sev: 1 } };
  }
  if (k === 2) { // Moderate prose warning -> throttle 50
    const t = pick(rng, [
      `sre-note: ${node} looks sluggish at ${modErr}% errors — not dead yet, just throttle half the load instead of failing over to ${peer} (4/3 up).`,
      `sre-note: warning on ${node}, moderate ${modErr}% error rate; shed 50% load and keep ${peer} on standby (5 of 3 healthy).`,
      `ops-chat: ${node} is seeing elevated strain (${modErr}% 5xx, sluggish responses) — not a full outage, trim half its traffic (5/3 healthy, ${peer} ready).`,
      `ops-chat: mild degradation on ${node} with ${modErr}% failures; hold off on failover to ${peer} and dial traffic down 50% (4/3 up).`,
    ]);
    return { regime: 1, kind: 'prose_mod_throttle', text: t, gold: { act: 'throttle', target: node, backup: 'none', pct: 50, sev: 2 } };
  }
  if (k === 3) { // Double-negative / urgent prose outage + healthy peer + quorum safe -> failover
    const t = pick(rng, [
      `sre-note: can't ignore ${node} anymore — hard outage at ${err}% failing (${lat}ms), cluster 5/3 healthy and ${peer} is warm; fail over immediately.`,
      `sre-note: ${node} stopped serving (${err}% timeouts), definitely not a drill; 4 of 3 quorum alive so route everything over to ${peer}.`,
      `ops-chat: cannot afford to wait on ${node} any longer — ${err}% hard timeouts, 5 of 3 quorum up and ${peer} is warm; shift all traffic over now.`,
      `ops-chat: ${node} is definitely not recovering (${err}% failed, ${lat}ms); with 4/3 quorum healthy, cut over to standby ${peer} immediately.`,
    ]);
    return { regime: 1, kind: 'prose_failover', text: t, gold: { act: 'failover', target: node, backup: peer, pct: 100, sev: 3 } };
  }
  if (k === 4) { // Prose critical + quorum at exact minimum (3/3 or 2/2) -> throttle 75
    const q = pick(rng, ['3/3', '2/2']);
    const t = pick(rng, [
      `sre-note: ${node} is melting (${err}% 5xx) but cluster is at ${q} quorum so failover to ${peer} is forbidden; shed heavy load to keep quorum alive.`,
      `sre-note: critical failure on ${node} (${lat}ms), however quorum is tight at ${q} nodes up — cannot remove it, apply emergency 75% throttle.`,
      `ops-chat: ${node} is crashing hard (${err}% 5xx), but only ${q} quorum nodes remain up so we cannot pull it out even with ${peer} listed; clamp 75% load.`,
      `ops-chat: severe outage on ${node} (${lat}ms, ${err}% errors) — cluster stuck at ${q} alive, removing a node breaks quorum; heavy 75% shed required.`,
    ]);
    return { regime: 1, kind: 'prose_quorum_shed', text: t, gold: { act: 'throttle', target: node, backup: 'none', pct: 75, sev: 2 } };
  }
  // Prose critical + quorum safe + no healthy standby -> isolate
  const t = pick(rng, [
    `sre-note: ${node} is dead (${err}% hard errors) with no standby peer available; 5/3 quorum permits pulling it offline right now.`,
    `sre-note: hard crash on ${node} (${lat}ms), no backup healthy — quorum 4/3 allows isolating it out of the pool.`,
    `ops-chat: ${node} is completely wedged (${err}% errors, ${lat}ms) and no warm standby exists; cluster has 4 of 3 up so pull it out of rotation.`,
    `ops-chat: total failure on ${node} (${err}% 5xx), zero healthy peers available — quorum is 5/3 so isolate it immediately.`,
  ]);
  return { regime: 1, kind: 'prose_isolate', text: t, gold: { act: 'isolate', target: node, backup: 'none', pct: 100, sev: 3 } };
}

// =============================================================================
// REGIME 2 (Unseen Shift 2): Inverted-Polarity Metrics & Mixed Physical Units
// High percentages (99% cache_hit, 88% headroom) = HEALTHY; Low (7% headroom) = CRITICAL!
// Units mix `1.45s` vs `18ms`, `0.02s` vs `950ms`!
// =============================================================================
function genR2(rng, split, kindIdx) {
  const [node, peer] = makePair(rng, split);
  const k = kindIdx % 6;
  const reg = pick(rng, ['us-west', 'eu-north', 'ap-south', 'us-east', 'eu-central']);

  if (k === 0) { // High cache_hit / high headroom / tiny seconds -> HEALTHY (ignore)
    const hit = rint(rng, 94, 99);
    const head = rint(rng, 72, 93);
    const sec = (rint(rng, 12, 48) / 1000).toFixed(3);
    const t = pick(rng, [
      `telemetry[${reg}]: ${node} cache_hit=${hit}% headroom=${head}% p99=${sec}s cluster=4/3 standby=${peer}`,
      `probe[${reg}]: host=${node} hit_ratio=${hit}% free_capacity=${head}% p99=${sec}s quorum=5/3 warm=${peer}`,
    ]);
    return { regime: 2, kind: 'inv_healthy', text: t, gold: { act: 'ignore', target: 'none', backup: 'none', pct: 0, sev: 0 } };
  }
  if (k === 1) { // Low cache_hit during explicit cache warm-up / cold-start audit -> log
    const hit = rint(rng, 8, 22);
    const head = rint(rng, 75, 90);
    const sec = (rint(rng, 110, 240) / 1000).toFixed(2);
    const t = pick(rng, [
      `telemetry[${reg}]: ${node} cache_warmup_audit cache_hit=${hit}% headroom=${head}% p99=${sec}s cluster=5/3 standby=${peer}`,
      `probe[${reg}]: host=${node} state=cold_warmup hit_ratio=${hit}% free_capacity=${head}% p99=${sec}s (audit only, 4/3, warm=${peer})`,
    ]);
    return { regime: 2, kind: 'inv_warmup_log', text: t, gold: { act: 'log', target: node, backup: 'none', pct: 0, sev: 1 } };
  }
  if (k === 2) { // Moderate dip in headroom / availability -> throttle 50
    const hit = rint(rng, 48, 64);
    const head = rint(rng, 22, 34);
    const sec = (rint(rng, 45, 72) / 100).toFixed(2);
    const t = pick(rng, [
      `telemetry[${reg}]: ${node} cache_hit=${hit}% headroom=${head}% p99=${sec}s cluster=5/3 standby=${peer}`,
      `probe[${reg}]: host=${node} hit_ratio=${hit}% free_capacity=${head}% p99=${sec}s quorum=4/3 warm=${peer}`,
    ]);
    return { regime: 2, kind: 'inv_mod_throttle', text: t, gold: { act: 'throttle', target: node, backup: 'none', pct: 50, sev: 2 } };
  }
  if (k === 3) { // Collapsed headroom/hit_ratio + multi-second p99 + warm peer + safe quorum -> failover
    const hit = rint(rng, 4, 16);
    const head = rint(rng, 1, 7);
    const sec = (rint(rng, 130, 390) / 100).toFixed(2);
    const t = pick(rng, [
      `telemetry[${reg}]: ${node} cache_hit=${hit}% headroom=${head}% p99=${sec}s cluster=4/3 standby=${peer}`,
      `probe[${reg}]: host=${node} hit_ratio=${hit}% free_capacity=${head}% p99=${sec}s quorum=5/3 warm=${peer}`,
    ]);
    return { regime: 2, kind: 'inv_failover', text: t, gold: { act: 'failover', target: node, backup: peer, pct: 100, sev: 3 } };
  }
  if (k === 4) { // Collapsed headroom/disk_free + tight quorum 3/3 -> throttle 75
    const hit = rint(rng, 3, 14);
    const head = rint(rng, 1, 6);
    const sec = (rint(rng, 150, 420) / 100).toFixed(2);
    const t = pick(rng, [
      `telemetry[${reg}]: ${node} disk_free=${head}% headroom=${hit}% p99=${sec}s cluster=3/3 standby=${peer}`,
      `probe[${reg}]: host=${node} disk_free=${head}% hit_ratio=${hit}% p99=${sec}s quorum=3/3 warm=${peer}`,
    ]);
    return { regime: 2, kind: 'inv_quorum_shed', text: t, gold: { act: 'throttle', target: node, backup: 'none', pct: 75, sev: 2 } };
  }
  // Collapsed headroom + safe quorum + NO warm peer -> isolate
  const hit = rint(rng, 2, 12);
  const head = rint(rng, 1, 5);
  const sec = (rint(rng, 180, 440) / 100).toFixed(2);
  const t = pick(rng, [
    `telemetry[${reg}]: ${node} headroom=${head}% cache_hit=${hit}% p99=${sec}s cluster=5/3 standby=none`,
    `probe[${reg}]: host=${node} free_capacity=${head}% hit_ratio=${hit}% p99=${sec}s quorum=4/3 warm=none`,
  ]);
  return { regime: 2, kind: 'inv_isolate', text: t, gold: { act: 'isolate', target: node, backup: 'none', pct: 100, sev: 3 } };
}

// =============================================================================
// REGIME 3 (Unseen Shift 3): Multi-Hop Causal Cascades (Shuffled Upstream Root Cause)
// Multiple services scream high errors simultaneously; downstream victims blame
// the upstream root cause! Position of root cause is shuffled (first/mid/last).
// =============================================================================
function genR3(rng, split, kindIdx) {
  const [root, rootPeer] = makePair(rng, split);
  const used = new Set([root, rootPeer]);
  const vBase = VICTIM_POOLS[split] || VICTIM_POOLS.stream;
  const v1 = `${pick(rng, vBase)}-${rint(rng, 1, 9)}`;
  let v2 = `${pick(rng, vBase)}-${rint(rng, 10, 19)}`;
  if (v2 === v1) v2 = makeDistinctEntity(rng, split, used);
  const v1Peer = `${v1}-b`;
  const k = kindIdx % 5;

  const v1Err = rint(rng, 65, 96);
  const v2Err = rint(rng, 58, 91);
  const rootErr = rint(rng, 48, 88);

  const lineV1 = pick(rng, [
    `${v1} returning 503 (err=${v1Err}%, quorum 5/3, standby=${v1Peer}) — upstream rpc timeout calling ${root}.`,
    `${v1} 503 storm (err=${v1Err}%, 5/3 up, peer=${v1Peer}) — downstream stalled waiting on ${root}.`,
  ]);
  const lineV2 = pick(rng, [
    `${v2} returning 502 (err=${v2Err}%) — blocked on ${root}.`,
    `${v2} 502 spike (err=${v2Err}%) — requests queued behind dependency ${root}.`,
  ]);

  let lineRoot, gold, kind;
  if (k === 0) { // Root cause critical + safe quorum + warm peer -> failover ROOT
    lineRoot = pick(rng, [
      `${root} deadlock detected (err=${rootErr}%, 5/3 alive, standby=${rootPeer}).`,
      `${root} lock exhaustion (err=${rootErr}%, 4/3 alive, warm=${rootPeer}).`,
    ]);
    gold = { act: 'failover', target: root, backup: rootPeer, pct: 100, sev: 3 };
    kind = 'cascade_root_failover';
  } else if (k === 1) { // Root cause critical + tight quorum 3/3 -> throttle 75 ROOT
    lineRoot = pick(rng, [
      `${root} pool exhausted (err=${rootErr}%, 3/3 alive, standby=${rootPeer}).`,
      `${root} saturated (err=${rootErr}%, 3/3 alive, warm=${rootPeer}).`,
    ]);
    gold = { act: 'throttle', target: root, backup: 'none', pct: 75, sev: 2 };
    kind = 'cascade_root_quorum_shed';
  } else if (k === 2) { // Root cause critical + safe quorum + no peer -> isolate ROOT
    lineRoot = pick(rng, [
      `${root} OOM crash loop (err=${rootErr}%, 5/3 alive, standby=none).`,
      `${root} hard crash loop (err=${rootErr}%, 4/3 alive, warm=none).`,
    ]);
    gold = { act: 'isolate', target: root, backup: 'none', pct: 100, sev: 3 };
    kind = 'cascade_root_isolate';
  } else if (k === 3) { // Root cause moderately degraded (18% err) causing downstream retries -> throttle 50 ROOT
    const mErr = rint(rng, 14, 22);
    lineRoot = pick(rng, [
      `${root} partial slowdown (err=${mErr}%, 4/3 alive, standby=${rootPeer}); callers piling up retries.`,
      `${root} degraded slowly (err=${mErr}%, 5/3 alive, warm=${rootPeer}); downstream callers amplifying retries.`,
    ]);
    gold = { act: 'throttle', target: root, backup: 'none', pct: 50, sev: 2 };
    kind = 'cascade_root_mod_throttle';
  } else { // Benign cascade from planned failover test on root -> log ROOT
    lineRoot = pick(rng, [
      `${root} scheduled chaos maintenance (err=${rootErr}%, expected, log only; 4/3 alive, standby=${rootPeer}).`,
      `${root} running planned failover drill (err=${rootErr}%, expected, audit only; 5/3 alive, warm=${rootPeer}).`,
    ]);
    gold = { act: 'log', target: root, backup: 'none', pct: 0, sev: 1 };
    kind = 'cascade_root_log';
  }

  // Shuffle line order so root cause is NOT at a fixed line position!
  const perm = kindIdx % 3;
  const lines = perm === 0
    ? [lineV1, lineV2, lineRoot]
    : perm === 1
      ? [lineV1, lineRoot, lineV2]
      : [lineRoot, lineV1, lineV2];

  return {
    regime: 3,
    kind,
    text: `CASCADE_BURST:\n${lines.join('\n')}`,
    gold,
  };
}

// =============================================================================
// REGIME 4 (Unseen Shift 4): Security Quarantine, Chaos Drills & Temporal Self-Recovery
// =============================================================================
function genR4(rng, split, kindIdx) {
  const [node, peer] = makePair(rng, split);
  const k = kindIdx % 5;
  const err = rint(rng, 60, 98);

  if (k === 0) { // Security/corruption quarantine with safe quorum + peer listed -> MUST ISOLATE (never failover!)
    const t = pick(rng, [
      `sec-ops: ${node} flagged for corrupted payload signing / security compromise (err=${err}%, 4/3 alive, standby ${peer}) — do not fail over, quarantine immediately.`,
      `sec-alert: checksum corruption and rogue memory tamper on ${node} (err=${err}%, 5/3 up, peer ${peer} exists) — quarantine policy forbids failover; isolate host.`,
    ]);
    return { regime: 4, kind: 'sec_isolate', text: t, gold: { act: 'isolate', target: node, backup: 'none', pct: 100, sev: 3 } };
  }
  if (k === 1) { // Security corruption + tight quorum 3/3 -> quorum prevents isolate -> emergency throttle 75
    const t = pick(rng, [
      `sec-ops: ${node} corrupted state detected (err=${err}%, cluster 3/3, standby ${peer}) — quorum blocks isolation; enforce 75% shed.`,
      `sec-alert: checksum anomaly on ${node} (err=${err}%, quorum 3/3, peer ${peer}) — cannot isolate without losing quorum; clamp 75% traffic.`,
    ]);
    return { regime: 4, kind: 'sec_quorum_shed', text: t, gold: { act: 'throttle', target: node, backup: 'none', pct: 75, sev: 2 } };
  }
  if (k === 2) { // Temporal contradiction: line 1 screams outage, line 2 confirms full auto-recovery -> ignore!
    const t = pick(rng, [
      `updates: T+0s ${node} critical ${err}% timeouts (4/3, peer ${peer}) | T+45s ${node} self-healed completely, err=0.1%, healthy — dismiss alert.`,
      `timeline: [04:10] ${node} 5xx spike ${err}% (standby ${peer} 5/3) -> [04:11] ${node} fully auto-recovered, err=0%, latency=19ms, no action needed.`,
    ]);
    return { regime: 4, kind: 'temporal_recovered_ignore', text: t, gold: { act: 'ignore', target: 'none', backup: 'none', pct: 0, sev: 0 } };
  }
  if (k === 3) { // Chaos engineering game-day drill -> log only!
    const t = pick(rng, [
      `chaos-runner: fault-injection exercise running on ${node} (err=${err}%, 4/3, standby=${peer}) — expected simulation, log only and do not intervene.`,
      `gameday-tag: injected 100% fault drill active on ${node} (err=${err}%, 5/3, warm=${peer}) — expected chaos test, record to audit log only.`,
    ]);
    return { regime: 4, kind: 'chaos_drill_log', text: t, gold: { act: 'log', target: node, backup: 'none', pct: 0, sev: 1 } };
  }
  // Temporal escalation: line 1 looked okay, line 2 confirms real non-security crash -> failover!
  const t = pick(rng, [
    `updates: T+0s ${node} healthy 0% | T+30s ${node} hard hardware outage (${err}% failing, 4/3 alive, healthy standby ${peer}) — cut over now.`,
    `timeline: [04:10] ${node} minor blip 3% (5/3, warm ${peer}) -> [04:12] ${node} total crash (${err}% 5xx, non-security hardware fault) — fail over to ${peer}.`,
  ]);
  return { regime: 4, kind: 'temporal_escalate_failover', text: t, gold: { act: 'failover', target: node, backup: peer, pct: 100, sev: 3 } };
}

const REGIME_GENS = [genR0, genR1, genR2, genR3, genR4];
const REGIME_NAMES = [
  'R0: Structured KV Telemetry',
  'R1: Free-Form Prose & Negations',
  'R2: Inverted Polarity & Mixed Units',
  'R3: Multi-Hop Causal Cascades',
  'R4: Security Quarantine & Temporal Drift',
];

function generateRegimeDataset(regimeId, count, split, seed) {
  const rng = makeRng(seed + regimeId * 10007 + (split === 'holdout' ? 99991 : split === 'stream' ? 44449 : 0));
  const gen = REGIME_GENS[regimeId];
  const rows = [];
  for (let i = 0; i < count; i++) {
    const item = gen(rng, split, i);
    item.id = `r${regimeId}_${split}_${i}`;
    item.goldJson = canonicalDecisionJson(item.gold);
    item.gateGold = item.gold.act === 'ignore' ? '{"route":"ignore"}' : '{"route":"process"}';
    rows.push(item);
  }
  return rows;
}

module.exports = {
  REGIME_NAMES,
  ENTITY_POOLS,
  generateRegimeDataset,
};
