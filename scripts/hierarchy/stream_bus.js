// Zero-Spawn Persistent Pipelined @view --since=rN Stream Multiplexer.
// Polls all live BRO_CONTROL helmapps concurrently in one pipelined brolink batch (<0.5 ms/tick),
// maintains per-app revision watermarks so controller self-actuations never echo back as external
// stream events, and exposes an external-actor handle for injecting authentic live desktop mutations.

'use strict';

const vb = require('/home/j/projects/brolm/scripts/hierarchy/view_bus.js');

function wallNowMs() {
  return (globalThis.__host && globalThis.__host.wallMs) ? globalThis.__host.wallMs() : Date.now();
}

function parseRevHeader(raw) {
  const first = String(raw || '').split('\n')[0].trim();
  const m = /^@view\s+(r\d+)(?:\s+(.*))?$/.exec(first);
  if (!m) return { rev: null, unchanged: false, header: first };
  const rest = (m[2] || '').trim();
  return { rev: m[1], unchanged: rest === '=', header: first };
}

function summarizeStreamDiff(raw) {
  const lines = String(raw || '').split('\n').map(l => l.trim()).filter(Boolean);
  if (lines.length <= 1) return lines[0] || '';
  const header = lines[0];
  const body = lines.slice(1);
  const hi = [];
  const lo = [];
  for (const l of body) {
    if (l.indexOf('="') >= 0 || l.indexOf('On Light:') >= 0 || l.indexOf('Remove ') >= 0 || l.indexOf('w0 "') >= 0) {
      hi.push(l);
    } else {
      lo.push(l);
    }
  }
  const picked = hi.concat(lo).slice(0, 8);
  return header + '\n' + picked.join('\n');
}

function createStreamMultiplexer(bus) {
  const apps = bus.apps.slice();
  const revs = {};
  const rawViews = {};
  const parsedViews = {};
  const genericViews = {};
  let tickCount = 0;

  function updateCachedView(app, rawFull) {
    rawViews[app] = rawFull;
    const parsed = vb.parseView(rawFull);
    if (parsed.rev && parsed.rev !== 'r0') revs[app] = parsed.rev;
    else {
      const h = parseRevHeader(rawFull);
      if (h.rev) revs[app] = h.rev;
    }
    parsedViews[app] = parsed;
    genericViews[app] = vb.formatGenericView(parsed);
    return parsed;
  }

  function init() {
    const t0 = wallNowMs();
    const argvs = apps.map(() => ['view', '--json']);
    const replies = bus.batch ? bus.batch(apps, argvs) : apps.map(a => bus.view(a));
    for (let i = 0; i < apps.length; i++) {
      updateCachedView(apps[i], replies[i]);
    }
    return { initMs: wallNowMs() - t0, revs: Object.assign({}, revs) };
  }

  // Pipelined @view --since=rN --exclude-actor=clockwork poll across all live windows simultaneously.
  function tick() {
    const t0 = wallNowMs();
    tickCount++;
    const argvs = apps.map(a => revs[a]
      ? ['view', '--since=' + revs[a], '--exclude-actor=clockwork']
      : ['view']);
    const replies = bus.batch ? bus.batch(apps, argvs) : apps.map((a, i) => bus.execCtl(a, argvs[i]));
    const changed = [];

    for (let i = 0; i < apps.length; i++) {
      const app = apps[i];
      const raw = String(replies[i] || '').trim();
      const h = parseRevHeader(raw);
      if (h.unchanged) {
        if (h.rev) revs[app] = h.rev;
        continue;
      }
      if (!raw || raw === '@view =') continue;
      const prevRev = revs[app] || 'r0';
      if (h.rev) revs[app] = h.rev;
      changed.push({
        app,
        prevRev,
        rev: revs[app] || prevRev,
        rawDelta: raw,
        diffSummary: summarizeStreamDiff(raw),
      });
    }

    // Refresh structured JSON view ONLY for apps whose revision actually changed (pipelined!)
    if (changed.length > 0) {
      const cApps = changed.map(d => d.app);
      const cArgvs = cApps.map(() => ['view', '--json']);
      const fulls = bus.batch ? bus.batch(cApps, cArgvs) : cApps.map(a => bus.view(a));
      for (let i = 0; i < changed.length; i++) {
        const app = changed[i].app;
        const parsed = updateCachedView(app, fulls[i]);
        changed[i].parsed = parsed;
        changed[i].genericView = genericViews[app];
      }
    }

    return {
      tickIdx: tickCount,
      tickMs: wallNowMs() - t0,
      changedCount: changed.length,
      deltas: changed,
    };
  }

  // Controller-owned bus adapter: stamps every action with --actor=clockwork AND advances revs[app]
  // so both engine-side --exclude-actor=clockwork and local watermarks prevent self-echo loops.
  const controllerBus = {
    apps: apps.slice(),
    view(app) {
      const raw = bus.view(app);
      updateCachedView(app, raw);
      return raw;
    },
    act(app, op, handle, arg) {
      const rawDiff = bus.act(app, op, handle, arg, 'clockwork');
      const h = parseRevHeader(rawDiff);
      if (h.rev) revs[app] = h.rev;
      return rawDiff;
    },
  };

  // Sync watermarks after any bulk controller run (e.g. L3 episode finished) so trailing settle
  // revisions caused by the controller are absorbed cleanly.
  function absorbControllerState(targetApps) {
    const list = targetApps || apps;
    const replies = bus.batch ? bus.batch(list, list.map(() => ['view', '--json'])) : list.map(a => bus.view(a));
    for (let i = 0; i < list.length; i++) {
      updateCachedView(list[i], replies[i]);
    }
  }

  // External-actor adapter: performs real live BRO_CONTROL mutations on the running apps WITHOUT
  // advancing mux.revs[app], so the next mux.tick() naturally discovers the external @view --since=rN diff!
  function createExternalActor() {
    return {
      view(app) {
        return bus.view(app);
      },
      act(app, op, handle, arg) {
        return bus.act(app, op, handle, arg);
      },
    };
  }

  return {
    apps,
    revs,
    rawViews,
    parsedViews,
    genericViews,
    controllerBus,
    init,
    tick,
    absorbControllerState,
    createExternalActor,
  };
}

module.exports = {
  parseRevHeader,
  summarizeStreamDiff,
  createStreamMultiplexer,
};
