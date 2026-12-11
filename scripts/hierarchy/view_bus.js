// App-blind @view parser, generic ARIA formatter, and concurrent live BRO_CONTROL desktop bus.
// Zero per-app DOM scrapers and zero $0..$4 regex templates.

'use strict';

const fs = require('fs');
const os = require('os');
const path = require('path');
const cp = require('child_process');

const INTERACTIVE_ROLES = new Set([
  'button', 'textbox', 'radio', 'combobox', 'tab', 'option', 'slider', 'checkbox', 'menuitem',
]);

function parseQuotedStrings(str) {
  const out = [];
  let i = 0;
  while (i < str.length) {
    if (str[i] === '"') {
      let s = '';
      i++;
      while (i < str.length && str[i] !== '"') {
        if (str[i] === '\\' && i + 1 < str.length) { s += str[i + 1]; i += 2; }
        else { s += str[i++]; }
      }
      if (i < str.length && str[i] === '"') i++;
      out.push(s);
    } else {
      i++;
    }
  }
  return out;
}

function parseViewJson(rawOrObj) {
  let obj = rawOrObj;
  if (typeof obj === 'string') {
    try { obj = JSON.parse(obj); } catch (_) { return { rev: 'r0', appId: '', windowTitle: '', items: [], enabledControls: [] }; }
  }
  if (!obj || typeof obj !== 'object') {
    return { rev: 'r0', appId: '', windowTitle: '', items: [], enabledControls: [] };
  }
  const rev = obj.rev || 'r0';
  const w0 = (Array.isArray(obj.windows) && obj.windows[0]) || {};
  const appId = w0.appId || '';
  const windowTitle = w0.title || '';
  const items = [];
  const enabledControls = [];
  for (const it of (obj.items || [])) {
    const rec = {
      handle: it.handle || '',
      role: it.role || '',
      flags: it.flags || '',
      name: it.name || '',
      value: it.value === undefined ? null : it.value,
      depth: it.depth || 0,
      inDialog: !!it.inDialog,
      scope: it.scope || 'main',
    };
    items.push(rec);
    if (INTERACTIVE_ROLES.has(rec.role) && rec.flags.indexOf('!') < 0) {
      enabledControls.push(rec);
    }
  }
  return { rev, appId, windowTitle, items, enabledControls };
}

function parseView(rawView) {
  if (rawView && typeof rawView === 'object') return parseViewJson(rawView);
  const str = String(rawView || '');
  if (str.trimStart().startsWith('{')) return parseViewJson(str);
  const lines = str.split('\n');
  let rev = 'r0';
  let appId = '';
  let windowTitle = '';
  const items = [];
  let dialogDepth = -1;

  for (const raw of lines) {
    const trimmed = raw.trim();
    if (!trimmed) continue;
    if (trimmed.startsWith('@view ')) {
      const m = /^@view\s+(r\d+)/.exec(trimmed);
      if (m) rev = m[1];
      continue;
    }
    if (/^w\d+\*?/.test(trimmed)) {
      const m = /^w\d+\*?\s+(\S+)\s+"([^"]*)"/.exec(trimmed);
      if (m) { appId = m[1]; windowTitle = m[2]; }
      continue;
    }
    const lead = /^(\s*)(\d+)\.(\d+)(?:-(\d+))?\s+([a-z]+)([*!@^]*)(.*)$/.exec(raw);
    if (!lead) continue;
    const depth = lead[1].length;
    const winNum = lead[2];
    const startId = parseInt(lead[3], 10);
    const endId = lead[4] ? parseInt(lead[4], 10) : startId;
    const role = lead[5];
    const flags = lead[6] || '';
    const rest = lead[7] || '';

    if (dialogDepth >= 0 && depth <= dialogDepth) dialogDepth = -1;
    const inDialog = (dialogDepth >= 0 && depth > dialogDepth);
    if (role === 'dialog') dialogDepth = depth;

    if (endId > startId) {
      const names = parseQuotedStrings(rest);
      const count = endId - startId + 1;
      for (let k = 0; k < count; k++) {
        items.push({
          handle: winNum + '.' + (startId + k),
          role, flags,
          name: names[k] || '',
          value: null,
          depth, inDialog,
        });
      }
    } else {
      let value = null;
      let namePart = rest;
      const eqIdx = rest.indexOf(' ="');
      if (eqIdx >= 0) {
        namePart = rest.slice(0, eqIdx);
        const vals = parseQuotedStrings(rest.slice(eqIdx + 2));
        value = vals.length ? vals[0] : '';
      }
      const names = parseQuotedStrings(namePart);
      items.push({
        handle: winNum + '.' + startId,
        role, flags,
        name: names.length ? names[0] : '',
        value,
        depth, inDialog,
      });
    }
  }

  const enabledControls = [];
  for (const it of items) {
    if (INTERACTIVE_ROLES.has(it.role) && it.flags.indexOf('!') < 0) {
      enabledControls.push(it);
    }
  }
  return { rev, appId, windowTitle, items, enabledControls };
}

function cleanControlLabel(rawName, role) {
  let s = String(rawName || '').trim();
  if (!s) return role === 'textbox' ? 'Editor' : String(role || '');
  s = s.replace(/[…]+$/g, '').replace(/\.{3}$/g, '').trim();
  s = s.replace(/\s*\([^)]*\)\s*$/, '').trim();
  const commaIdx = s.indexOf(',');
  if (commaIdx > 0) s = s.slice(0, commaIdx).trim();
  if (/[A-Za-z]{2,}\s+\d+$/.test(s)) s = s.replace(/\s+\d+$/, '').trim();
  return s.length > 40 ? s.slice(0, 40).trim() : s;
}

// 100% generic, app-blind ARIA role formatter — works identically for any bro app.
function formatGenericView(parsed) {
  const out = [];
  out.push('WIN: ' + parsed.appId + ' "' + parsed.windowTitle + '"');

  const dialogs = [];
  const statuses = [];
  const active = [];
  const fields = [];
  const texts = [];
  const dlgBtns = [];
  const btns = [];
  const seenText = new Set();
  const seenBtn = new Set();

  for (const it of parsed.items) {
    if (it.role === 'dialog' && it.name) {
      dialogs.push(it.name);
    } else if ((it.role === 'status' || it.role === 'alert') && it.name) {
      statuses.push(it.name);
    }
    if (it.flags.indexOf('*') >= 0 && it.name && active.indexOf(it.name) < 0) {
      active.push(it.name);
    }
    if ((it.role === 'textbox' || it.role === 'combobox') && it.value !== null) {
      const lbl = it.name || 'Editor';
      const v = it.value.length > 96 ? it.value.slice(0, 96) + '...' : it.value;
      fields.push(lbl + '="' + v + '"');
    }
    if (it.role === 'text' && it.name) {
      const t = it.name.trim();
      if (t.length >= 2 && !seenText.has(t)) {
        seenText.add(t);
        texts.push(t.length > 72 ? t.slice(0, 72) + '...' : t);
      }
    }
    if ((it.role === 'button' || it.role === 'radio' || it.role === 'tab') &&
        it.flags.indexOf('!') < 0 && it.name) {
      const n = it.name.trim();
      if (n.length > 2 && !/^#[0-9a-fA-F]{6}$/.test(n) && !seenBtn.has(n)) {
        seenBtn.add(n);
        const clipped = n.length > 40 ? n.slice(0, 40) : n;
        if (it.inDialog) dlgBtns.push(clipped);
        else btns.push(clipped);
      }
    }
  }

  const allBtns = dlgBtns.length ? dlgBtns.concat(btns) : btns;
  const q = s => '"' + s + '"';
  if (dialogs.length) out.push('DLG: ' + dialogs.slice(0, 2).map(q).join(' | '));
  if (statuses.length) out.push('STATUS: ' + statuses.slice(0, 2).map(q).join(' | '));
  if (active.length) out.push('ACTIVE: ' + active.slice(0, 6).map(q).join(', '));
  if (fields.length) out.push('FIELDS: ' + fields.slice(0, 6).join(' ; '));
  if (texts.length) out.push('TEXT: ' + texts.slice(0, 28).map(q).join(' | '));
  if (allBtns.length) out.push('BTNS: ' + allBtns.slice(0, 28).map(q).join(' | '));
  return out.join('\n');
}

function summarizeDiff(rawDiff) {
  const lines = String(rawDiff || '').split('\n').map(l => l.trim()).filter(Boolean);
  if (!lines.length) return '@view =';
  if (lines.length === 1 && lines[0].endsWith('=')) return lines[0];
  const kept = [lines[0]];
  for (let i = 1; i < lines.length && kept.length < 7; i++) {
    const l = lines[i];
    kept.push(l.length > 72 ? l.slice(0, 72) + '...' : l);
  }
  return kept.join('\n');
}

function filterCandidates(parsed, excludeHandles, op, targetName) {
  const dlg = [];
  const main = [];
  for (const it of parsed.enabledControls) {
    if (excludeHandles && excludeHandles.has(it.handle)) continue;
    if (it.inDialog) dlg.push(it);
    else main.push(it);
  }
  const pool = dlg.length > 0 ? dlg : main;
  if (!pool.length) return [];

  if (op === 'set' || op === 'key') {
    const tbs = pool.filter(it => it.role === 'textbox' || it.role === 'combobox');
    return tbs.length > 0 ? tbs : pool;
  }

  const cleanT = cleanControlLabel(targetName || '', '');
  const skipShort = cleanT.length > 2;
  const skipHexSwatch = !cleanT.startsWith('#');
  const filtered = pool.filter(it => {
    if (it.role === 'textbox' || it.role === 'slider' || it.role === 'option') return false;
    if (skipShort && it.name && it.name.trim().length <= 2) return false;
    if (skipHexSwatch && it.name && /^#[0-9a-fA-F]{6}$/.test(it.name.trim())) return false;
    return true;
  });
  return filtered.length > 0 ? filtered : pool;
}

// ── Live Concurrent Multi-Window BRO_CONTROL Bus ─────────────────────────────

function sleepMsSync(ms) {
  if (typeof globalThis.wallSleep === 'function') {
    globalThis.wallSleep(ms);
    return;
  }
  const end = Date.now() + ms;
  while (Date.now() < end) { /* short startup spin fallback */ }
}

function spawnLiveDesktop(apps, opts) {
  const o = opts || {};
  const broBin = o.broBin || '/home/j/projects/bro/build-release/bro-headless';
  const ctlBin = o.ctlBin || '/home/j/projects/bro/build-release/bro-ctl';
  const appsRoot = o.appsRoot || '/home/j/projects/helmapps';
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'bro_3lvl_desk_'));
  const rtDir = path.join(tmpRoot, 'rt');
  fs.mkdirSync(rtDir, { recursive: true, mode: 0o700 });

  const procs = {};
  const socks = {};
  const holdExpr = 'advanceTime(120); advanceRealtime(180000, { targetHz: 120 })';

  for (const app of apps) {
    const cfg = path.join(tmpRoot, app + '_cfg');
    const dat = path.join(tmpRoot, app + '_dat');
    fs.mkdirSync(cfg, { recursive: true });
    fs.mkdirSync(dat, { recursive: true });
    const sockName = 'live-' + app;
    socks[app] = path.join(rtDir, 'bro-control', sockName + '.sock');
    const env = Object.assign({}, process.env, {
      XDG_RUNTIME_DIR: rtDir,
      XDG_CONFIG_HOME: cfg,
      XDG_DATA_HOME: dat,
      XDG_CACHE_HOME: process.env.XDG_CACHE_HOME || path.join(os.homedir(), '.cache'),
      BRO_CONTROL: sockName,
    });
    procs[app] = cp.spawn(broBin, ['--no-gpu', path.join(appsRoot, app), '-e', holdExpr], {
      env,
      stdio: 'ignore',
    });
  }

  // Wait for all live BRO_CONTROL sockets to come online and answer `view`
  const hasBroCtl = !!(globalThis.bro && bro.ctl && bro.ctl.available);
  const hasHostCtl = !hasBroCtl && !!(globalThis.__host && typeof globalThis.__host.connectControl === 'function');
  const hasNativeCtl = hasBroCtl || hasHostCtl;
  const clients = {};
  const deadline = Date.now() + (o.startupTimeoutMs || 12000);
  const ready = new Set();

  function openClient(sockPath) {
    if (hasBroCtl) return bro.ctl.connect(sockPath);
    if (hasHostCtl) return globalThis.__host.connectControl(sockPath);
    return null;
  }
  function callClient(c, argv) {
    if (hasBroCtl) return String(c.callSync(argv) || '');
    return String(c.call(argv) || '');
  }

  while (ready.size < apps.length && Date.now() < deadline) {
    for (const app of apps) {
      if (ready.has(app)) continue;
      if (!fs.existsSync(socks[app])) continue;
      try {
        if (hasNativeCtl) {
          if (!clients[app]) clients[app] = openClient(socks[app]);
          if (clients[app]) {
            const v = callClient(clients[app], ['view', '--json']);
            if (v.indexOf('"rev"') >= 0 || v.indexOf('@view') >= 0) ready.add(app);
          }
        } else {
          const v = cp.execFileSync(ctlBin, ['-S', socks[app], 'view'], { encoding: 'utf-8' });
          if (v && v.indexOf('@view') >= 0) ready.add(app);
        }
      } catch (e) {
        if (clients[app]) { try { clients[app].close(); } catch (_) {} clients[app] = null; }
      }
    }
    if (ready.size < apps.length) sleepMsSync(25);
  }
  if (ready.size < apps.length) {
    const missing = apps.filter(a => !ready.has(a));
    for (const app of apps) {
      if (clients[app]) { try { clients[app].close(); } catch (e) {} }
      try { procs[app].kill('SIGKILL'); } catch (e) {}
    }
    try { fs.rmSync(tmpRoot, { recursive: true, force: true }); } catch (e) {}
    throw new Error('spawnLiveDesktop timed out waiting for: ' + missing.join(', '));
  }

  function ensureClient(app) {
    if (!hasNativeCtl) return null;
    if (!clients[app] || clients[app].closed) clients[app] = openClient(socks[app]);
    return clients[app];
  }

  function execCtl(app, argv) {
    const sock = socks[app];
    if (!sock) throw new Error('unknown live app: ' + app);
    if (hasNativeCtl) {
      let c = ensureClient(app);
      if (c) {
        try {
          const out = callClient(c, argv).trim();
          return out || '@view =';
        } catch (e) {
          try { c.close(); } catch (_) {}
          clients[app] = null;
          c = ensureClient(app);
          if (c) {
            const out = callClient(c, argv).trim();
            return out || '@view =';
          }
        }
      }
    }
    const res = cp.spawnSync(ctlBin, ['-S', sock].concat(argv), { encoding: 'utf-8' });
    const out = String(res.stdout || '').trim();
    const err = String(res.stderr || '').trim();
    return out || err || '@view =';
  }

  function batchCtl(appList, argvList) {
    if (hasBroCtl) {
      const cList = appList.map(a => ensureClient(a));
      const replies = bro.ctl.batchSync(cList, argvList);
      const out = [];
      for (let i = 0; i < appList.length; i++) {
        const s = String((replies && replies[i]) || '').trim();
        out.push(s || '@view =');
      }
      return out;
    }
    if (hasHostCtl && typeof globalThis.__host.batchControl === 'function') {
      const cList = appList.map(a => ensureClient(a));
      const replies = globalThis.__host.batchControl(cList, argvList);
      const out = [];
      for (let i = 0; i < appList.length; i++) {
        const s = String((replies && replies[i]) || '').trim();
        out.push(s || '@view =');
      }
      return out;
    }
    return appList.map((a, i) => execCtl(a, argvList[i]));
  }

  return {
    apps: apps.slice(),
    socks,
    clients,
    hasNativeCtl,
    hasBroCtl,
    execCtl,
    batch: batchCtl,
    view(app) {
      return execCtl(app, ['view', '--json']);
    },
    viewText(app) {
      return execCtl(app, ['view']);
    },
    act(app, op, handle, arg, actorTag) {
      const extra = actorTag ? ['--actor=' + actorTag] : [];
      if (op === 'click') return execCtl(app, ['click', handle].concat(extra));
      if (op === 'set') return execCtl(app, ['set', handle, arg == null ? '' : String(arg)].concat(extra));
      if (op === 'key') return execCtl(app, ['key', handle, arg || 'Enter'].concat(extra));
      return '@view =';
    },
    shutdown() {
      for (const app of apps) {
        if (clients[app]) { try { clients[app].close(); } catch (e) {} }
        try { procs[app].kill('SIGKILL'); } catch (e) {}
      }
      sleepMsSync(30);
      try { fs.rmSync(tmpRoot, { recursive: true, force: true }); } catch (e) {}
    },
  };
}

function makeLocalAdapter(ctlFn, appName) {
  return {
    apps: [appName],
    view() { return ctlFn('view'); },
    act(_app, op, handle, arg) {
      if (op === 'click') return ctlFn('click', handle);
      if (op === 'set') return ctlFn('set', handle, arg == null ? '' : String(arg));
      if (op === 'key') return ctlFn('key', handle, arg || 'Enter');
      return '@view =';
    },
    shutdown() {},
  };
}

module.exports = {
  INTERACTIVE_ROLES,
  parseView,
  parseViewJson,
  cleanControlLabel,
  formatGenericView,
  summarizeDiff,
  filterCandidates,
  spawnLiveDesktop,
  makeLocalAdapter,
};
