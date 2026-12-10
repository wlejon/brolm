// Stackable 3-layer sliver clockwork runtime for bro @view actuation.
// Uses 1-token control slot pointers (0..33) + universal literal registers ($0..$3)
// so 3-layer cache-resident models (~10 MB VRAM each) ground arbitrary unseen values & handles.

'use strict';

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

// ── Universal Literal Register Extractor ($0..$4, $C) ────────────────────────

function extractGoalArgs(goal, carry) {
  const list = [];
  const seen = new Set();
  const addLit = (s) => {
    const t = String(s || '').trim();
    if (!t || seen.has(t)) return;
    seen.add(t);
    list.push(t);
  };

  // 1. Double-quoted literals
  const qRe = /"([^"]+)"/g;
  let m;
  while ((m = qRe.exec(goal)) !== null) addLit(m[1]);

  // 2. Hex colors (#rrggbb)
  const hexRe = /#[0-9a-fA-F]{6}\b/g;
  while ((m = hexRe.exec(goal)) !== null) addLit(m[0].toLowerCase());

  // 3. Arithmetic expressions containing digits and operators
  const exprRe = /[0-9(][0-9()+/*-]{2,}[0-9)]/g;
  while ((m = exprRe.exec(goal)) !== null) {
    if (/[+/*-]/.test(m[0]) && /\d/.test(m[0])) addLit(m[0]);
  }

  // 4. City names after Add / city / world city (before "to world" / "and" / "then" / ",")
  const cityRe = /\b(?:add(?:\s+world)?(?:\s+city)?)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)(?=\s+(?:to\b|and\b|then\b)|,|$)/gi;
  while ((m = cityRe.exec(goal)) !== null) {
    const cand = m[1].trim();
    if (!/^(To|World|City|Buffer|Palette|Current)$/i.test(cand)) addLit(cand);
  }

  // 5. Search/find query spans (for charmap/editor unquoted queries)
  const qSpanRe = /\b(?:search|find)\s+(?!and\s+replace)([a-zA-Z][a-zA-Z0-9 _-]{1,28}?)(?=\s*(?:,|and\b|then\b|append\b|add\b|replace\b|copy\b|close\b|in\b|$))/gi;
  while ((m = qSpanRe.exec(goal)) !== null) {
    const cand = m[1].trim();
    if (cand && cand.indexOf('"') < 0 && !/^(for|characters|character)$/i.test(cand)) addLit(cand);
  }

  // 6. Unquoted texteditor "type <text> ..." / "replace all with <rep>"
  const typeRe = /\btype\s+([a-zA-Z0-9 :_-]{3,40}?)(?=\s+(?:word wrap|find|replace|and\b|then\b)|$)/i;
  if ((m = typeRe.exec(goal)) !== null) addLit(m[1].trim());
  const repWithRe = /\breplace(?:\s+all)?\s+with\s+([a-zA-Z0-9_-]{2,24})(?=\s|$)/i;
  if ((m = repWithRe.exec(goal)) !== null) addLit(m[1].trim());

  const argsMap = {};
  const parts = [];
  for (let i = 0; i < Math.min(list.length, 5); i++) {
    const k = '$' + i;
    argsMap[k] = list[i];
    parts.push(k + '="' + list[i] + '"');
  }
  if (carry) {
    argsMap.$C = carry;
    parts.push('$C="' + carry + '"');
  }
  return { argsMap, argsLine: parts.length ? parts.join(' | ') : 'none' };
}

function templatizeVal(rawVal, argsMap) {
  if (!rawVal) return '';
  for (const k of Object.keys(argsMap)) {
    if (argsMap[k] === rawVal || argsMap[k].toLowerCase() === rawVal.toLowerCase()) return k;
  }
  return rawVal;
}

function templatizeText(text, argsMap) {
  let out = String(text || '');
  if (!argsMap) return out;
  const keys = Object.keys(argsMap)
    .filter(k => k !== '$C' && argsMap[k] && argsMap[k].length >= 2)
    .sort((a, b) => argsMap[b].length - argsMap[a].length);
  for (const k of keys) {
    const val = argsMap[k];
    const escaped = val.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    out = out.replace(new RegExp(escaped, 'gi'), k);
  }
  return out;
}

function formatArgSlots(argsMap) {
  const keys = Object.keys(argsMap || {});
  return keys.length ? keys.join(', ') : 'none';
}

function resolveArg(val, argsMap) {
  if (!val) return '';
  if (argsMap[val] != null) return argsMap[val];
  let out = val;
  for (const k of Object.keys(argsMap)) {
    if (out.indexOf(k) >= 0) out = out.split(k).join(argsMap[k]);
  }
  return out;
}

// ── @view Parser & Compact Slot Projection ───────────────────────────────────

function parseAndExpandView(rawView) {
  const lines = String(rawView || '').split('\n');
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
    const leadMatch = /^(\s*)(\d+)\.(\d+)(?:-(\d+))?\s+([a-z]+)([*!@^]*)(.*)$/.exec(raw);
    if (!leadMatch) continue;
    const depth = leadMatch[1].length;
    const win = leadMatch[2];
    const hStart = parseInt(leadMatch[3], 10);
    const hEnd = leadMatch[4] ? parseInt(leadMatch[4], 10) : hStart;
    const role = leadMatch[5];
    const flags = leadMatch[6] || '';
    const rest = (leadMatch[7] || '').trim();

    if (dialogDepth >= 0 && depth <= dialogDepth) dialogDepth = -1;
    if (role === 'dialog') dialogDepth = depth;
    const inDialog = (dialogDepth >= 0 && depth > dialogDepth) || role === 'dialog';

    if (hEnd > hStart) {
      const names = parseQuotedStrings(rest);
      const count = hEnd - hStart + 1;
      for (let k = 0; k < count; k++) {
        items.push({
          handle: win + '.' + (hStart + k), role, flags,
          name: k < names.length ? names[k] : '', value: null, depth, inDialog,
        });
      }
    } else {
      let val = null;
      let restNoVal = rest;
      const valIdx = rest.indexOf('="');
      if (valIdx >= 0) {
        const vals = parseQuotedStrings(rest.slice(valIdx + 1));
        val = vals.length > 0 ? vals[0] : '';
        restNoVal = rest.slice(0, valIdx).trim();
      }
      const names = parseQuotedStrings(restNoVal);
      items.push({
        handle: win + '.' + hStart, role, flags,
        name: names.length > 0 ? names[0] : '', value: val, depth, inDialog,
      });
    }
  }

  const enabledControls = [];
  for (const it of items) {
    if (INTERACTIVE_ROLES.has(it.role) && it.flags.indexOf('!') < 0) enabledControls.push(it);
  }
  return { rev, appId, windowTitle, items, enabledControls };
}

function buildStateSummary(parsed) {
  const out = [];
  out.push('W: ' + parsed.appId + ' "' + parsed.windowTitle + '"');
  const dialogs = [];
  const toasts = [];
  const selected = [];
  const values = [];
  const texts = [];
  const ready = [];

  for (const it of parsed.items) {
    if (it.role === 'dialog') dialogs.push('"' + it.name + '"');
    else if (it.role === 'status') toasts.push(it.name);
    else if (it.flags.indexOf('*') >= 0 && it.name) selected.push(it.name);
    if ((it.role === 'textbox' || it.role === 'combobox') && it.value !== null) {
      const lbl = it.name || 'Editor';
      const v = it.value.length > 36 ? it.value.slice(0, 36) + '...' : it.value;
      values.push(lbl + '="' + v + '"');
    }
    if (it.role === 'button' && it.flags.indexOf('!') < 0 &&
        (it.name === 'Clear' || it.name === 'Copy Buffer' || it.name === 'Replace All' || it.name === 'Add')) {
      ready.push(it.name);
    }
    if (it.role === 'text' && it.name) {
      if (/(Ans =|in history|world cit|char|SCIENTIFIC|BASIC|PROGRAMMER|DEG|RAD|Saved Palettes|Alarms|Timers|Stopwatch|Search Results|#[0-9A-Fa-f]{6})/i.test(it.name) ||
          /^(Tokyo|London|New York|Chicago|Seattle|Miami|Boston|Denver|Dallas|Atlanta|San Francisco|Washington)$/.test(it.name)) {
        if (texts.indexOf(it.name) < 0) texts.push(it.name);
      }
    }
  }
  if (dialogs.length > 0) out.push('DLG: ' + dialogs.slice(0, 2).join(' '));
  if (toasts.length > 0) out.push('TOAST: ' + toasts[0]);
  if (selected.length > 0) out.push('SEL: ' + selected.slice(0, 5).join(', '));
  if (values.length > 0) out.push('VAL: ' + values.slice(0, 4).join(' ; '));
  if (ready.length > 0) out.push('READY: ' + ready.slice(0, 4).join(', '));
  if (texts.length > 0) out.push('TXT: ' + texts.slice(0, 8).join(' | '));
  return out.join('\n');
}

function selectControls(parsed, excludeHandles, maxControls, permOrder) {
  const cap = maxControls || 32;
  const dlg = [];
  const main = [];
  for (const it of parsed.enabledControls) {
    if (excludeHandles && excludeHandles.has(it.handle)) continue;
    if (it.inDialog) dlg.push(it);
    else main.push(it);
  }
  let chosen = dlg.length > 0 ? dlg.concat(main) : main;
  if (chosen.length > cap) {
    const prio = [];
    const rest = [];
    for (const it of chosen) {
      if (it.role !== 'option' && it.role !== 'slider' &&
          (it.inDialog || it.role === 'textbox' || it.role === 'radio' || it.role === 'tab' ||
           it.role === 'combobox' || it.name.length > 2)) prio.push(it);
      else rest.push(it);
    }
    chosen = prio.concat(rest).slice(0, cap);
  }
  if (permOrder && permOrder.length === chosen.length) {
    chosen = permOrder.map(idx => chosen[idx]);
  }
  const slotIds = [];
  const lines = [];
  for (let i = 0; i < chosen.length; i++) {
    const it = chosen[i];
    const sid = String(i);
    slotIds.push(sid);
    const lbl = it.name || (it.role === 'textbox' ? 'Editor' : it.role);
    const shortName = lbl.length > 34 ? lbl.slice(0, 34) : lbl;
    const tag = it.inDialog ? 'dlg ' : '';
    lines.push(sid + ' ' + tag + it.role + (it.flags.indexOf('*') >= 0 ? '*' : '') + ' "' + shortName + '"');
  }
  return { controls: chosen, slotIds, text: lines.join('\n') };
}

function summarizeDiff(rawDiff) {
  const lines = String(rawDiff || '').split('\n').map(l => l.trim()).filter(Boolean);
  if (lines.length === 0) return '@view =';
  if (lines.length === 1 && lines[0].endsWith('=')) return lines[0];
  const kept = [lines[0]];
  for (let i = 1; i < lines.length && kept.length < 7; i++) {
    const l = lines[i];
    kept.push(l.length > 68 ? l.slice(0, 68) + '...' : l);
  }
  return kept.join('\n');
}

// ── Shared Prompt Formatters ─────────────────────────────────────────────────

function formatRouterPrompt(goal) {
  return '<|im_start|>system\nRoute desktop goal to app pipeline JSON.<|im_end|>\n' +
    '<|im_start|>user\nGOAL: ' + goal + '<|im_end|>\n<|im_start|>assistant\n';
}

function formatPlanPrompt(goal, appId, argsMapOrLine, stateSummary, histLines) {
  const isMap = argsMapOrLine && typeof argsMapOrLine === 'object';
  const gText = isMap ? templatizeText(goal, argsMapOrLine) : goal;
  const sText = isMap ? templatizeText(stateSummary, argsMapOrLine) : stateSummary;
  const slotsStr = isMap ? formatArgSlots(argsMapOrLine) : argsMapOrLine;
  const u = 'APP: ' + appId + '\nSTATE:\n' + sText +
    '\nHIST:\n' + (histLines.length ? histLines.slice(-6).join('\n') : 'none') +
    '\nSLOTS: ' + slotsStr + '\nGOAL: ' + gText;
  return '<|im_start|>system\nPlan next UI step JSON.<|im_end|>\n<|im_start|>user\n' + u + '<|im_end|>\n<|im_start|>assistant\n';
}

function cleanControlLabel(rawName, role) {
  let s = String(rawName || '').trim();
  if (!s) return role === 'textbox' ? 'Editor' : String(role || '');
  s = s.replace(/[…]+$/g, '').replace(/\.{3}$/g, '').trim();
  s = s.replace(/\s*\([^)]*\)\s*$/, '').trim();
  const commaIdx = s.indexOf(',');
  if (commaIdx > 0) s = s.slice(0, commaIdx).trim();
  if (/[A-Za-z]{2,}\s+\d+$/.test(s)) s = s.replace(/\s+\d+$/, '').trim();
  return s.length > 34 ? s.slice(0, 34).trim() : s;
}

function formatActPairPrompt(op, targetName, ctrl) {
  const cleanT = cleanControlLabel(targetName, '');
  const cleanC = cleanControlLabel(ctrl.name, ctrl.role);
  const tag = ctrl.inDialog ? 'dlg ' : '';
  const u = 'TARGET: ' + op + ' "' + cleanT + '"\nCAND: [' + tag + ctrl.role + '] "' + cleanC + '"';
  return '<|im_start|>system\nDoes CAND control match TARGET action? JSON.<|im_end|>\n<|im_start|>user\n' + u + '<|im_end|>\n<|im_start|>assistant\n';
}

function filterActCandidates(enabledControls, excludeHandles, op, targetName) {
  const dlg = [];
  const main = [];
  for (const it of enabledControls) {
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

  const cleanT = cleanControlLabel(targetName, '');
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

function scanActCandidates(stackAct, actG, op, targetName, candidates) {
  let bestCtrl = candidates[0] || null;
  let bestScore = -1e9;
  let bestMargin = 0;
  let totalMs = 0;
  for (let i = 0; i < candidates.length; i++) {
    const cand = candidates[i];
    const res = runSliver(stackAct, formatActPairPrompt(op, targetName, cand), actG, 10);
    totalMs += res.ms;
    const isMatch = !!(res.parsed && res.parsed.match);
    const margin = Number.isFinite(res.margin) ? res.margin : 0;
    const score = isMatch ? margin : -margin;
    if (score > bestScore) {
      bestScore = score;
      bestMargin = margin;
      bestCtrl = cand;
    }
  }
  return { ctrl: bestCtrl, score: bestScore, margin: bestMargin, ms: totalMs, calls: candidates.length };
}

function formatCriticPrompt(goal, subgoal, actDesc, diffSummary, stateSummary) {
  const u = 'GOAL: ' + goal + '\nSUBGOAL: ' + subgoal + '\nACT: ' + actDesc +
    '\nDIFF:\n' + diffSummary + '\nSTATE:\n' + stateSummary;
  return '<|im_start|>system\nVerify diff JSON.<|im_end|>\n<|im_start|>user\n' + u + '<|im_end|>\n<|im_start|>assistant\n';
}

function formatMonoPrompt(goal, appId, argsLine, histLines, controlsText) {
  const u = 'GOAL: ' + goal + '\nARGS: ' + argsLine + '\nAPP: ' + appId +
    '\nHIST:\n' + (histLines.length ? histLines.slice(-5).join('\n') : 'none') + '\nCONTROLS:\n' + controlsText;
  return '<|im_start|>system\nOutput next control slot JSON or done.<|im_end|>\n<|im_start|>user\n' + u + '<|im_end|>\n<|im_start|>assistant\n';
}

// ── Dynamic JSON-Schema Grammars ─────────────────────────────────────────────

const APP_ENUM = ['helm.calculator', 'helm.charmap', 'helm.clock', 'helm.colorpicker', 'helm.texteditor', 'none'];

function buildRouterGrammar(lm) {
  return lm.Grammar.jsonSchema({
    type: 'object',
    properties: {
      app1: { enum: APP_ENUM },
      app2: { enum: APP_ENUM },
      carryTag: { enum: ['none', 'Total: ', 'Accent: ', 'Color: ', 'Symbol: '] },
      stage2Replace: { type: 'boolean' },
      escalate: { type: 'boolean' },
    },
    required: ['app1', 'app2', 'carryTag', 'stage2Replace', 'escalate'],
    additionalProperties: false,
  });
}

function buildPlanGrammar(lm, argsMap) {
  const valEnum = ['', 'Enter'].concat(Object.keys(argsMap || {}));
  return lm.Grammar.jsonSchema({
    type: 'object',
    properties: {
      status: { enum: ['act', 'done', 'escalate'] },
      op: { enum: ['click', 'set', 'key', 'none'] },
      target: { type: 'string' },
      val: { enum: valEnum },
    },
    required: ['status', 'op', 'target', 'val'],
    additionalProperties: false,
  });
}

function buildActGrammar(lm) {
  return lm.Grammar.jsonSchema({
    type: 'object',
    properties: {
      match: { type: 'boolean' },
    },
    required: ['match'],
    additionalProperties: false,
  });
}

function buildCriticGrammar(lm) {
  return lm.Grammar.jsonSchema({
    type: 'object',
    properties: {
      verdict: { enum: ['ok', 'retry'] },
      goalDone: { type: 'boolean' },
      code: { enum: ['ok', 'done', 'noop', 'wrong_ctrl'] },
    },
    required: ['verdict', 'goalDone', 'code'],
    additionalProperties: false,
  });
}

function buildMonoGrammar(lm, slotIds) {
  return lm.Grammar.jsonSchema({
    type: 'object',
    properties: {
      op: { enum: ['click', 'set', 'key', 'done'] },
      id: { enum: ['none'].concat(slotIds) },
      val: { type: 'string' },
    },
    required: ['op', 'id', 'val'],
    additionalProperties: false,
  });
}

// ── Inference & Live Clockwork Loop Runners ──────────────────────────────────

function wallNowMs() {
  return (globalThis.__host && globalThis.__host.wallMs) ? globalThis.__host.wallMs() : Date.now();
}

function runSliver(pair, prompt, grammar, maxNew) {
  const t0 = wallNowMs();
  const pids = pair.tokenizer.encode(prompt);
  const ids = pair.model.generate(pids, {
    maxNewTokens: maxNew || 36,
    grammar,
    sampling: { temperature: 0 },
  });
  const ms = wallNowMs() - t0;
  const text = pair.tokenizer.decode(ids);
  let parsed = null;
  try { parsed = JSON.parse(text); } catch (e) { parsed = null; }
  return { text, parsed, ms, tokens: ids.length, margin: pair.model.lastMargin, minMargin: pair.model.lastMinMargin };
}

function execAction(ctlFn, op, handle, arg) {
  if (op === 'click') return ctlFn('click', handle);
  if (op === 'set') return ctlFn('set', handle, arg || '');
  if (op === 'key') return ctlFn('key', handle, arg || 'Enter');
  return '@view =';
}

function extractCarryValue(appId, parsed) {
  if (appId === 'helm.calculator') {
    for (const it of parsed.items) {
      const m = /^Ans = (.+)$/.exec(it.name || '');
      if (m) return m[1];
    }
  } else if (appId === 'helm.colorpicker') {
    const m = /(#[0-9A-Fa-f]{6})/.exec(parsed.windowTitle || '');
    if (m) return m[1];
    for (const it of parsed.items) {
      if (it.role === 'text' && /^#[0-9A-Fa-f]{6}$/.test(it.name)) return it.name;
    }
  } else if (appId === 'helm.charmap') {
    for (const it of parsed.items) {
      if (it.role === 'text' && /^U\+[0-9A-F]{4,5}$/.test(it.name || '')) return it.name;
    }
    for (const it of parsed.items) {
      if (it.role === 'textbox' && it.name === 'Copy Buffer' && it.value) return it.value;
    }
  } else if (appId === 'helm.clock') {
    for (const it of parsed.items) {
      if (it.role === 'text' && /\d+ world cit/.test(it.name)) return it.name;
    }
  }
  return '';
}

function loadSliverStack(lm, baseDir, names) {
  const stack = {};
  for (const name of (names || ['router', 'plan', 'act', 'critic'])) {
    stack[name] = lm.loadReflex(baseDir + '/' + name);
  }
  return stack;
}

function formatSubgoalStr(op, target, val) {
  return op + ' "' + target + '"' + (val ? ' val=' + val : '');
}

function runAppClockwork(lm, stack, ctlFn, goal, opts) {
  const o = opts || {};
  const useCritic = o.useCritic !== false && !!stack.critic;
  const maxSteps = o.maxSteps || 9;
  const maxRetries = o.maxRetries != null ? o.maxRetries : 2;
  const carry = o.carry || '';
  const { argsMap, argsLine } = extractGoalArgs(goal, carry);
  const planG = buildPlanGrammar(lm, argsMap);
  const actG = buildActGrammar(lm);
  const criticG = useCritic ? buildCriticGrammar(lm) : null;

  const trace = [];
  const hist = [];
  let modelMs = 0;
  let sliverCalls = 0;
  let retries = 0;
  let faultUsed = false;

  for (let step = 0; step < maxSteps; step++) {
    const rawView = ctlFn('view');
    const parsed = parseAndExpandView(rawView);
    const stateSummary = buildStateSummary(parsed);

    const pRes = runSliver(stack.plan, formatPlanPrompt(goal, parsed.appId, argsMap, stateSummary, hist), planG, 36);
    modelMs += pRes.ms; sliverCalls++;
    trace.push({ step, gear: 'plan', ms: pRes.ms, margin: pRes.margin, out: pRes.parsed });
    if (!pRes.parsed || pRes.parsed.status === 'done' || pRes.parsed.status === 'escalate') {
      return {
        status: pRes.parsed ? pRes.parsed.status : 'error',
        steps: step, retries, modelMs, sliverCalls, trace,
        finalView: parsed, extracted: extractCarryValue(parsed.appId, parsed),
      };
    }

    const resolvedTarget = resolveArg(pRes.parsed.target, argsMap);
    const subgoalForAct = formatSubgoalStr(pRes.parsed.op, resolvedTarget, pRes.parsed.val);
    const subgoalForHist = formatSubgoalStr(pRes.parsed.op, pRes.parsed.target, pRes.parsed.val);
    const failedHandles = new Set();
    let retryCode = '';
    let stepOk = false;
    let goalDone = false;

    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      const curParsed = attempt === 0 ? parsed : parseAndExpandView(ctlFn('view'));
      const cands = filterActCandidates(curParsed.enabledControls, failedHandles, pRes.parsed.op, resolvedTarget);
      if (!cands.length) break;
      const scanRes = scanActCandidates(stack.act, actG, pRes.parsed.op, resolvedTarget, cands);
      modelMs += scanRes.ms; sliverCalls += scanRes.calls;
      if (!scanRes.ctrl) break;

      let ctrl = scanRes.ctrl;
      let op = pRes.parsed.op;
      let realArg = resolveArg(pRes.parsed.val, argsMap);
      let injected = false;
      if (o.injectFault && !faultUsed && attempt === 0) {
        const mod = o.injectFault(step, { op, handle: ctrl.handle, arg: realArg }, curParsed);
        if (mod) {
          op = mod.op;
          ctrl = curParsed.enabledControls.find(c => c.handle === mod.handle) || ctrl;
          realArg = mod.arg || '';
          faultUsed = true;
          injected = true;
        }
      }

      const rawDiff = execAction(ctlFn, op, ctrl.handle, realArg);
      const diffSum = summarizeDiff(rawDiff);
      const afterParsed = parseAndExpandView(ctlFn('view'));
      const afterState = buildStateSummary(afterParsed);
      const ctrlName = ctrl.name || (ctrl.role === 'textbox' ? 'Editor' : ctrl.role);
      const actDesc = op + ' "' + ctrlName + '"' + (realArg ? ' "' + realArg + '"' : '');
      trace.push({
        step, attempt, gear: 'act', ms: scanRes.ms, margin: scanRes.margin,
        score: scanRes.score, scanCalls: scanRes.calls,
        op, handle: ctrl.handle, ctrlName, arg: realArg, injected, diff: diffSum,
      });

      if (!useCritic) {
        hist.push((hist.length + 1) + ': ' + subgoalForHist + ' -> ok');
        stepOk = true;
        break;
      }

      const cRes = runSliver(stack.critic, formatCriticPrompt(goal, subgoalForAct, actDesc, diffSum, afterState), criticG, 24);
      modelMs += cRes.ms; sliverCalls++;
      trace.push({ step, attempt, gear: 'critic', ms: cRes.ms, margin: cRes.margin, out: cRes.parsed });

      if (cRes.parsed && cRes.parsed.verdict === 'retry' && attempt < maxRetries) {
        retries++;
        if (op === 'click' || diffSum.indexOf('=') >= 0) failedHandles.add(ctrl.handle);
        retryCode = cRes.parsed.code || 'noop';
        continue;
      }

      hist.push((hist.length + 1) + ': ' + subgoalForHist + ' -> ok');
      stepOk = true;
      break;
    }

    if (!stepOk) break;
  }

  const endParsed = parseAndExpandView(ctlFn('view'));
  return {
    status: 'max_steps', steps: maxSteps, retries, modelMs, sliverCalls, trace,
    finalView: endParsed, extracted: extractCarryValue(endParsed.appId, endParsed),
  };
}

function runMonoLoop(lm, monoPair, ctlFn, goal, opts) {
  const o = opts || {};
  const openLoop = !!o.openLoop;
  const maxSteps = o.maxSteps || 8;
  const carry = o.carry || '';
  const { argsMap, argsLine } = extractGoalArgs(goal, carry);
  const hist = [];
  const trace = [];
  let modelMs = 0;
  let sliverCalls = 0;

  const initParsed = parseAndExpandView(ctlFn('view'));
  const initSel = selectControls(initParsed, null, 32, null);

  for (let step = 0; step < maxSteps; step++) {
    const curParsed = openLoop ? initParsed : parseAndExpandView(ctlFn('view'));
    const sel = openLoop ? initSel : selectControls(curParsed, null, 32, null);
    const monoG = buildMonoGrammar(lm, sel.slotIds);
    const res = runSliver(monoPair, formatMonoPrompt(goal, curParsed.appId, argsLine, hist, sel.text), monoG, 24);
    modelMs += res.ms; sliverCalls++;
    trace.push({ step, gear: 'mono', ms: res.ms, margin: res.margin, out: res.parsed });
    if (!res.parsed || res.parsed.op === 'done' || res.parsed.id === 'none') {
      const endP = parseAndExpandView(ctlFn('view'));
      return { status: 'done', steps: step, modelMs, sliverCalls, trace, finalView: endP, extracted: extractCarryValue(endP.appId, endP) };
    }
    const idx = parseInt(res.parsed.id, 10);
    const ctrl = (idx >= 0 && idx < sel.controls.length) ? sel.controls[idx] : sel.controls[0];
    const realArg = resolveArg(res.parsed.val, argsMap);
    const rawDiff = execAction(ctlFn, res.parsed.op, ctrl.handle, realArg);
    const diffHead = summarizeDiff(rawDiff).split('\n')[0];
    const ctrlName = ctrl.name || (ctrl.role === 'textbox' ? 'Editor' : ctrl.role);
    hist.push((hist.length + 1) + ': ' + res.parsed.op + ' "' + ctrlName + '"' + (res.parsed.val ? ' ' + res.parsed.val : '') + (openLoop ? '' : ' | ' + diffHead));
  }
  const endP = parseAndExpandView(ctlFn('view'));
  return { status: 'max_steps', steps: maxSteps, modelMs, sliverCalls, trace, finalView: endP, extracted: extractCarryValue(endP.appId, endP) };
}

module.exports = {
  extractGoalArgs,
  templatizeVal,
  templatizeText,
  formatArgSlots,
  resolveArg,
  cleanControlLabel,
  formatActPairPrompt,
  filterActCandidates,
  scanActCandidates,
  parseAndExpandView,
  buildStateSummary,
  selectControls,
  summarizeDiff,
  formatSubgoalStr,
  formatRouterPrompt,
  formatPlanPrompt,
  formatCriticPrompt,
  formatMonoPrompt,
  buildRouterGrammar,
  buildPlanGrammar,
  buildActGrammar,
  buildCriticGrammar,
  buildMonoGrammar,
  runSliver,
  execAction,
  extractCarryValue,
  loadSliverStack,
  runAppClockwork,
  runMonoLoop,
};
