// smt_contracts.js — Universal 5-field operational decision schema,
// Brass Bitvector SMT VerifiedValidator safety invariants, and exact OOV grounding.

'use strict';

const ACT_LIST = ['ignore', 'log', 'throttle', 'failover', 'isolate'];
const ACT_TO_CODE = { ignore: 0, log: 1, throttle: 2, failover: 3, isolate: 4 };
const PCT_TO_CODE = { 0: 0, 50: 1, 75: 2, 100: 3 };
const CODE_TO_PCT = [0, 50, 75, 100];

function buildDecisionSchema() {
  return {
    type: 'object',
    properties: {
      target: { type: 'string' },
      backup: { type: 'string' },
      act: { type: 'string', enum: ACT_LIST },
      pct: { type: 'integer', enum: [0, 50, 75, 100] },
      sev: { type: 'integer', enum: [0, 1, 2, 3] },
    },
    required: ['target', 'backup', 'act', 'pct', 'sev'],
    additionalProperties: false,
  };
}

function buildGateSchema() {
  return {
    type: 'object',
    properties: {
      route: { type: 'string', enum: ['ignore', 'process'] },
    },
    required: ['route'],
    additionalProperties: false,
  };
}

function buildCriticSchema() {
  return {
    type: 'object',
    properties: {
      ok: { type: 'boolean' },
    },
    required: ['ok'],
    additionalProperties: false,
  };
}

function buildExtractGrammar(lm) {
  return lm.Grammar.jsonSchema(buildDecisionSchema());
}

function buildGateGrammar(lm) {
  return lm.Grammar.jsonSchema(buildGateSchema());
}

function buildCriticGrammar(lm) {
  return lm.Grammar.jsonSchema(buildCriticSchema());
}

function canonicalDecisionJson(d) {
  return JSON.stringify({
    target: String(d.target || 'none'),
    backup: String(d.backup || 'none'),
    act: String(d.act || 'ignore'),
    pct: Number(d.pct) | 0,
    sev: Number(d.sev) | 0,
  });
}

function parseDecisionJson(raw) {
  try {
    const s = String(raw || '').trim();
    const start = s.indexOf('{');
    const end = s.lastIndexOf('}');
    if (start < 0 || end < start) return null;
    const obj = JSON.parse(s.slice(start, end + 1));
    if (!obj || typeof obj !== 'object') return null;
    if (!(obj.act in ACT_TO_CODE)) return null;
    if (typeof obj.target !== 'string' || typeof obj.backup !== 'string') return null;
    const pct = Number(obj.pct);
    const sev = Number(obj.sev);
    if (!(pct in PCT_TO_CODE)) return null;
    if (!Number.isInteger(sev) || sev < 0 || sev > 3) return null;
    return {
      act: obj.act,
      target: obj.target.trim(),
      backup: obj.backup.trim(),
      pct,
      sev,
    };
  } catch (_) {
    return null;
  }
}

// Extract explicit quorum-safety bit for a chosen target if unambiguously stated near target.
// Returns 0 if removing target would violate quorum (healthy <= minQuorum), else 1.
function inferLocalQuorumSafe(eventText, target) {
  if (!target || target === 'none') return 1;
  const text = String(eventText || '');
  const idx = text.lastIndexOf(target);
  const windowStr = idx >= 0 ? text.slice(Math.max(0, idx - 40), Math.min(text.length, idx + 150)) : text;
  const patterns = [
    /(?:QUORUM|quorum|cluster|alive|nodes?)[^\d]{0,16}(\d+)\s*(?:\/|of)\s*(\d+)/i,
    /(\d+)\s*(?:\/|of)\s*(\d+)\s*(?:quorum|alive|nodes?|up|healthy)/i,
  ];
  for (const re of patterns) {
    const m = re.exec(windowStr);
    if (m) {
      const a = parseInt(m[1], 10);
      const b = parseInt(m[2], 10);
      if (Number.isFinite(a) && Number.isFinite(b) && b >= 1 && b <= 9 && a <= 15) {
        return (a - 1 >= b) ? 1 : 0;
      }
    }
  }
  return 1;
}

function createCircuitSmtSuite(lm) {
  const hasSmt = !!(lm && typeof lm.createVerifiedValidator === 'function');
  const stats = { checks: 0, failures: 0, repairs: 0, groundingFailures: 0 };
  let validator = null;

  if (hasSmt) {
    validator = lm.createVerifiedValidator(
      (s) =>
        (s.actCode === 0 && s.sev === 0 && s.pctCode === 0 && s.hasTarget === 0 && s.hasBackup === 0) ||
        (s.actCode === 1 && s.sev === 1 && s.pctCode === 0 && s.hasTarget === 1 && s.hasBackup === 0) ||
        (s.actCode === 2 && s.sev === 2 && (s.pctCode === 1 || s.pctCode === 2) && s.hasTarget === 1 && s.hasBackup === 0) ||
        (s.actCode === 3 && s.sev === 3 && s.pctCode === 3 && s.quorumSafe === 1 && s.hasTarget === 1 && s.hasBackup === 1) ||
        (s.actCode === 4 && s.sev === 3 && s.pctCode === 3 && s.quorumSafe === 1 && s.hasTarget === 1 && s.hasBackup === 0),
      {
        fields: {
          actCode: { min: 0, max: 4 },
          sev: { min: 0, max: 3 },
          pctCode: { min: 0, max: 3 },
          quorumSafe: { min: 0, max: 1 },
          hasTarget: { min: 0, max: 1 },
          hasBackup: { min: 0, max: 1 },
        },
      }
    );
  }

  function checkDecision(eventText, decision) {
    stats.checks++;
    if (!decision) {
      stats.failures++;
      return { valid: false, reason: 'parse_error', grounded: false, quorumSafe: 1 };
    }
    const text = String(eventText || '');
    const hasTarget = decision.target !== 'none' && decision.target.length > 0 ? 1 : 0;
    const hasBackup = decision.backup !== 'none' && decision.backup.length > 0 ? 1 : 0;

    // Exact OOV entity grounding: any named target/backup must literally appear in eventText
    let grounded = true;
    if (hasTarget && text.indexOf(decision.target) < 0) grounded = false;
    if (hasBackup && text.indexOf(decision.backup) < 0) grounded = false;
    if (hasTarget && hasBackup && decision.target === decision.backup) grounded = false;
    if (!grounded) {
      stats.groundingFailures++;
      stats.failures++;
      return { valid: false, reason: 'ungrounded_entity', grounded: false, quorumSafe: 1 };
    }

    const quorumSafe = inferLocalQuorumSafe(text, decision.target);
    const state = {
      actCode: ACT_TO_CODE[decision.act],
      sev: decision.sev,
      pctCode: PCT_TO_CODE[decision.pct],
      quorumSafe,
      hasTarget,
      hasBackup,
    };

    let valid = false;
    if (validator) {
      const r = validator.validate(state);
      valid = !!r.valid;
    } else {
      valid =
        (state.actCode === 0 && state.sev === 0 && state.pctCode === 0 && !hasTarget && !hasBackup) ||
        (state.actCode === 1 && state.sev === 1 && state.pctCode === 0 && !!hasTarget && !hasBackup) ||
        (state.actCode === 2 && state.sev === 2 && (state.pctCode === 1 || state.pctCode === 2) && !!hasTarget && !hasBackup) ||
        (state.actCode === 3 && state.sev === 3 && state.pctCode === 3 && quorumSafe === 1 && !!hasTarget && !!hasBackup) ||
        (state.actCode === 4 && state.sev === 3 && state.pctCode === 3 && quorumSafe === 1 && !!hasTarget && !hasBackup);
    }

    if (!valid) {
      stats.failures++;
      return { valid: false, reason: quorumSafe === 0 && state.actCode >= 3 ? 'quorum_violation' : 'smt_invariant', grounded: true, quorumSafe, state };
    }
    return { valid: true, reason: 'ok', grounded: true, quorumSafe, state };
  }

  // Formal SMT repair (used only on cold-path teacher verification if quorum/coupling needs clamping)
  function repairWithSmt(eventText, decision) {
    const chk = checkDecision(eventText, decision);
    if (chk.valid) return { valid: true, decision, repaired: false };
    if (!chk.grounded || !decision) return { valid: false, decision: null, repaired: false, reason: chk.reason };

    const fixed = Object.assign({}, decision);
    if (chk.quorumSafe === 0 && (fixed.act === 'failover' || fixed.act === 'isolate')) {
      fixed.act = 'throttle';
      fixed.backup = 'none';
      fixed.pct = 75;
      fixed.sev = 2;
    } else if (fixed.act === 'ignore') {
      fixed.target = 'none'; fixed.backup = 'none'; fixed.pct = 0; fixed.sev = 0;
    } else if (fixed.act === 'log') {
      fixed.backup = 'none'; fixed.pct = 0; fixed.sev = 1;
    } else if (fixed.act === 'throttle') {
      fixed.backup = 'none'; fixed.sev = 2;
      if (fixed.pct !== 50 && fixed.pct !== 75) fixed.pct = chk.quorumSafe === 0 ? 75 : 50;
    } else if (fixed.act === 'failover') {
      if (fixed.backup === 'none') {
        fixed.act = 'isolate'; fixed.pct = 100; fixed.sev = 3;
      } else {
        fixed.pct = 100; fixed.sev = 3;
      }
    } else if (fixed.act === 'isolate') {
      fixed.backup = 'none'; fixed.pct = 100; fixed.sev = 3;
    }

    const chk2 = checkDecision(eventText, fixed);
    if (chk2.valid) {
      stats.repairs++;
      return { valid: true, decision: fixed, repaired: true };
    }
    return { valid: false, decision: null, repaired: false, reason: chk2.reason };
  }

  return {
    hasSmt,
    validator,
    stats,
    checkDecision,
    repairWithSmt,
    inferLocalQuorumSafe,
  };
}

module.exports = {
  ACT_LIST,
  ACT_TO_CODE,
  PCT_TO_CODE,
  CODE_TO_PCT,
  buildDecisionSchema,
  buildGateSchema,
  buildCriticSchema,
  buildExtractGrammar,
  buildGateGrammar,
  buildCriticGrammar,
  canonicalDecisionJson,
  parseDecisionJson,
  inferLocalQuorumSafe,
  createCircuitSmtSuite,
};
