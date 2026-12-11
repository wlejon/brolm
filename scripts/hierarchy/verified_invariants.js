// Brass Neuro-Symbolic SMT Invariant Gate (Wave 5).
// Uses `bro.lm.createVerifiedValidator` (in-process bitvector SMT solver) to formally deduce
// multi-window branch decisions (`eq`, `gte`, `roster`) and verify L3 `finish` post-conditions
// (WCAG >= 4.5:1, math audit consistency, roster policy homeostasis).
// Falls back cleanly to identical pure boolean logic when invoked from offline Node corpus tools.

'use strict';

function parseRatioTenths(s) {
  const n = parseFloat(String(s || '').trim());
  if (!Number.isFinite(n)) return null;
  return Math.max(10, Math.min(210, Math.round(n * 10)));
}

function parseIntClamped(s) {
  const m = /^-?\d+$/.exec(String(s || '').trim());
  if (!m) return null;
  const n = parseInt(m[0], 10);
  if (!Number.isFinite(n) || n < 0 || n > 4095) return null;
  return n;
}

function latestClockItems(reports) {
  for (let i = reports.length - 1; i >= 0; i--) {
    const r = reports[i];
    if (r && r.obs && Array.isArray(r.obs.items) && r.obs.items.length) {
      return r.obs.items;
    }
  }
  return [];
}

function listHasCity(items, city) {
  const low = String(city || '').trim().toLowerCase();
  if (!low) return false;
  for (const x of items) {
    const nx = String(x || '').trim().toLowerCase();
    if (!nx) continue;
    if (nx === low || nx.indexOf(low + ',') === 0 || (nx.length >= 4 && low.indexOf(nx) === 0)) return true;
  }
  return false;
}

function clockHasRequired(reps, req) {
  const latest = latestClockItems(reps);
  if (listHasCity(latest, req)) return 1;
  let seen = false;
  const rLow = String(req || '').trim().toLowerCase();
  for (const r of reps) {
    if (!r || r.app !== 'clock') continue;
    const t = String(r.task || '').trim().toLowerCase();
    if (rLow && t.indexOf('remove ' + rLow) === 0) seen = false;
    if (r.obs && Array.isArray(r.obs.items) && listHasCity(r.obs.items, req)) seen = true;
  }
  return seen ? 1 : 0;
}

function rosterVerdictTag(planCode) {
  if (planCode === 0) return 'ROSTER_PASS';
  if (planCode === 1) return 'ROSTER_FAIL (missing_req)';
  if (planCode === 2) return 'ROSTER_FAIL (retire_present)';
  return 'ROSTER_FAIL (both)';
}

function createInvariantSuite(lm) {
  const hasSmt = !!(lm && typeof lm.createVerifiedValidator === 'function');
  const stats = { smtAvailable: hasSmt, smtChecks: 0, smtBlocks: 0, smtRepairs: 0 };

  let mathValidator = null;
  let wcagValidator = null;
  let rosterPlanValidator = null;
  let rosterPostValidator = null;

  if (hasSmt) {
    mathValidator = lm.createVerifiedValidator(
      (s) => (s.claimed === s.actual
        ? (s.needsRepair === 0 && s.finalTotal === s.actual)
        : (s.needsRepair === 1 && s.finalTotal === s.actual)),
      {
        fields: {
          claimed: { min: 0, max: 4095 },
          actual: { min: 0, max: 4095 },
          needsRepair: { min: 0, max: 1 },
          finalTotal: { min: 0, max: 4095 },
        },
      }
    );

    wcagValidator = lm.createVerifiedValidator(
      (s) => s.winningTenths >= 45 &&
        (s.primaryTenths >= 45
          ? (s.useFallback === 0 && s.winningTenths === s.primaryTenths)
          : (s.useFallback === 1 && s.winningTenths === s.fallbackTenths)),
      {
        fields: {
          primaryTenths: { min: 10, max: 210 },
          fallbackTenths: { min: 10, max: 210 },
          useFallback: { min: 0, max: 1 },
          winningTenths: { min: 10, max: 210 },
        },
      }
    );

    rosterPlanValidator = lm.createVerifiedValidator(
      (s) => (s.hasRequired === 1 && s.hasRetired === 0 && s.planCode === 0) ||
        (s.hasRequired === 0 && s.hasRetired === 0 && s.planCode === 1) ||
        (s.hasRequired === 1 && s.hasRetired === 1 && s.planCode === 2) ||
        (s.hasRequired === 0 && s.hasRetired === 1 && s.planCode === 3),
      {
        fields: {
          hasRequired: { min: 0, max: 1 },
          hasRetired: { min: 0, max: 1 },
          planCode: { min: 0, max: 3 },
        },
      }
    );

    rosterPostValidator = lm.createVerifiedValidator(
      (s) => s.hasRequired === 1 && s.hasRetired === 0,
      {
        fields: {
          hasRequired: { min: 0, max: 1 },
          hasRetired: { min: 0, max: 1 },
        },
      }
    );
  }

  function verifyPredicate(turnIdx, opName, lhs, rhs, reports) {
    const op = String(opName || '').trim().toLowerCase();
    const a = String(lhs || '').trim();
    const b = String(rhs || '').trim();

    if (op === 'eq') {
      const ia = parseIntClamped(a);
      const ib = parseIntClamped(b);
      let ok = (a === b);
      if (mathValidator && ia !== null && ib !== null) {
        const v = mathValidator.validate({ claimed: ia, actual: ib, needsRepair: 0, finalTotal: ia });
        stats.smtChecks++;
        ok = !!v.valid;
      }
      return { ok, line: 'T' + turnIdx + ' [verify] eq "' + a + '" == "' + b + '" => ' + (ok ? 'EQ_PASS' : 'EQ_FAIL') };
    }

    if (op === 'gte') {
      const na = parseFloat(a);
      const nb = parseFloat(b);
      let ok = Number.isFinite(na) && Number.isFinite(nb) && na >= nb;
      const ta = parseRatioTenths(a);
      const tb = parseRatioTenths(b);
      if (wcagValidator && ta !== null && tb === 45) {
        const dom = wcagValidator.validDomainForField({ primaryTenths: ta, fallbackTenths: 70 }, 'useFallback');
        stats.smtChecks++;
        if (dom && dom.feasible) ok = (dom.min === 0 && dom.max === 0);
      }
      return { ok, line: 'T' + turnIdx + ' [verify] gte "' + a + '" >= "' + b + '" => ' + (ok ? 'GTE_PASS' : 'GTE_FAIL') };
    }

    if (op === 'roster') {
      const items = latestClockItems(reports || []);
      const hasRequired = listHasCity(items, a) ? 1 : 0;
      const hasRetired = listHasCity(items, b) ? 1 : 0;
      let planCode = (hasRequired && !hasRetired) ? 0
        : (!hasRequired && !hasRetired) ? 1
        : (hasRequired && hasRetired) ? 2 : 3;
      if (rosterPlanValidator) {
        const dom = rosterPlanValidator.validDomainForField({ hasRequired, hasRetired }, 'planCode');
        stats.smtChecks++;
        if (dom && dom.feasible && dom.min === dom.max && dom.min !== null) planCode = dom.min;
      }
      const ok = (planCode === 0);
      return {
        ok,
        planCode,
        line: 'T' + turnIdx + ' [verify] roster req="' + a + '" ret="' + b + '" => ' + rosterVerdictTag(planCode),
      };
    }

    return { ok: false, line: 'T' + turnIdx + ' [verify] ' + op + ' "' + a + '" "' + b + '" => FAIL' };
  }

  function checkFinishInvariant(turnIdx, metaGoal, candidateOut, reports) {
    const reps = reports || [];
    const out = candidateOut || {};

    // 1. Roster Homeostasis Post-Condition Guard
    const polRep = reps.find(r => r && r.app === 'texteditor' && r.obs &&
      String(r.obs.primary || '').indexOf('Hub Policy: Require ') === 0);
    if (polRep) {
      const m = /^Hub Policy: Require ([^|]+)\|\s*Retire\s+(.+)$/.exec(String(polRep.obs.primary || '').trim());
      const items = latestClockItems(reps);
      if (m && items.length > 0) {
        const req = m[1].trim();
        const ret = m[2].trim();
        const hasRequired = clockHasRequired(reps, req);
        const hasRetired = listHasCity(items, ret) ? 1 : 0;
        let valid = (hasRequired === 1 && hasRetired === 0);
        if (rosterPostValidator) {
          const chk = rosterPostValidator.validate({ hasRequired, hasRetired });
          stats.smtChecks++;
          valid = !!chk.valid;
        }
        if (!valid) {
          const planCode = (!hasRequired && !hasRetired) ? 1 : (hasRequired && hasRetired) ? 2 : 3;
          stats.smtBlocks++;
          return {
            allowFinish: false,
            feedbackLine: 'T' + turnIdx + ' [verify] roster req="' + req + '" ret="' + ret + '" => ' + rosterVerdictTag(planCode),
          };
        }
        const didMutate = reps.some(r => r && r.app === 'clock' && String(r.task || '') !== 'Inspect world cities');
        const expectedRosterOutcome = didMutate ? 'repaired' : 'verified_clean';
        if (out.outcome !== expectedRosterOutcome) {
          stats.smtRepairs++;
          return { allowFinish: true, repairedOutcome: expectedRosterOutcome };
        }
      }
    }

    // 2. WCAG 4.5:1 Contrast Post-Condition & Outcome Guard
    const cpChecks = reps.filter(r => r && r.app === 'colorpicker' && String(r.task || '').indexOf('Check contrast of ') === 0);
    if (cpChecks.length > 0 && wcagValidator) {
      const pT = parseRatioTenths(cpChecks[0].obs && cpChecks[0].obs.primary);
      const fT = cpChecks.length > 1 ? parseRatioTenths(cpChecks[1].obs && cpChecks[1].obs.primary) : 70;
      if (pT !== null && fT !== null) {
        const wantUseFb = (out.outcome === 'fallback_applied') ? 1 : 0;
        const winT = (cpChecks.length > 1) ? fT : pT;
        const v = wcagValidator.validate({
          primaryTenths: pT, fallbackTenths: fT, useFallback: wantUseFb, winningTenths: winT,
        });
        stats.smtChecks++;
        if (!v.valid) {
          const rep = wcagValidator.repair({
            primaryTenths: pT, fallbackTenths: fT, useFallback: wantUseFb, winningTenths: winT,
          });
          stats.smtChecks++;
          if (rep && rep.valid && rep.repaired) {
            const expectedOutcome = rep.repaired.useFallback === 1 ? 'fallback_applied' : 'verified_clean';
            const edWritten = reps.some(r => r && r.app === 'texteditor' && String(r.obs && r.obs.primary || '').indexOf('Theme: ') === 0);
            if (edWritten && winT >= 45 && out.outcome !== expectedOutcome) {
              stats.smtRepairs++;
              return { allowFinish: true, repairedOutcome: expectedOutcome };
            }
          }
          if (winT < 45) {
            stats.smtBlocks++;
            return {
              allowFinish: false,
              feedbackLine: 'T' + turnIdx + ' [verify] gte "' + (cpChecks[0].obs.primary || '0:1') + '" >= "4.5" => GTE_FAIL',
            };
          }
        }
      }
    }

    // 3. Math Audit Post-Condition Guard
    const specRep = reps.find(r => r && r.app === 'texteditor' && r.obs &&
      String(r.obs.primary || '').indexOf('Spec: ') === 0);
    const calcRep = reps.find(r => r && r.app === 'calculator' && r.obs && r.obs.primary);
    if (specRep && calcRep && mathValidator) {
      const mClaim = /=>\s*Total:\s*(\d+)/.exec(String(specRep.obs.primary || ''));
      const claimed = mClaim ? parseIntClamped(mClaim[1]) : null;
      const actual = parseIntClamped(calcRep.obs.primary);
      if (claimed !== null && actual !== null) {
        const lastEd = reps.slice().reverse().find(r => r && r.app === 'texteditor' && r.obs && r.obs.primary);
        const mFin = lastEd ? /=>\s*Total:\s*(\d+)/.exec(String(lastEd.obs.primary || '')) : null;
        const finalTotal = mFin ? parseIntClamped(mFin[1]) : claimed;
        const needsRepair = (out.outcome === 'repaired') ? 1 : 0;
        const v = mathValidator.validate({ claimed, actual, needsRepair, finalTotal: finalTotal !== null ? finalTotal : claimed });
        stats.smtChecks++;
        if (!v.valid) {
          if (finalTotal !== actual) {
            stats.smtBlocks++;
            return {
              allowFinish: false,
              feedbackLine: 'T' + turnIdx + ' [verify] eq "' + claimed + '" == "' + actual + '" => EQ_FAIL',
            };
          }
          const expectedOutcome = (claimed !== actual) ? 'repaired' : 'verified_clean';
          if (out.outcome !== expectedOutcome) {
            stats.smtRepairs++;
            return { allowFinish: true, repairedOutcome: expectedOutcome };
          }
        }
      }
    }

    return { allowFinish: true };
  }

  return {
    stats,
    verifyPredicate,
    checkFinishInvariant,
  };
}

module.exports = {
  createInvariantSuite,
  rosterVerdictTag,
};
