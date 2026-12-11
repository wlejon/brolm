// prompts.js — Canonical compact prompt formatters for the 3-sliver self-compiling circuit.

'use strict';

// BPE space-alignment pre-tokenizer: ensures every word after =, \n, (, [ has a
// leading space so Qwen4 BPE uses one consistent merge tree across all delimiters,
// giving 100% bit-exact contiguous token identity for 248K dynamic pointer-copy!
function bpeSpaceAlign(eventText) {
  return ' ' + String(eventText || '').trim().replace(/([=\n(\[])(?=[A-Za-z0-9])/g, '$1 ');
}

function formatSpacedDecisionJson(d) {
  return JSON.stringify({
    target: ' ' + String(d.target || 'none').trim(),
    backup: ' ' + String(d.backup || 'none').trim(),
    act: String(d.act || 'ignore'),
    pct: Number(d.pct) | 0,
    sev: Number(d.sev) | 0,
  });
}

function formatGatePrompt(eventText) {
  return `TASK: triage\nEVENT:\n${String(eventText || '').trim()}\nGATE:\n`;
}

function formatExtractPrompt(eventText) {
  return `TASK: extract\nEVENT:\n${bpeSpaceAlign(eventText)}\nJSON:\n`;
}

function formatCriticPrompt(eventText, decisionJson) {
  let d = null;
  try { d = JSON.parse(decisionJson); } catch (_) {}
  const summary = d
    ? `ACT=${d.act} PCT=${d.pct} SEV=${d.sev} HAS_BACKUP=${d.backup && d.backup !== 'none' ? 'yes' : 'no'} TARGET=${d.target}`
    : String(decisionJson || '').trim();
  return `TASK: verify\nEVENT:\n${String(eventText || '').trim()}\nPROPOSED: ${summary}\nCRITIC:\n`;
}

module.exports = {
  bpeSpaceAlign,
  formatSpacedDecisionJson,
  formatGatePrompt,
  formatExtractPrompt,
  formatCriticPrompt,
};
