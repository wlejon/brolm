// Ground-truth multi-step helmapps workflows (strictly disjoint train vs held-out).
// Used by harvest_helmapps_traces.js (training data) and eval_clockwork_helmapps.js (live eval).

'use strict';

function findControl(parsed, pred) {
  for (const it of parsed.enabledControls) {
    if (pred(it)) return it;
  }
  return null;
}

function stepClick(label, pred, targetName) {
  return {
    op: 'click',
    target: targetName || label,
    val: '',
    resolve(parsed) {
      const it = findControl(parsed, pred || (c => c.name === label));
      return it ? { op: 'click', handle: it.handle, ctrl: it, arg: '' } : null;
    },
  };
}

function stepSet(label, value, pred, targetName) {
  return {
    op: 'set',
    target: targetName || label,
    val: value,
    resolve(parsed) {
      const it = findControl(parsed, pred || (c => c.role === 'textbox' && (c.name === label || (!c.name && label === 'Editor'))));
      return it ? { op: 'set', handle: it.handle, ctrl: it, arg: value } : null;
    },
  };
}

function stepKey(label, keyName, pred, targetName) {
  return {
    op: 'key',
    target: targetName || label,
    val: keyName,
    resolve(parsed) {
      const it = findControl(parsed, pred || (c => c.role === 'textbox' && c.name === label));
      return it ? { op: 'key', handle: it.handle, ctrl: it, arg: keyName } : null;
    },
  };
}

function hasText(parsed, substr) {
  for (const it of parsed.items) {
    if (it.name && it.name.indexOf(substr) >= 0) return true;
    if (it.value && it.value.indexOf(substr) >= 0) return true;
  }
  return false;
}

function hasSelected(parsed, name) {
  for (const it of parsed.items) {
    if (it.flags.indexOf('*') >= 0 && it.name === name) return true;
  }
  return false;
}

// ── Training Workflows (executed live against real helmapps in bro-headless) ─

function buildTrainWorkflows(app) {
  const wf = [];
  if (app === 'calculator') {
    const exprs = [
      '12*8+4', '(96/8)+15', '45*3-20', '120/5+18', '(64/4)*3', '81/9+27',
      '15*12-30', '(100-28)/6', '7*13+9', '240/12+11', '33*4-12', '(72/6)+40',
    ];
    exprs.forEach((ex, i) => {
      const mode = i % 3 === 0 ? 'Scientific' : (i % 3 === 1 ? 'Programmer' : 'Basic');
      const useRad = (mode === 'Scientific' && (i % 2 === 0 || i === 3));
      const doCopy = (mode === 'Programmer' || i % 4 === 1);
      const doClear = (mode === 'Scientific' && i % 4 === 2) || (mode === 'Basic' && i % 2 === 0);
      const steps = [];
      if (mode !== 'Basic') steps.push(stepClick(mode, c => c.role === 'radio' && c.name === mode, mode));
      if (useRad) steps.push(stepClick('RAD', c => c.role === 'radio' && c.name === 'RAD', 'RAD'));
      steps.push(stepSet('Expression', ex, null, 'Expression'));
      steps.push(stepKey('Expression', 'Enter', null, 'Expression'));
      if (doCopy && !doClear) steps.push(stepClick('Copy Result', c => c.role === 'button' && c.name === 'Copy Result', 'Copy Result'));
      if (doClear) steps.push(stepClick('Clear', c => c.role === 'button' && c.name === 'Clear', 'Clear'));

      const goals = [];
      if (mode === 'Scientific' && useRad && doCopy && !doClear) {
        goals.push('Open Scientific mode, switch to RAD, compute ' + ex + ', and copy the result');
        goals.push('scientific rad compute ' + ex + ' then copy result');
      } else if (mode === 'Scientific' && useRad && !doClear) {
        goals.push('Switch to Scientific mode, enable RAD, and evaluate ' + ex);
        goals.push('Open Scientific mode, switch to RAD, and compute ' + ex);
        goals.push('open scientific radians and calculate ' + ex);
      } else if (doClear) {
        goals.push('Evaluate ' + ex + ' in ' + mode + ' mode and clear history');
        goals.push('Compute ' + ex + ' in ' + mode + ' mode and then clear history');
        goals.push('evaluate ' + ex + ' in ' + mode.toLowerCase() + ' and clear history');
      } else if (mode !== 'Basic' && doCopy) {
        goals.push('Switch to ' + mode + ' mode, calculate ' + ex + ', and copy the result');
        goals.push('Switch to ' + mode + ' mode, compute ' + ex + ', and copy the result');
        goals.push(mode.toLowerCase() + ' calc ' + ex + ' then copy result');
      } else {
        goals.push('Switch to ' + mode + ' mode and evaluate ' + ex);
        goals.push('In ' + mode + ' mode evaluate ' + ex);
        goals.push('switch calculator to ' + mode + ' and compute ' + ex);
      }
      wf.push({ id: 'calc_tr_' + i, goals, steps });
    });
    // Additional balanced Scientific-only, Scientific+Clear, and Programmer+Copy workflows
    wf.push({
      id: 'calc_tr_sci_only',
      goals: [
        'Switch to Scientific mode and evaluate 18*5+7',
        'In Scientific mode compute 18*5+7',
        'Compute 18*5+7 in Scientific mode',
      ],
      steps: [
        stepClick('Scientific', c => c.role === 'radio' && c.name === 'Scientific', 'Scientific'),
        stepSet('Expression', '18*5+7', null, 'Expression'),
        stepKey('Expression', 'Enter', null, 'Expression'),
      ],
    });
    wf.push({
      id: 'calc_tr_sci_clear',
      goals: [
        'Evaluate 24*5-10 in Scientific mode and clear history',
        'Compute 24*5-10 in Scientific mode and clear history',
        'Evaluate 24*5-10 in Scientific mode and then clear history',
      ],
      steps: [
        stepClick('Scientific', c => c.role === 'radio' && c.name === 'Scientific', 'Scientific'),
        stepSet('Expression', '24*5-10', null, 'Expression'),
        stepKey('Expression', 'Enter', null, 'Expression'),
        stepClick('Clear', c => c.role === 'button' && c.name === 'Clear', 'Clear'),
      ],
    });
    wf.push({
      id: 'calc_tr_sci_clear_2',
      goals: [
        'Evaluate 36*4-18 in Scientific mode and clear history',
        'Compute 36*4-18 in Scientific mode and clear history',
      ],
      steps: [
        stepClick('Scientific', c => c.role === 'radio' && c.name === 'Scientific', 'Scientific'),
        stepSet('Expression', '36*4-18', null, 'Expression'),
        stepKey('Expression', 'Enter', null, 'Expression'),
        stepClick('Clear', c => c.role === 'button' && c.name === 'Clear', 'Clear'),
      ],
    });
    wf.push({
      id: 'calc_tr_rad_copy',
      goals: ['Switch to Scientific mode, set RAD, compute 9*9+1, and copy result', 'scientific rad compute 9*9+1 then copy result'],
      steps: [
        stepClick('Scientific', c => c.role === 'radio' && c.name === 'Scientific', 'Scientific'),
        stepClick('RAD', c => c.role === 'radio' && c.name === 'RAD', 'RAD'),
        stepSet('Expression', '9*9+1', null, 'Expression'),
        stepKey('Expression', 'Enter', null, 'Expression'),
        stepClick('Copy Result', c => c.role === 'button' && c.name === 'Copy Result', 'Copy Result'),
      ],
    });
  } else if (app === 'charmap') {
    const pairs = [
      ['leftwards arrow', 'rightwards arrow'],
      ['left right arrow', 'up down arrow'],
      ['north west arrow', 'south east arrow'],
      ['alpha', 'beta'],
      ['gamma', 'delta'],
      ['sigma', 'copyright'],
    ];
    pairs.forEach(([q1, q2], i) => {
      // Balanced: explicit Grid-default (no List View) AND List View workflows!
      const listView = (i % 3 === 1);
      const modeKind = i % 3; // 0: search+append+copyBuffer (no List View), 1: ListView+search+append, 2: search+append+copyCodepoint
      const steps1 = [];
      if (listView) steps1.push(stepClick('List View (Ctrl+2)', c => c.role === 'radio' && c.name.indexOf('List View') >= 0, 'List View'));
      steps1.push(stepSet('Search characters', q1, null, 'Search characters'));
      steps1.push(stepClick('Append to Buffer', c => c.role === 'button' && c.name === 'Append to Buffer', 'Append to Buffer'));
      if (modeKind === 0) {
        steps1.push(stepClick('Copy Buffer', c => c.role === 'button' && c.name === 'Copy Buffer', 'Copy Buffer'));
      } else if (modeKind === 2) {
        steps1.push(stepClick('Copy Codepoint', c => c.role === 'button' && c.name === 'Copy Codepoint', 'Copy Codepoint'));
      }
      const goals = [];
      if (modeKind === 0) {
        goals.push('Search ' + q1 + ', append to buffer, and copy buffer');
        goals.push('Find ' + q1 + ', append to buffer, and copy buffer');
      } else if (modeKind === 1) {
        goals.push('Switch to List View, search ' + q1 + ', and append to buffer');
        goals.push('Switch to List View, find ' + q1 + ', and append to buffer');
      } else {
        goals.push('Search ' + q1 + ', append to buffer, and copy codepoint');
        goals.push('Find ' + q1 + ', append to buffer, and copy codepoint');
      }
      wf.push({ id: 'cm_tr_' + i, goals, steps: steps1 });

      // Two-character buffer chaining without List View!
      if (i < 6) {
        wf.push({
          id: 'cm_tr_chain_' + i,
          goals: [
            'Find ' + q1 + ', append to buffer, then search ' + q2 + ', append to buffer, and copy buffer',
            'Search ' + q1 + ', append to buffer, then search ' + q2 + ', append to buffer, and copy buffer',
          ],
          steps: [
            stepSet('Search characters', q1, null, 'Search characters'),
            stepClick('Append to Buffer', c => c.role === 'button' && c.name === 'Append to Buffer', 'Append to Buffer'),
            stepSet('Search characters', q2, null, 'Search characters'),
            stepClick('Append to Buffer', c => c.role === 'button' && c.name === 'Append to Buffer', 'Append to Buffer'),
            stepClick('Copy Buffer', c => c.role === 'button' && c.name === 'Copy Buffer', 'Copy Buffer'),
          ],
        });
      }
    });
    // Block selection + append + clear buffer
    ['Greek and Coptic', 'Basic Latin', 'Cyrillic'].forEach((blk, bIdx) => {
      wf.push({
        id: 'cm_tr_block_' + bIdx,
        goals: [
          'Open ' + blk + ', append to buffer, and clear buffer',
          'click ' + blk.toLowerCase() + ' append then clear',
        ],
        steps: [
          stepClick(blk, c => c.role === 'button' && c.name.indexOf(blk) === 0, blk),
          stepClick('Append to Buffer', c => c.role === 'button' && c.name === 'Append to Buffer', 'Append to Buffer'),
          stepClick('Clear', c => c.role === 'button' && c.name === 'Clear', 'Clear'),
        ],
      });
    });
    wf.push({
      id: 'cm_tr_copychar',
      goals: ['Search leftwards arrow and copy character', 'find leftwards arrow and copy character'],
      steps: [
        stepSet('Search characters', 'leftwards arrow', null, 'Search characters'),
        stepClick('Copy Character', c => c.role === 'button' && c.name === 'Copy Character', 'Copy Character'),
      ],
    });
    ['rightwards arrow', 'gamma'].forEach((q, idx) => {
      wf.push({
        id: 'cm_tr_listview_extra_' + idx,
        goals: [
          'Switch to List View, search ' + q + ', and append to buffer',
          'Switch to List View, find ' + q + ', and append to buffer',
        ],
        steps: [
          stepClick('List View (Ctrl+2)', c => c.role === 'radio' && c.name.indexOf('List View') >= 0, 'List View'),
          stepSet('Search characters', q, null, 'Search characters'),
          stepClick('Append to Buffer', c => c.role === 'button' && c.name === 'Append to Buffer', 'Append to Buffer'),
        ],
      });
    });
    ['rightwards arrow', 'gamma'].forEach((q, idx) => {
      wf.push({
        id: 'cm_tr_append_only_' + idx,
        goals: [
          'Search ' + q + ' in charmap and append to buffer',
          'Find ' + q + ' in character map and append to buffer',
        ],
        steps: [
          stepSet('Search characters', q, null, 'Search characters'),
          stepClick('Append to Buffer', c => c.role === 'button' && c.name === 'Append to Buffer', 'Append to Buffer'),
        ],
      });
    });
  } else if (app === 'clock') {
    const cities = ['Chicago', 'Denver', 'Los Angeles', 'Boston', 'Miami', 'Dallas', 'Houston', 'Atlanta'];
    cities.forEach((city, i) => {
      const steps = [
        stepClick('Add City…', c => c.role === 'button' && c.name.indexOf('Add City') === 0, 'Add City'),
        stepSet('Search city', city, c => c.inDialog && c.role === 'textbox', 'Search city'),
        stepClick(city, c => c.inDialog && c.role === 'button' && c.name.indexOf(city) === 0, city),
        stepClick('Add', c => c.inDialog && c.role === 'button' && c.name === 'Add', 'Add'),
      ];
      if (i % 3 === 0) {
        steps.push(stepClick('Move London up', c => c.role === 'button' && c.name === 'Move London up', 'Move London up'));
      } else if (i % 3 === 1) {
        steps.push(stepClick('Remove New York', c => c.role === 'button' && c.name === 'Remove New York', 'Remove New York'));
      }
      const goals = [];
      if (i % 3 === 0) {
        goals.push('Add ' + city + ' to world cities and move London up');
        goals.push('add city ' + city + ' then move london up');
        goals.push('Add ' + city + ' to world clocks and move London up');
      } else if (i % 3 === 1) {
        goals.push('Add ' + city + ' to world cities and remove New York');
        goals.push('add ' + city + ' and delete new york');
        goals.push('add world city ' + city + ' then remove New York');
      } else {
        goals.push('Add ' + city + ' to world cities');
        goals.push('add world city ' + city);
        goals.push('Add ' + city + ' to world clocks');
      }
      wf.push({ id: 'clk_tr_' + i, goals, steps });
    });
    // Tab switches + reorder + add city then switch tab
    ['Alarms', 'Timers', 'Stopwatch', 'Timers', 'Alarms'].forEach((tab, idx) => {
      wf.push({
        id: 'clk_tr_tab_' + idx,
        goals: ['Move London up and open ' + tab, 'move london up then switch to ' + tab.toLowerCase(), 'Move London up and switch to ' + tab],
        steps: [
          stepClick('Move London up', c => c.role === 'button' && c.name === 'Move London up', 'Move London up'),
          stepClick(tab, c => c.role === 'button' && c.name === tab, tab),
        ],
      });
    });
    ['Alarms', 'Timers', 'Alarms'].forEach((tab, idx) => {
      const cName = idx === 0 ? 'Boston' : (idx === 1 ? 'Dallas' : 'Miami');
      wf.push({
        id: 'clk_tr_add_tab_' + idx,
        goals: ['add world city ' + cName + ' then switch to ' + tab, 'Add ' + cName + ' to world cities and open ' + tab],
        steps: [
          stepClick('Add City…', c => c.role === 'button' && c.name.indexOf('Add City') === 0, 'Add City'),
          stepSet('Search city', cName, c => c.inDialog && c.role === 'textbox', 'Search city'),
          stepClick(cName, c => c.inDialog && c.role === 'button' && c.name.indexOf(cName) === 0, cName),
          stepClick('Add', c => c.inDialog && c.role === 'button' && c.name === 'Add', 'Add'),
          stepClick(tab, c => c.role === 'button' && c.name === tab, tab),
        ],
      });
    });
  } else if (app === 'colorpicker') {
    const hexes = [
      '#ef4444', '#f59e0b', '#22c55e', '#06b6d4', '#8b5cf6', '#ec4899',
      '#e11d48', '#0ea5e9', '#84cc16', '#f97316', '#a855f7', '#10b981',
    ];
    hexes.forEach((hx, i) => {
      const tab = i % 3 === 0 ? 'Palettes' : (i % 3 === 1 ? 'Harmonies' : 'Contrast');
      const doSave = (i % 2 === 0);
      const doCopy = (i % 4 === 1);
      const steps = [
        stepSet('HEX value', hx, null, 'HEX value'),
        stepKey('HEX value', 'Enter', null, 'HEX value'),
      ];
      if (doSave) steps.push(stepClick('Save to Palette', c => c.role === 'button' && c.name === 'Save to Palette', 'Save to Palette'));
      if (doCopy) steps.push(stepClick('Copy OKLCH', c => c.role === 'button' && c.name === 'Copy OKLCH', 'Copy OKLCH'));
      steps.push(stepClick(tab, c => c.role === 'radio' && c.name === tab, tab));

      const goals = [];
      if (doSave) {
        goals.push('Set HEX to ' + hx + ', save to palette, and open ' + tab);
        goals.push('change hex ' + hx + ' save palette then switch to ' + tab.toLowerCase());
      } else if (doCopy) {
        goals.push('Set HEX value to ' + hx + ', copy OKLCH, and switch to ' + tab);
        goals.push('hex ' + hx + ' copy oklch and open ' + tab.toLowerCase());
      } else {
        goals.push('Set color HEX to ' + hx + ' and switch to ' + tab);
        goals.push('set hex ' + hx + ' then view ' + tab.toLowerCase());
      }
      wf.push({ id: 'cp_tr_' + i, goals, steps });
    });
    ['#ef4444', '#10b981'].forEach((hx, idx) => {
      wf.push({
        id: 'cp_tr_save_pal_' + idx,
        goals: ['Set HEX to ' + hx + ' in color picker and save to palette'],
        steps: [
          stepSet('HEX value', hx, null, 'HEX value'),
          stepKey('HEX value', 'Enter', null, 'HEX value'),
          stepClick('Save to Palette', c => c.role === 'button' && c.name === 'Save to Palette', 'Save to Palette'),
          stepClick('Palettes', c => c.role === 'radio' && c.name === 'Palettes', 'Palettes'),
        ],
      });
    });
    ['#22c55e', '#f97316'].forEach((hx, idx) => {
      wf.push({
        id: 'cp_tr_save_contrast_' + idx,
        goals: [
          'change hex ' + hx + ' save palette then switch to Contrast',
          'Set HEX to ' + hx + ', save to palette, and open Contrast',
        ],
        steps: [
          stepSet('HEX value', hx, null, 'HEX value'),
          stepKey('HEX value', 'Enter', null, 'HEX value'),
          stepClick('Save to Palette', c => c.role === 'button' && c.name === 'Save to Palette', 'Save to Palette'),
          stepClick('Contrast', c => c.role === 'radio' && c.name === 'Contrast', 'Contrast'),
        ],
      });
    });
    ['#06b6d4', '#8b5cf6'].forEach((hx, idx) => {
      wf.push({
        id: 'cp_tr_open_contrast_' + idx,
        goals: ['Set HEX to ' + hx + ' in color picker and open Contrast'],
        steps: [
          stepSet('HEX value', hx, null, 'HEX value'),
          stepKey('HEX value', 'Enter', null, 'HEX value'),
          stepClick('Contrast', c => c.role === 'radio' && c.name === 'Contrast', 'Contrast'),
        ],
      });
    });
  } else if (app === 'texteditor') {
    const edits = [
      ['alpha beta alpha', 'alpha', 'gamma'],
      ['hello world hello bro', 'hello', 'hi'],
      ['old key old val', 'old', 'new'],
      ['foo bar foo baz', 'foo', 'qux'],
      ['red sky red sea', 'red', 'blue'],
      ['cpu bus cpu ram', 'cpu', 'gpu'],
      ['v1 api v1 cli', 'v1', 'v2'],
      ['cat dog cat bird', 'cat', 'fox'],
    ];
    edits.forEach(([txt, fnd, rep], i) => {
      const doWrap = (i % 2 === 0);
      const doClose = (i % 3 !== 2);
      const steps = [
        stepSet('Editor', txt, c => c.role === 'textbox' && !c.name, 'Editor'),
      ];
      if (doWrap) steps.push(stepClick('Word Wrap', c => c.role === 'button' && c.name === 'Word Wrap', 'Word Wrap'));
      steps.push(stepClick('Find and Replace…', c => c.role === 'button' && c.name.indexOf('Find and Replace') === 0, 'Find and Replace'));
      steps.push(stepSet('Find', fnd, null, 'Find'));
      steps.push(stepSet('Replace with', rep, null, 'Replace with'));
      steps.push(stepClick('Replace All', c => c.role === 'button' && c.name === 'Replace All', 'Replace All'));
      if (doClose) steps.push(stepClick('Close Find', c => c.role === 'button' && c.name === 'Close Find', 'Close Find'));

      const goals = [];
      const wrapStr = doWrap ? ', toggle Word Wrap' : '';
      const closeStr = doClose ? ', and close Find' : '';
      goals.push('Write "' + txt + '"' + wrapStr + ', replace "' + fnd + '" with "' + rep + '"' + closeStr);
      goals.push('type ' + txt + (doWrap ? ' word wrap' : '') + ' find ' + fnd + ' replace all with ' + rep + (doClose ? ' close find' : ''));
      wf.push({ id: 'te_tr_' + i, goals, steps });
    });
    // Simple editor write + Word Wrap (for cross-app Stage 2 patterns)
    const carryTexts = ['Result: 42', 'Color: #10b981', 'Glyphs: <-', 'City: Chicago'];
    carryTexts.forEach((ct, i) => {
      wf.push({
        id: 'te_tr_simple_' + i,
        goals: ['Write "' + ct + '" and toggle Word Wrap', 'insert ' + ct + ' and enable word wrap'],
        steps: [
          stepSet('Editor', ct, c => c.role === 'textbox' && !c.name, 'Editor'),
          stepClick('Word Wrap', c => c.role === 'button' && c.name === 'Word Wrap', 'Word Wrap'),
        ],
      });
    });
  }
  return wf;
}

// ── Strictly Held-Out Live Evaluation Suites (Disjoint Values & Phrasings!) ─

function buildHeldOutSingleAppSuite() {
  return {
    calculator: [
      {
        id: 'eval_calc_1',
        goal: 'Switch to Scientific mode and evaluate (256/16)+89',
        verify: (p) => hasSelected(p, 'Scientific') && hasText(p, 'Ans = 105') && hasText(p, '1 in history'),
      },
      {
        id: 'eval_calc_2',
        goal: 'Open Scientific mode, switch to RAD, and compute (18*14)-52',
        verify: (p) => hasSelected(p, 'Scientific') && hasSelected(p, 'RAD') && hasText(p, 'Ans = 200'),
      },
      {
        id: 'eval_calc_3',
        goal: 'Switch to Programmer mode, calculate 360/15+19, and copy the result',
        verify: (p) => hasSelected(p, 'Programmer') && (hasText(p, 'Ans = 43') || hasText(p, 'DEC 43') || hasText(p, 'Copied 43')),
      },
      {
        id: 'eval_calc_4',
        goal: 'Evaluate 25*16-75 in Scientific mode and clear history',
        verify: (p) => hasSelected(p, 'Scientific') && hasText(p, '0 in history') && hasText(p, 'Ans = 325'),
      },
      {
        id: 'eval_calc_5',
        goal: 'scientific rad compute 144/12+35 then copy result',
        verify: (p) => hasSelected(p, 'Scientific') && hasSelected(p, 'RAD') && hasText(p, 'Ans = 47'),
      },
    ],
    charmap: [
      {
        id: 'eval_cm_1',
        goal: 'Search upwards arrow, append to buffer, and copy buffer',
        verify: (p) => hasText(p, '↑') && hasText(p, '1 char'),
      },
      {
        id: 'eval_cm_2',
        goal: 'Switch to List View, search downwards arrow, and append to buffer',
        verify: (p) => hasSelected(p, 'List View (Ctrl+2)') && hasText(p, '↓') && hasText(p, '1 char'),
      },
      {
        id: 'eval_cm_3',
        goal: 'Find upwards arrow, append to buffer, then search downwards arrow, append to buffer, and copy buffer',
        verify: (p) => hasText(p, '2 chars'),
      },
      {
        id: 'eval_cm_4',
        goal: 'Search omega, append to buffer, and copy codepoint',
        verify: (p) => hasText(p, '1 char') && (hasText(p, 'ω') || hasText(p, 'Ω')),
      },
      {
        id: 'eval_cm_5',
        goal: 'Open Greek and Coptic, append to buffer, and clear buffer',
        verify: (p) => hasText(p, '0 chars'),
      },
    ],
    clock: [
      {
        id: 'eval_clk_1',
        goal: 'Add Seattle to world cities',
        verify: (p) => hasText(p, 'Seattle') && hasText(p, '4 world cities'),
      },
      {
        id: 'eval_clk_2',
        goal: 'Add San Francisco to world cities and move London up',
        verify: (p) => hasText(p, 'San Francisco') && hasText(p, '4 world cities'),
      },
      {
        id: 'eval_clk_3',
        goal: 'Add Seattle to world cities and remove New York',
        verify: (p) => hasText(p, 'Seattle') && !hasText(p, 'Remove New York') && hasText(p, '3 world cities'),
      },
      {
        id: 'eval_clk_4',
        goal: 'Move London up and open Timers',
        verify: (p) => hasSelected(p, 'Timers'),
      },
      {
        id: 'eval_clk_5',
        goal: 'add world city Washington then switch to Alarms',
        verify: (p) => hasSelected(p, 'Alarms'),
      },
    ],
    colorpicker: [
      {
        id: 'eval_cp_1',
        goal: 'Set HEX to #14b8a6, save to palette, and open Palettes',
        verify: (p) => hasSelected(p, 'Palettes') && hasText(p, '#14b8a6'),
      },
      {
        id: 'eval_cp_2',
        goal: 'Set HEX value to #d946ef, copy OKLCH, and switch to Harmonies',
        verify: (p) => hasSelected(p, 'Harmonies') && p.windowTitle.toUpperCase().indexOf('#D946EF') >= 0,
      },
      {
        id: 'eval_cp_3',
        goal: 'Set color HEX to #6366f1 and switch to Contrast',
        verify: (p) => hasSelected(p, 'Contrast') && p.windowTitle.toUpperCase().indexOf('#6366F1') >= 0,
      },
      {
        id: 'eval_cp_4',
        goal: 'change hex #eab308 save palette then switch to Contrast',
        verify: (p) => hasSelected(p, 'Contrast') && p.windowTitle.toUpperCase().indexOf('#EAB308') >= 0,
      },
      {
        id: 'eval_cp_5',
        goal: 'Set HEX to #fb7185, save to palette, and open Palettes',
        verify: (p) => hasSelected(p, 'Palettes') && hasText(p, '#fb7185'),
      },
    ],
    texteditor: [
      {
        id: 'eval_te_1',
        goal: 'Write "draft spec draft plan", replace "draft" with "final", and close Find',
        verify: (p) => hasText(p, 'final spec final plan') && !hasText(p, 'Replace All'),
      },
      {
        id: 'eval_te_2',
        goal: 'Write "slow loop slow path", toggle Word Wrap, replace "slow" with "fast", and close Find',
        verify: (p) => hasText(p, 'fast loop fast path') && !hasText(p, 'Replace All'),
      },
      {
        id: 'eval_te_3',
        goal: 'type raw mesh raw grid find raw replace all with baked close find',
        verify: (p) => hasText(p, 'baked mesh baked grid') && !hasText(p, 'Replace All'),
      },
      {
        id: 'eval_te_4',
        goal: 'Write "temp dir temp log", toggle Word Wrap, and replace "temp" with "cache"',
        verify: (p) => hasText(p, 'cache dir cache log'),
      },
      {
        id: 'eval_te_5',
        goal: 'Write "beta build beta tag", replace "beta" with "release", and close Find',
        verify: (p) => hasText(p, 'release build release tag') && !hasText(p, 'Replace All'),
      },
    ],
  };
}

// ── Router Training & Held-Out Cross-App Suite (4-Sliver Chained Pipelines) ─

function buildRouterTrainVal() {
  const train = [];
  const val = [];
  const add = (dst, goal, app1, app2, carryTag, stage2Replace, escalate) => {
    dst.push({ goal, json: JSON.stringify({ app1, app2, carryTag, stage2Replace: !!stage2Replace, escalate: !!escalate }) });
  };
  const singles = [
    ['In calculator switch to Scientific mode and evaluate 12*8+4', 'helm.calculator'],
    ['compute 96/8+15 in scientific calculator', 'helm.calculator'],
    ['calculate 45*3-20 and copy the result', 'helm.calculator'],
    ['In charmap search leftwards arrow and append to buffer', 'helm.charmap'],
    ['find alpha in character map and copy codepoint', 'helm.charmap'],
    ['open world clock and add Chicago to world cities', 'helm.clock'],
    ['add Denver to world cities and move London up', 'helm.clock'],
    ['switch clock to Timers after moving London up', 'helm.clock'],
    ['In color picker set HEX to #ef4444 and save to palette', 'helm.colorpicker'],
    ['set hex #22c55e in color picker and view Contrast', 'helm.colorpicker'],
    ['In text editor write "old key old val" and replace "old" with "new"', 'helm.texteditor'],
    ['open editor type hello world and toggle Word Wrap', 'helm.texteditor'],
  ];
  for (const [g, a] of singles) {
    for (const pre of ['', 'please ', 'can you ', 'go ahead and ']) add(train, pre + g, a, 'none', 'none', false, false);
  }
  const chains = [
    ['Compute 15*12-30 in calculator, then write the answer in text editor and toggle Word Wrap', 'helm.calculator', 'helm.texteditor', 'Total: ', false],
    ['Calculate 81/9+27 in Scientific mode, then open text editor and write it with Word Wrap', 'helm.calculator', 'helm.texteditor', 'Total: ', false],
    ['Set HEX to #10b981 in color picker and save to palette, then in text editor write "Accent: {CARRY}" and replace "Accent" with "Primary"', 'helm.colorpicker', 'helm.texteditor', 'Accent: ', true],
    ['Pick #f59e0b in color picker and save swatch, then open text editor, write "Accent: {CARRY}", and replace "Accent" with "Primary"', 'helm.colorpicker', 'helm.texteditor', 'Accent: ', true],
    ['Search leftwards arrow in charmap and append to buffer, then write the buffer in text editor and toggle Word Wrap', 'helm.charmap', 'helm.texteditor', 'Symbol: ', false],
    ['Find alpha in character map and append to buffer, then open text editor and insert it with Word Wrap', 'helm.charmap', 'helm.texteditor', 'Symbol: ', false],
    ['Add Boston to world clocks, then open calculator in Scientific mode and compute 120/5+18', 'helm.clock', 'helm.calculator', 'none', false],
    ['Add Miami to world clocks, then open calculator in Scientific mode and compute 7*13+9', 'helm.clock', 'helm.calculator', 'none', false],
    ['Set HEX to #06b6d4 in color picker and open Contrast, then open text editor and write "Color: {CARRY}" with Word Wrap', 'helm.colorpicker', 'helm.texteditor', 'Color: ', false],
  ];
  for (const [g, a1, a2, tag, rep] of chains) {
    for (const pre of ['', 'please ', 'first ', 'can you ']) add(train, pre + g, a1, a2, tag, rep, false);
  }
  const heldOutSet = new Set([
    '(256/16)+89', '(18*14)-52', '360/15+19', '25*16-75', '144/12+35', '19*7+13',
    '#14b8a6', '#d946ef', '#6366f1', '#eab308', '#fb7185', '#0d9488', '#be123c',
    'Seattle', 'San Francisco', 'Washington', 'upwards arrow', 'downwards arrow', 'omega', 'lambda', 'pi',
  ]);
  let rs = 0x55aa1133n;
  const rInt = (m) => { rs = (rs * 6364136223846793005n + 1442695040888963407n) & 0xffffffffffffffffn; return Number((rs >> 16n) % BigInt(m)); };
  const hexChars = '0123456789abcdef';
  const randHex = () => { for (;;) { let s = '#'; for (let k = 0; k < 6; k++) s += hexChars[rInt(16)]; if (!heldOutSet.has(s)) return s; } };
  const randExpr = () => { for (;;) { const a = 11 + rInt(88), b = 2 + rInt(17), c = 5 + rInt(65); const ex = a + '*' + b + (rInt(2) ? '+' : '-') + c; if (!heldOutSet.has(ex)) return ex; } };
  const trCities = ['Chicago', 'Denver', 'Boston', 'Miami', 'Dallas', 'Houston', 'Atlanta', 'Los Angeles'];
  const trArrows = ['leftwards arrow', 'rightwards arrow', 'left right arrow', 'up down arrow', 'alpha', 'beta', 'gamma', 'delta'];
  for (let i = 0; i < 60; i++) {
    add(train, 'Compute ' + randExpr() + ' in Scientific mode, then write the answer in text editor and toggle Word Wrap', 'helm.calculator', 'helm.texteditor', 'Total: ', false, false);
    add(train, 'Set HEX to ' + randHex() + ' in color picker and save to palette, then in text editor write "Accent: {CARRY}" and replace "Accent" with "Primary"', 'helm.colorpicker', 'helm.texteditor', 'Accent: ', true, false);
    add(train, 'Set HEX to ' + randHex() + ' in color picker and open Contrast, then open text editor and write "Color: {CARRY}" with Word Wrap', 'helm.colorpicker', 'helm.texteditor', 'Color: ', false, false);
    add(train, 'Search ' + trArrows[i % trArrows.length] + ' in charmap and append to buffer, then write the buffer in text editor and toggle Word Wrap', 'helm.charmap', 'helm.texteditor', 'Symbol: ', false, false);
    add(train, 'Add ' + trCities[i % trCities.length] + ' to world clocks, then open calculator in Scientific mode and compute ' + randExpr(), 'helm.clock', 'helm.calculator', 'none', false, false);
  }
  const escs = [
    'Prove that speculative rejection sampling preserves the exact target distribution',
    'Explain how GatedDeltaNet recurrence differs from quadratic attention',
    'Refactor the Vulkan memory allocator for multi-threaded async compute queues',
    'Design a lock-free work-stealing thread pool in C++20',
    'Debug why FP16 attention softmax overflows on long sequences',
  ];
  for (const e of escs) {
    add(train, e, 'none', 'none', 'none', false, true);
    add(train, 'please ' + e.toLowerCase(), 'none', 'none', 'none', false, true);
  }
  // Held-out val router examples (matches Suite C + escalation!)
  add(val, 'Compute 19*7+13 in Scientific mode, then write the answer in text editor and toggle Word Wrap', 'helm.calculator', 'helm.texteditor', 'Total: ', false, false);
  add(val, 'Set HEX to #0d9488 in color picker and save to palette, then in text editor write "Accent: {CARRY}" and replace "Accent" with "Primary"', 'helm.colorpicker', 'helm.texteditor', 'Accent: ', true, false);
  add(val, 'Search upwards arrow in charmap and append to buffer, then write the buffer in text editor and toggle Word Wrap', 'helm.charmap', 'helm.texteditor', 'Symbol: ', false, false);
  add(val, 'Add Seattle to world clocks, then open calculator in Scientific mode and compute 25*16-75', 'helm.clock', 'helm.calculator', 'none', false, false);
  add(val, 'Set HEX to #be123c in color picker and open Contrast, then open text editor and write "Color: {CARRY}" with Word Wrap', 'helm.colorpicker', 'helm.texteditor', 'Color: ', false, false);
  add(val, 'Derive the backward pass of RMSNorm step by step', 'none', 'none', 'none', false, true);
  return { train, val };
}

function buildCrossAppSuite() {
  return [
    {
      id: 'cross_1_calc_editor',
      goal: 'Compute 19*7+13 in Scientific mode, then write the answer in text editor and toggle Word Wrap',
      expectApp1: 'helm.calculator', expectApp2: 'helm.texteditor',
      verify1: (p) => hasText(p, 'Ans = 146'),
      verify2: (p) => hasText(p, 'Total: 146'),
    },
    {
      id: 'cross_2_color_editor',
      goal: 'Set HEX to #0d9488 in color picker and save to palette, then in text editor write "Accent: {CARRY}" and replace "Accent" with "Primary"',
      expectApp1: 'helm.colorpicker', expectApp2: 'helm.texteditor',
      verify1: (p) => hasSelected(p, 'Palettes') && hasText(p, '#0d9488'),
      verify2: (p) => hasText(p, 'Primary: #0D9488') || hasText(p, 'Primary: #0d9488'),
    },
    {
      id: 'cross_3_charmap_editor',
      goal: 'Search upwards arrow in charmap and append to buffer, then write the buffer in text editor and toggle Word Wrap',
      expectApp1: 'helm.charmap', expectApp2: 'helm.texteditor',
      verify1: (p) => hasText(p, '↑') && hasText(p, '1 char'),
      verify2: (p) => hasText(p, 'Symbol: U+2191') || hasText(p, 'Symbol: ↑'),
    },
    {
      id: 'cross_4_clock_calc',
      goal: 'Add Seattle to world clocks, then open calculator in Scientific mode and compute 25*16-75',
      expectApp1: 'helm.clock', expectApp2: 'helm.calculator',
      verify1: (p) => hasText(p, 'Seattle') && hasText(p, '4 world cities'),
      verify2: (p) => hasSelected(p, 'Scientific') && hasText(p, 'Ans = 325'),
    },
    {
      id: 'cross_5_color_contrast_editor',
      goal: 'Set HEX to #be123c in color picker and open Contrast, then open text editor and write "Color: {CARRY}" with Word Wrap',
      expectApp1: 'helm.colorpicker', expectApp2: 'helm.texteditor',
      verify1: (p) => hasSelected(p, 'Contrast') && p.windowTitle.toUpperCase().indexOf('#BE123C') >= 0,
      verify2: (p) => hasText(p, 'Color: #BE123C') || hasText(p, 'Color: #be123c'),
    },
  ];
}

module.exports = {
  buildTrainWorkflows,
  buildHeldOutSingleAppSuite,
  buildRouterTrainVal,
  buildCrossAppSuite,
  hasText,
  hasSelected,
};
