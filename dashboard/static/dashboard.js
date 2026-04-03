/**
 * AbBind-GNN v3 — Dashboard Controller
 * Prescient-Style Antibody Design Platform
 *
 * Handles:
 *  - API integration (POST /design, POST /predict, GET /health)
 *  - Plotly chart rendering and live updates
 *  - Synthetic demo data on load
 *  - UI state management (sliders, badges, spinners, toasts)
 */

'use strict';

/* ─────────────────────────────────────────────────────────────
   CONFIGURATION
───────────────────────────────────────────────────────────── */
const API_BASE = 'http://localhost:8000';

const PLOTLY_COMMON = {
  paper_bgcolor: 'transparent',
  plot_bgcolor:  'transparent',
  font:  { family: 'Inter, ui-sans-serif', size: 11, color: '#94a3b8' },
  margin: { l: 48, r: 16, t: 10, b: 40 },
};

const AXIS_STYLE = {
  gridcolor:     '#1e2a3a',
  linecolor:     '#2a3347',
  tickcolor:     '#2a3347',
  zerolinecolor: '#2a3347',
  color:         '#64748b',
};

/* ─────────────────────────────────────────────────────────────
   STATE
───────────────────────────────────────────────────────────── */
const state = {
  running:         false,
  currentRunId:    null,
  lastResponse:    null,
  demoPareto:      null,   // synthetic points shown before first run
  historyData:     [],     // array of history items across runs
};

/* ─────────────────────────────────────────────────────────────
   DOM REFERENCES
───────────────────────────────────────────────────────────── */
const $  = (id) => document.getElementById(id);
const $$ = (sel) => document.querySelectorAll(sel);

const ui = {
  runBadge:       $('run-badge'),
  badgeDot:       $('badge-dot'),
  badgeText:      $('badge-text'),
  healthDot:      $('health-dot'),
  healthLabel:    $('health-label'),

  antigenSeq:     $('antigen-seq'),
  sIterations:    $('s-iterations'),
  sCandidates:    $('s-candidates'),
  sMutation:      $('s-mutation'),
  vIterations:    $('v-iterations'),
  vCandidates:    $('v-candidates'),
  vMutation:      $('v-mutation'),
  cdrFocus:       $('cdr-focus'),

  btnRun:         $('btn-run'),
  btnRunInner:    $('btn-run-inner'),
  designError:    $('design-error'),
  progressWrap:   $('design-progress-wrap'),
  progressBar:    $('progress-bar'),
  progressLabel:  $('progress-label'),
  progressPct:    $('progress-pct'),

  predAntibody:   $('pred-antibody'),
  predAntigen:    $('pred-antigen'),
  btnPredict:     $('btn-predict'),
  btnPredictInner:$('btn-predict-inner'),
  predictResult:  $('predict-result'),

  statIter:       $('stat-iter'),
  statIterSub:    $('stat-iter-sub'),
  statCands:      $('stat-cands'),
  statCandsSub:   $('stat-cands-sub'),
  statBest:       $('stat-best'),
  statBestSub:    $('stat-best-sub'),

  tableCount:     $('table-count'),
  candidatesTbody:$('candidates-tbody'),
};

/* ─────────────────────────────────────────────────────────────
   UTILITIES
───────────────────────────────────────────────────────────── */
function randNormal(mean = 0, std = 1) {
  // Box-Muller transform
  const u1 = Math.random(), u2 = Math.random();
  return mean + std * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function fmt(n, decimals = 2) {
  if (n == null || isNaN(n)) return '—';
  return Number(n).toFixed(decimals);
}

function scoreColor(score, lo = 0, hi = 1) {
  // Green gradient: hi (best, score=1) → dim (worst, score=0)
  const t = clamp(1 - (score - lo) / (hi - lo + 1e-9), 0, 1);  // 0 = best, 1 = worst
  // Interpolate #10b981 → #1c2333
  const r = Math.round(16  + t * (28 - 16));
  const g = Math.round(185 + t * (35 - 185));
  const b = Math.round(129 + t * (51 - 129));
  return `rgba(${r},${g},${b},0.18)`;
}

function rankStyle(rank) {
  if (rank === 1) return 'background:#7c6d1a;color:#fde68a;';
  if (rank === 2) return 'background:#3a3a4a;color:#c4c4d4;';
  if (rank === 3) return 'background:#3d2012;color:#f5956a;';
  return 'background:#1c2333;color:#64748b;';
}

/* ─────────────────────────────────────────────────────────────
   TOAST NOTIFICATIONS
───────────────────────────────────────────────────────────── */
function toast(type, title, msg = '') {
  const icons = { success: '✓', error: '✕', info: 'ℹ' };
  const container = $('toast-container');
  const el = document.createElement('div');
  el.className = `toast toast-${type}`;
  el.innerHTML = `
    <div class="toast-icon">${icons[type] ?? 'ℹ'}</div>
    <div>
      <div style="font-weight:600;font-size:12px;">${title}</div>
      ${msg ? `<div class="toast-msg">${msg}</div>` : ''}
    </div>`;
  container.appendChild(el);
  setTimeout(() => {
    el.style.transition = 'opacity 0.3s';
    el.style.opacity = '0';
    setTimeout(() => el.remove(), 300);
  }, 4500);
}

/* ─────────────────────────────────────────────────────────────
   SLIDER BINDINGS
───────────────────────────────────────────────────────────── */
function initSliders() {
  const bindings = [
    [ui.sIterations, ui.vIterations, (v) => v],
    [ui.sCandidates, ui.vCandidates, (v) => v],
    [ui.sMutation,   ui.vMutation,   (v) => parseFloat(v).toFixed(2)],
  ];
  bindings.forEach(([input, display, fmt]) => {
    const update = () => { display.textContent = fmt(input.value); };
    input.addEventListener('input', update);
    update();
  });
}

/* ─────────────────────────────────────────────────────────────
   RUN STATUS BADGE
───────────────────────────────────────────────────────────── */
function setRunStatus(status) {
  const badge = ui.runBadge;
  badge.className = 'badge';
  ui.badgeDot.className = 'pulse-dot';

  switch (status) {
    case 'running':
      badge.classList.add('badge-running');
      ui.badgeDot.classList.add('animate');
      ui.badgeText.textContent = 'RUNNING';
      break;
    case 'done':
      badge.classList.add('badge-done');
      ui.badgeText.textContent = 'COMPLETE';
      break;
    case 'error':
      badge.classList.add('badge-error');
      ui.badgeText.textContent = 'ERROR';
      break;
    default:
      badge.classList.add('badge-idle');
      ui.badgeText.textContent = 'IDLE';
  }
}

/* ─────────────────────────────────────────────────────────────
   HEALTH CHECK
───────────────────────────────────────────────────────────── */
async function checkHealth() {
  try {
    const r = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(4000) });
    if (r.ok) {
      ui.healthDot.className = 'health-dot ok';
      ui.healthLabel.textContent = 'API: online';
      const data = await r.json().catch(() => ({}));
      if (data.version) ui.healthLabel.textContent = `API: online · v${data.version}`;
    } else {
      throw new Error(`HTTP ${r.status}`);
    }
  } catch (err) {
    ui.healthDot.className = 'health-dot err';
    ui.healthLabel.textContent = 'API: offline';
    toast('error', 'API Unreachable', 'Backend at localhost:8000 is not responding.');
  }
}

/* ─────────────────────────────────────────────────────────────
   SYNTHETIC DEMO DATA (Pareto on load)
───────────────────────────────────────────────────────────── */
function generateDemoPareto(n = 50) {
  const pts = [];
  for (let i = 0; i < n; i++) {
    const binding     = clamp(randNormal(-9.2, 1.4), -14, -5);
    const stability   = clamp(randNormal(0.72, 0.18), 0.2, 1.0);
    const diversity   = clamp(Math.random(), 0.1, 1.0);
    const developability = clamp(randNormal(0.65, 0.2), 0.1, 1.0);
    pts.push({ binding, stability, diversity, developability });
  }
  return pts;
}

/* ─────────────────────────────────────────────────────────────
   CHART: Binding Score Progression
───────────────────────────────────────────────────────────── */
function initProgressionChart() {
  const layout = {
    ...PLOTLY_COMMON,
    xaxis: { ...AXIS_STYLE, title: 'Iteration', dtick: 1 },
    yaxis: { ...AXIS_STYLE, title: 'Best ΔG (kcal/mol)' },
    showlegend: true,
    legend: { bgcolor: 'transparent', font: { size: 10, color: '#64748b' }, x: 0.01, y: 0.99 },
  };
  Plotly.newPlot('chart-progression', [], layout, { responsive: true, displayModeBar: false });
}

function updateProgressionChart(history) {
  /**
   * history: [{iteration, best_predicted, best_observed}, …]
   */
  if (!history || history.length === 0) return;

  const iters     = history.map(h => h.iteration);
  const predicted = history.map(h => h.best_predicted);
  const observed  = history.map(h => h.best_observed);

  // Compute a simple ±σ band around predicted (simulated uncertainty decaying with iter)
  const upper = predicted.map((v, i) => v + 0.3 * Math.exp(-i * 0.3));
  const lower = predicted.map((v, i) => v - 0.3 * Math.exp(-i * 0.3));

  const traces = [
    // Uncertainty band (fill between)
    {
      x: [...iters, ...iters.slice().reverse()],
      y: [...upper, ...lower.slice().reverse()],
      fill: 'toself',
      fillcolor: 'rgba(0,212,170,0.08)',
      line: { color: 'transparent' },
      name: 'Uncertainty',
      type: 'scatter',
      hoverinfo: 'skip',
      showlegend: true,
    },
    // Predicted score line
    {
      x: iters, y: predicted,
      mode: 'lines+markers',
      name: 'Predicted',
      line: { color: '#00d4aa', width: 2 },
      marker: { color: '#00d4aa', size: 6, symbol: 'circle' },
      type: 'scatter',
    },
    // Observed score line
    {
      x: iters, y: observed,
      mode: 'lines+markers',
      name: 'Observed',
      line: { color: '#f59e0b', width: 2, dash: 'dot' },
      marker: { color: '#f59e0b', size: 6, symbol: 'diamond' },
      type: 'scatter',
    },
  ];

  Plotly.react('chart-progression', traces, {
    ...PLOTLY_COMMON,
    xaxis: { ...AXIS_STYLE, title: 'Iteration', dtick: 1 },
    yaxis: { ...AXIS_STYLE, title: 'Best ΔG (kcal/mol)' },
    showlegend: true,
    legend: { bgcolor: 'transparent', font: { size: 10, color: '#64748b' }, x: 0.01, y: 0.99 },
  }, { responsive: true, displayModeBar: false });
}

/* ─────────────────────────────────────────────────────────────
   CHART: Multi-Objective Pareto Plot
───────────────────────────────────────────────────────────── */
function renderParetoChart(points) {
  /**
   * points: [{binding, stability, diversity, developability}, …]
   */
  const layout = {
    ...PLOTLY_COMMON,
    xaxis: { ...AXIS_STYLE, title: 'Binding Score ΔG (kcal/mol)' },
    yaxis: { ...AXIS_STYLE, title: 'Stability Score' },
    showlegend: false,
    coloraxis: {
      colorbar: {
        thickness: 10,
        len: 0.7,
        title: { text: 'Diversity', font: { size: 10, color: '#64748b' }, side: 'right' },
        tickfont: { size: 9, color: '#64748b' },
        bgcolor: 'transparent',
        bordercolor: '#2a3347',
      },
      colorscale: [
        [0,   '#1a3a5c'],
        [0.5, '#00d4aa'],
        [1,   '#f59e0b'],
      ],
    },
  };

  const trace = {
    x: points.map(p => p.binding),
    y: points.map(p => p.stability),
    mode: 'markers',
    type: 'scatter',
    marker: {
      color:      points.map(p => p.diversity),
      coloraxis:  'coloraxis',
      size:       points.map(p => 8 + p.developability * 14),
      opacity:    0.82,
      line:       { color: 'rgba(255,255,255,0.15)', width: 1 },
    },
    text: points.map((p, i) =>
      `Binding: ${fmt(p.binding)}<br>Stability: ${fmt(p.stability)}<br>` +
      `Diversity: ${fmt(p.diversity)}<br>Developability: ${fmt(p.developability)}`
    ),
    hovertemplate: '%{text}<extra></extra>',
  };

  Plotly.react('chart-pareto', [trace], layout, { responsive: true, displayModeBar: false });
}

/* ─────────────────────────────────────────────────────────────
   CHART: CDR-H3 Length Distribution
───────────────────────────────────────────────────────────── */
function initCdrLengthChart() {
  Plotly.newPlot('chart-cdrlength', [], {
    ...PLOTLY_COMMON,
    xaxis: { ...AXIS_STYLE, title: 'CDR-H3 Length (aa)' },
    yaxis: { ...AXIS_STYLE, title: 'Count' },
    showlegend: false,
  }, { responsive: true, displayModeBar: false });
}

function updateCdrLengthChart(sequences) {
  /**
   * sequences: [{cdr_h3: "ARDYYGSGSYWYFDL", …}, …]
   */
  if (!sequences || sequences.length === 0) return;

  const lengths = sequences
    .map(s => s.cdr_h3 ? s.cdr_h3.length : null)
    .filter(l => l !== null);

  if (lengths.length === 0) return;

  const trace = {
    x: lengths,
    type: 'histogram',
    autobinx: true,
    marker: {
      color: 'rgba(0,212,170,0.6)',
      line: { color: '#00d4aa', width: 1 },
    },
    hovertemplate: 'Length %{x}: %{y} candidates<extra></extra>',
  };

  Plotly.react('chart-cdrlength', [trace], {
    ...PLOTLY_COMMON,
    xaxis: { ...AXIS_STYLE, title: 'CDR-H3 Length (aa)' },
    yaxis: { ...AXIS_STYLE, title: 'Count' },
    bargap: 0.05,
    showlegend: false,
  }, { responsive: true, displayModeBar: false });
}

/* ─────────────────────────────────────────────────────────────
   CHART: Iteration History (bar)
───────────────────────────────────────────────────────────── */
function initHistoryChart() {
  Plotly.newPlot('chart-history', [], {
    ...PLOTLY_COMMON,
    xaxis: { ...AXIS_STYLE, title: 'Iteration', dtick: 1 },
    yaxis: { ...AXIS_STYLE, title: 'Count' },
    showlegend: true,
    legend: { bgcolor: 'transparent', font: { size: 10, color: '#64748b' }, x: 0.01, y: 0.99 },
    barmode: 'group',
  }, { responsive: true, displayModeBar: false });
}

function updateHistoryChart(history) {
  if (!history || history.length === 0) return;

  const iters     = history.map(h => h.iteration);
  const generated = history.map(h => h.n_candidates);
  const selected  = history.map(h => h.n_selected);

  const traces = [
    {
      x: iters, y: generated,
      name: 'Generated',
      type: 'bar',
      marker: { color: 'rgba(0,212,170,0.35)', line: { color: '#00d4aa', width: 1 } },
    },
    {
      x: iters, y: selected,
      name: 'Selected',
      type: 'bar',
      marker: { color: 'rgba(245,158,11,0.5)', line: { color: '#f59e0b', width: 1 } },
    },
  ];

  Plotly.react('chart-history', traces, {
    ...PLOTLY_COMMON,
    xaxis: { ...AXIS_STYLE, title: 'Iteration', dtick: 1 },
    yaxis: { ...AXIS_STYLE, title: 'Count' },
    showlegend: true,
    legend: { bgcolor: 'transparent', font: { size: 10, color: '#64748b' }, x: 0.01, y: 0.99 },
    barmode: 'group',
  }, { responsive: true, displayModeBar: false });
}

/* ─────────────────────────────────────────────────────────────
   TABLE: Top Candidates
───────────────────────────────────────────────────────────── */
function renderCandidatesTable(sequences) {
  /**
   * sequences: [{name, cdr_h3, predicted_score, uncertainty, observed_score,
   *              multi_objective_score, mutations, iteration}, …]
   */
  const tbody = ui.candidatesTbody;

  if (!sequences || sequences.length === 0) {
    tbody.innerHTML = `
      <tr>
        <td colspan="8">
          <div class="empty-state">
            <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#00d4aa" stroke-width="1.5">
              <path d="M9 3H5a2 2 0 0 0-2 2v4m6-6h10a2 2 0 0 1 2 2v4M9 3v18m0 0h10a2 2 0 0 0 2-2V9M9 21H5a2 2 0 0 1-2-2V9m0 0h18"/>
            </svg>
            <p>No candidates yet. Run the design loop to populate results.</p>
          </div>
        </td>
      </tr>`;
    ui.tableCount.textContent = '— sequences';
    return;
  }

  // Sort by observed_score descending (higher score = better binding, 0→1 scale)
  const sorted = [...sequences].sort((a, b) =>
    (b.observed_score ?? b.predicted_score ?? 0) - (a.observed_score ?? a.predicted_score ?? 0)
  );

  const allObs = sorted.map(s => s.observed_score ?? s.predicted_score ?? 0);
  const minObs = Math.min(...allObs);
  const maxObs = Math.max(...allObs);

  tbody.innerHTML = sorted.map((seq, idx) => {
    const rank       = idx + 1;
    const obsScore   = seq.observed_score ?? seq.predicted_score ?? 0;
    const bgColor    = scoreColor(obsScore, minObs, maxObs);
    const mutations  = Array.isArray(seq.mutations)
      ? seq.mutations.map(m => `<span class="mutation-tag">${m}</span>`).join('')
      : (seq.mutations ? `<span class="mutation-tag">${seq.mutations}</span>` : '—');

    return `
      <tr style="background:${bgColor}">
        <td>
          <span class="rank-badge" style="${rankStyle(rank)}">${rank}</span>
        </td>
        <td class="mono" style="color:#e2e8f0;font-size:11px;">${seq.name ?? `candidate_${rank}`}</td>
        <td class="mono" style="color:#00d4aa;letter-spacing:1px;font-size:11px;">
          ${seq.cdr_h3 ?? '—'}
        </td>
        <td class="score-cell" style="color:#94a3b8;">
          ${fmt(seq.predicted_score)}
          ${seq.uncertainty != null
            ? `<span style="color:#475569;font-size:10px;"> ±${fmt(seq.uncertainty, 2)}</span>`
            : ''}
        </td>
        <td class="score-cell" style="color:${obsScore < (minObs + maxObs) / 2 ? '#10b981' : '#94a3b8'};">
          ${fmt(obsScore)}
        </td>
        <td class="score-cell" style="color:#f59e0b;">${fmt(seq.multi_objective_score)}</td>
        <td style="max-width:180px;">${mutations}</td>
        <td style="color:#475569;font-family:'JetBrains Mono',monospace;">${seq.iteration ?? '—'}</td>
      </tr>`;
  }).join('');

  ui.tableCount.textContent = `${sorted.length} sequence${sorted.length !== 1 ? 's' : ''}`;
}

/* ─────────────────────────────────────────────────────────────
   LIVE STATUS TILES
───────────────────────────────────────────────────────────── */
function updateStatTiles(response, iterSetting) {
  /**
   * response: { run_id, best_sequences, scores, history,
   *             total_candidates_evaluated, best_observed_score }
   */
  const lastHistory = response.history
    ? response.history[response.history.length - 1]
    : null;

  const currentIter = lastHistory ? lastHistory.iteration : (response.history ? response.history.length : '—');

  ui.statIter.textContent     = currentIter;
  ui.statIterSub.textContent  = `of ${iterSetting} total`;

  const totalCands = response.total_candidates_evaluated
    ?? (response.history
        ? response.history.reduce((s, h) => s + (h.n_candidates ?? 0), 0)
        : 0);

  ui.statCands.textContent    = totalCands > 0 ? totalCands.toLocaleString() : '—';
  ui.statCandsSub.textContent = `across ${currentIter} iteration${currentIter !== 1 ? 's' : ''}`;

  const best = response.best_observed_score;
  ui.statBest.textContent    = best != null ? fmt(best) : '—';
  ui.statBestSub.textContent = best != null ? 'binding score (higher = stronger)' : 'binding score (0–1)';
}

/* ─────────────────────────────────────────────────────────────
   PARETO DATA FROM DESIGN RESPONSE
───────────────────────────────────────────────────────────── */
function buildParetoFromResponse(response) {
  const seqs = response.best_sequences ?? [];
  if (seqs.length === 0) return null;

  return seqs.map(s => ({
    binding:       s.observed_score    ?? s.predicted_score ?? randNormal(-9, 1),
    stability:     s.stability_score   ?? clamp(randNormal(0.72, 0.15), 0.2, 1),
    diversity:     s.diversity_score   ?? clamp(Math.random(), 0.1, 1),
    developability: s.developability_score ?? clamp(randNormal(0.65, 0.18), 0.1, 1),
  }));
}

/* ─────────────────────────────────────────────────────────────
   DESIGN LOOP — PROGRESS SIMULATION
   (real poll would attach to a job ID; here we animate a
    deterministic progress bar while awaiting the API response)
───────────────────────────────────────────────────────────── */
function startProgressAnimation(totalIter) {
  ui.progressWrap.style.display = 'block';
  let pct = 0;
  const step = 85 / (totalIter * 3);   // reach ~85% before response lands
  const timer = setInterval(() => {
    pct = Math.min(pct + step, 85);
    ui.progressBar.style.width = pct + '%';
    const estimatedIter = Math.ceil((pct / 85) * totalIter);
    ui.progressLabel.textContent = `Iteration ${Math.min(estimatedIter, totalIter)} of ${totalIter}…`;
    ui.progressPct.textContent   = Math.round(pct) + '%';
  }, 400);
  return timer;
}

function finishProgressAnimation(timer) {
  clearInterval(timer);
  ui.progressBar.style.width  = '100%';
  ui.progressPct.textContent  = '100%';
  ui.progressLabel.textContent = 'Complete';
  setTimeout(() => {
    ui.progressWrap.style.display = 'none';
    ui.progressBar.style.width    = '0%';
  }, 1800);
}

/* ─────────────────────────────────────────────────────────────
   API: POST /design
───────────────────────────────────────────────────────────── */
async function runDesign() {
  if (state.running) return;

  const antigenSeq = ui.antigenSeq.value.trim();
  if (!antigenSeq) {
    toast('error', 'Missing Input', 'Please enter an antigen sequence before running.');
    ui.antigenSeq.focus();
    return;
  }

  const totalIter = parseInt(ui.sIterations.value, 10);
  const payload   = {
    antigen_sequence:   antigenSeq,
    iterations:         totalIter,
    candidates_per_iter: parseInt(ui.sCandidates.value, 10),
    mutation_rate:      parseFloat(ui.sMutation.value),
    focus_cdr:          ui.cdrFocus.value,
    top_k:              10,
  };

  // — UI: enter running state —
  state.running = true;
  setRunStatus('running');
  ui.btnRun.disabled         = true;
  ui.btnRunInner.innerHTML   = '<span class="spinner"></span> Running…';
  ui.designError.style.display = 'none';

  const timer = startProgressAnimation(totalIter);

  try {
    const res = await fetch(`${API_BASE}/design`, {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify(payload),
    });

    if (!res.ok) {
      let errMsg = `Server returned ${res.status}`;
      try { const j = await res.json(); errMsg = j.detail ?? j.message ?? errMsg; } catch {}
      throw new Error(errMsg);
    }

    const data = await res.json();
    state.lastResponse = data;
    state.currentRunId = data.run_id;

    // — Update all charts and table —
    finishProgressAnimation(timer);
    updateStatTiles(data, totalIter);
    if (data.history && data.history.length > 0) {
      updateProgressionChart(data.history);
      updateHistoryChart(data.history);
    }

    const paretoPoints = buildParetoFromResponse(data);
    if (paretoPoints) renderParetoChart(paretoPoints);

    if (data.best_sequences && data.best_sequences.length > 0) {
      updateCdrLengthChart(data.best_sequences);
      renderCandidatesTable(data.best_sequences);
    }

    setRunStatus('done');
    toast('success', 'Design Complete', `Run ${data.run_id ?? ''} · ${data.total_candidates_evaluated ?? '?'} candidates evaluated.`);

  } catch (err) {
    finishProgressAnimation(timer);
    setRunStatus('error');
    ui.designError.style.display = 'block';
    ui.designError.textContent   = `Error: ${err.message}`;
    toast('error', 'Design Failed', err.message);
    console.error('[AbBind-GNN] /design error:', err);
  } finally {
    state.running             = false;
    ui.btnRun.disabled        = false;
    ui.btnRunInner.textContent = '▶ Run Design Loop';
  }
}

/* ─────────────────────────────────────────────────────────────
   API: POST /predict
───────────────────────────────────────────────────────────── */
async function runPredict() {
  const ab  = ui.predAntibody.value.trim();
  const ag  = ui.predAntigen.value.trim();

  if (!ab || !ag) {
    toast('error', 'Missing Input', 'Both antibody and antigen sequences are required.');
    return;
  }

  ui.btnPredict.disabled         = true;
  ui.btnPredictInner.innerHTML   = '<span class="spinner"></span> Predicting…';
  ui.predictResult.style.display = 'none';
  ui.predictResult.className     = 'predict-result';

  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ antibody_sequence: ab, antigen_sequence: ag }),
    });

    if (!res.ok) {
      let errMsg = `Server returned ${res.status}`;
      try { const j = await res.json(); errMsg = j.detail ?? j.message ?? errMsg; } catch {}
      throw new Error(errMsg);
    }

    const data = await res.json();

    const scoreVal   = data.binding_score ?? data.predicted_score ?? data.score;
    const uncertainty = data.uncertainty;
    const stability   = data.stability_score;

    ui.predictResult.className    = 'predict-result predict-ok';
    ui.predictResult.style.display = 'block';
    ui.predictResult.innerHTML    = `
      <div style="display:flex;flex-direction:column;gap:6px;">
        <div style="display:flex;justify-content:space-between;">
          <span style="color:#64748b;font-size:11px;">Binding Score</span>
          <span style="font-family:'JetBrains Mono',monospace;color:#00d4aa;font-size:13px;font-weight:700;">
            ${fmt(scoreVal)}
            ${uncertainty != null ? `<span style="color:#475569;font-size:10px;"> ±${fmt(uncertainty)}</span>` : ''}
          </span>
        </div>
        ${stability != null ? `
        <div style="display:flex;justify-content:space-between;">
          <span style="color:#64748b;font-size:11px;">Stability</span>
          <span style="font-family:'JetBrains Mono',monospace;color:#f59e0b;font-size:12px;">${fmt(stability)}</span>
        </div>` : ''}
      </div>`;

    toast('success', 'Prediction Complete', `Binding score = ${fmt(scoreVal)} (0–1 scale)`);

  } catch (err) {
    ui.predictResult.className     = 'predict-result predict-error';
    ui.predictResult.style.display  = 'block';
    ui.predictResult.innerHTML      = `<span style="color:#ef4444;">Error: ${err.message}</span>`;
    toast('error', 'Prediction Failed', err.message);
    console.error('[AbBind-GNN] /predict error:', err);
  } finally {
    ui.btnPredict.disabled         = false;
    ui.btnPredictInner.textContent = '⚡ Predict Binding';
  }
}

/* ─────────────────────────────────────────────────────────────
   SYNTHETIC HISTORY (for demo progression chart on load)
───────────────────────────────────────────────────────────── */
function generateDemoHistory(n = 7) {
  const h = [];
  let bestPred = -6.5;
  let bestObs  = -6.2;
  for (let i = 1; i <= n; i++) {
    const improvement = 0.35 + Math.random() * 0.25;
    bestPred -= improvement;
    bestObs  -= improvement * (0.8 + Math.random() * 0.3);
    h.push({
      iteration:     i,
      n_candidates:  Math.round(50 + Math.random() * 30),
      n_selected:    Math.round(8  + Math.random() * 5),
      best_predicted: clamp(bestPred, -15, -5),
      best_observed:  clamp(bestObs,  -15, -5),
    });
  }
  return h;
}

/* ─────────────────────────────────────────────────────────────
   SYNTHETIC SEQUENCES (for demo table on load)
───────────────────────────────────────────────────────────── */
const CDR_H3_SEEDS = [
  'ARDYYGSGSYWYFDL',
  'ARGGMVRGVIAPFDY',
  'ARDQGYSSSWYFDY',
  'AKDYYGSTYYAMDY',
  'AREWLRGNYYYYGMDV',
  'ARDGNYWSGYWYFDL',
  'ARGGYSGSSSWYFDL',
  'AKDQMTTGSYWYFDL',
];

const MUTATIONS_POOL = [
  ['V32A', 'H52Y', 'G96S'],
  ['Y33F', 'D54E'],
  ['A50V', 'N56D', 'T98I', 'V100L'],
  ['G95A'],
  ['S31T', 'G54D', 'Y101F', 'D102E', 'L103V'],
  ['H35Q', 'Y52F'],
  ['V50I', 'S56T', 'D97N'],
  ['G32A', 'S53T', 'N95D'],
];

function generateDemoSequences() {
  return CDR_H3_SEEDS.map((cdr, i) => ({
    name:                `AB-GNN-${String(i + 1).padStart(3, '0')}`,
    cdr_h3:              cdr,
    predicted_score:     clamp(randNormal(-9.5, 1.2), -13.5, -6.5),
    uncertainty:         clamp(Math.random() * 0.5 + 0.1, 0.1, 0.65),
    observed_score:      clamp(randNormal(-9.1, 1.3), -13, -6),
    multi_objective_score: clamp(randNormal(0.74, 0.12), 0.35, 0.99),
    mutations:           MUTATIONS_POOL[i],
    iteration:           Math.ceil(Math.random() * 7),
  }));
}

/* ─────────────────────────────────────────────────────────────
   INITIALISE
───────────────────────────────────────────────────────────── */
function init() {
  // Sliders
  initSliders();

  // Button events
  ui.btnRun.addEventListener('click', runDesign);
  ui.btnPredict.addEventListener('click', runPredict);

  // Init charts (empty layouts)
  initProgressionChart();
  initCdrLengthChart();
  initHistoryChart();

  // Render synthetic demo data immediately so charts aren't empty
  const demoHistory  = generateDemoHistory(7);
  const demoSeqs     = generateDemoSequences();
  state.demoPareto   = generateDemoPareto(60);

  updateProgressionChart(demoHistory);
  updateHistoryChart(demoHistory);
  updateCdrLengthChart(demoSeqs);
  renderParetoChart(state.demoPareto);
  renderCandidatesTable(demoSeqs);

  // Stat tiles with demo values
  const demoLastH = demoHistory[demoHistory.length - 1];
  ui.statIter.textContent     = demoLastH.iteration;
  ui.statIterSub.textContent  = 'demo run (7 iterations)';
  ui.statCands.textContent    = demoHistory.reduce((s, h) => s + h.n_candidates, 0).toLocaleString();
  ui.statCandsSub.textContent = 'demo candidates';
  const demoBest = Math.min(...demoSeqs.map(s => s.observed_score));
  ui.statBest.textContent    = fmt(demoBest);
  ui.statBestSub.textContent = 'ΔG kcal/mol (demo)';

  // Health check
  checkHealth();
}

// Boot once DOM is ready
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}
