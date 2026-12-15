const VIEW_TITLES = {
  workspace: "Workspace",
  predict: "Patient Prediction",
  explainability: "Explainability",
  robustness: "Robustness Lab",
  uncertainty: "Uncertainty Lab",
  datasets: "Dataset Management",
  models: "Model Management",
  assistant: "Research Assistant",
};

const COLORS = {
  ink: "#1C1B19",
  muted: "#848078",
  accent: "#7A2E3A",
  ok: "#26593C",
  warn: "#9A6F22",
  grid: "#ECE9E2",
};

const state = {
  boot: null,
  backendError: null,
  predictions: [],
  selectedPredId: null,
  jobs: [],
  selectedJobId: null,
  pollTimer: null,
  currentDataset: null,
};

function esc(v) {
  return String(v ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  let body;
  try {
    body = await res.json();
  } catch {
    throw new Error(`Invalid JSON response from ${url} (HTTP ${res.status})`);
  }
  if (!res.ok) throw new Error(body.error || body.detail || `HTTP ${res.status}`);
  return body;
}

function showGlobalError(msg) {
  const errEl = document.getElementById("global-error");
  const txtEl = document.getElementById("global-error-text");
  if (!msg) {
    errEl.hidden = true;
    txtEl.textContent = "";
    return;
  }
  txtEl.textContent = msg;
  errEl.hidden = false;
}

/* ---------- Navigation ---------- */
function gotoView(view) {
  if (!VIEW_TITLES[view]) return;
  document.querySelectorAll(".view").forEach((el) => el.classList.remove("active"));
  document.getElementById(`view-${view}`).classList.add("active");
  document.querySelectorAll(".rail-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === view);
  });
  document.getElementById("topbar-view-title").textContent = VIEW_TITLES[view];
  document.getElementById("rail").classList.remove("open");
  document.getElementById("rail-backdrop").hidden = true;
}

function initNav() {
  document.querySelectorAll("[data-view]").forEach((b) => {
    b.addEventListener("click", () => gotoView(b.dataset.view));
  });
  document.querySelectorAll("[data-goto]").forEach((b) => {
    b.addEventListener("click", () => gotoView(b.dataset.goto));
  });
  document.getElementById("rail-toggle").addEventListener("click", () => {
    document.getElementById("rail").classList.add("open");
    document.getElementById("rail-backdrop").hidden = false;
  });
  document.getElementById("rail-backdrop").addEventListener("click", () => {
    document.getElementById("rail").classList.remove("open");
    document.getElementById("rail-backdrop").hidden = true;
  });
  document.getElementById("doc-modal-close").addEventListener("click", () => {
    document.getElementById("doc-modal").hidden = true;
  });
  document.getElementById("doc-modal-bg").addEventListener("click", () => {
    document.getElementById("doc-modal").hidden = true;
  });
  document.getElementById("retry-init-btn").addEventListener("click", bootstrap);
}

/* ---------- Compact SVG Charts ---------- */
function renderLineChart(el, series, opts = {}) {
  const W = 420, H = 210, pad = { l: 42, r: 14, t: 16, b: 32 };
  const xMin = opts.xMin ?? 0, xMax = opts.xMax ?? 1;
  const yMin = opts.yMin ?? 0, yMax = opts.yMax ?? 1;
  const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin || 1)) * (W - pad.l - pad.r);
  const sy = (y) => H - pad.b - ((y - yMin) / (yMax - yMin || 1)) * (H - pad.t - pad.b);

  let g = "";
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + (i / 4) * (yMax - yMin);
    const yp = sy(yv);
    g += `<line x1="${pad.l}" y1="${yp}" x2="${W - pad.r}" y2="${yp}" stroke="${COLORS.grid}" stroke-width="1"/>`;
    g += `<text x="${pad.l - 6}" y="${yp + 3}" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="9.5" fill="${COLORS.muted}">${yv.toFixed(2)}</text>`;
    const xv = xMin + (i / 4) * (xMax - xMin);
    const xp = sx(xv);
    g += `<text x="${xp}" y="${H - 13}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9.5" fill="${COLORS.muted}">${xv.toFixed(2)}</text>`;
  }
  g += `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="${COLORS.ink}" stroke-width="1"/>`;
  g += `<line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="${COLORS.ink}" stroke-width="1"/>`;

  const diag = opts.diagonal
    ? `<line x1="${sx(xMin)}" y1="${sy(yMin)}" x2="${sx(xMax)}" y2="${sy(yMax)}" stroke="#CFCAC0" stroke-dasharray="3 3" stroke-width="1"/>`
    : "";

  const paths = series
    .map((s) => {
      if (!s.points?.length) return "";
      const d = s.points.map(([x, y], i) => `${i === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(" ");
      const dots = s.dots
        ? s.points.map(([x, y]) => `<circle cx="${sx(x).toFixed(1)}" cy="${sy(y).toFixed(1)}" r="2.6" fill="${s.color}"/>`).join("")
        : "";
      return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="1.8"/>${dots}`;
    })
    .join("");

  const legend = series
    .map((s) => `<span style="display:inline-flex;align-items:center;gap:5px;font-family:'IBM Plex Mono',monospace;font-size:10.5px;color:${COLORS.ink};"><span style="width:10px;height:2px;background:${s.color};display:inline-block;"></span>${esc(s.label)}</span>`)
    .join("");

  el.innerHTML = `
    <div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:6px;">${legend}</div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
      ${g}${diag}${paths}
      <text x="${(pad.l + W - pad.r) / 2}" y="${H - 1}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9.5" fill="${COLORS.muted}">${esc(opts.xLabel || "")}</text>
      <text x="11" y="${(pad.t + H - pad.b) / 2}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9.5" fill="${COLORS.muted}" transform="rotate(-90 11 ${(pad.t + H - pad.b) / 2})">${esc(opts.yLabel || "")}</text>
    </svg>`;
}

function renderBarChart(el, labels, series, opts = {}) {
  const W = 420, H = 205, pad = { l: 38, r: 10, t: 14, b: 34 };
  const yMin = opts.yMin ?? 0, yMax = opts.yMax ?? 1;
  const cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;
  const sy = (v) => pad.t + ch - ((Math.max(v, yMin) - yMin) / (yMax - yMin || 1)) * ch;

  let g = "";
  for (let i = 0; i <= 4; i++) {
    const v = yMin + (i / 4) * (yMax - yMin);
    const y = sy(v);
    g += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="${COLORS.grid}"/>`;
    g += `<text x="${pad.l - 5}" y="${y + 3}" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="9.5" fill="${COLORS.muted}">${Number.isInteger(yMax) && yMax > 2 ? Math.round(v) : v.toFixed(2)}</text>`;
  }
  g += `<line x1="${pad.l}" y1="${pad.t + ch}" x2="${W - pad.r}" y2="${pad.t + ch}" stroke="${COLORS.ink}"/>`;

  const gw = cw / Math.max(labels.length, 1);
  const bw = Math.min(18, (gw * 0.7) / Math.max(series.length, 1));
  let bars = "";
  labels.forEach((lbl, gi) => {
    const cx = pad.l + gi * gw + gw / 2;
    const tw = bw * series.length + (series.length - 1) * 3;
    series.forEach((s, si) => {
      const val = s.values[gi] ?? 0;
      const x = cx - tw / 2 + si * (bw + 3);
      const y = sy(val);
      const h = Math.max(1.5, pad.t + ch - y);
      bars += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${s.color}"><title>${esc(lbl)} · ${esc(s.label)}: ${val}</title></rect>`;
    });
    bars += `<text x="${cx.toFixed(1)}" y="${H - 14}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9" fill="${COLORS.muted}">${esc(lbl)}</text>`;
  });

  const legend = series
    .map((s) => `<span style="display:inline-flex;align-items:center;gap:5px;font-family:'IBM Plex Mono',monospace;font-size:10.5px;color:${COLORS.ink};"><span style="width:9px;height:9px;background:${s.color};border-radius:2px;display:inline-block;"></span>${esc(s.label)}</span>`)
    .join("");

  el.innerHTML = `
    <div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:6px;">${legend}</div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${g}${bars}</svg>`;
}

function renderDivergingShap(el, items, limit = 10) {
  if (!items || !items.length) {
    el.innerHTML = `<div class="empty-box"><p>No Shapley attribution data available.</p></div>`;
    return;
  }
  const top = items.slice(0, limit);
  const maxAbs = Math.max(...top.map((d) => d.abs_contribution), 0.02);
  el.innerHTML = top
    .map((d) => {
      const pct = Math.min(100, (d.abs_contribution / maxAbs) * 100);
      const pos = d.contribution >= 0;
      const fill = pos ? COLORS.accent : COLORS.ok;
      const valStr = d.value === null ? "Missing" : d.value;
      return `
        <div class="bar-row">
          <div title="${esc(d.feature)}"><strong>${esc(d.label)}</strong> <span class="mono">(${esc(valStr)})</span></div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;align-items:center;">
            <div style="display:flex;justify-content:flex-end;">
              ${!pos ? `<div style="height:8px;width:${pct.toFixed(1)}%;background:${fill};border-radius:2px 0 0 2px;"></div>` : ""}
            </div>
            <div style="display:flex;justify-content:flex-start;">
              ${pos ? `<div style="height:8px;width:${pct.toFixed(1)}%;background:${fill};border-radius:0 2px 2px 0;"></div>` : ""}
            </div>
          </div>
          <div class="mono" style="text-align:right;color:${fill};">${pos ? "+" : ""}${d.contribution.toFixed(3)}</div>
        </div>`;
    })
    .join("");
}

/* ---------- 1. Workspace ---------- */
function renderWorkspace() {
  const b = state.boot || {};
  const ws = b.workspace || {};
  const modelsCatalog = b.models?.catalog || {};
  const evalsLoso = b.models?.evals?.loso_cross_site || {};
  const evalsPooled = b.models?.evals?.pooled_cv || {};
  const dsOptions = b.datasets?.options || [];

  const activeModel = ws.active_model || null;
  const activeDataset = ws.active_dataset || null;
  const mCatalog = activeModel ? modelsCatalog[activeModel] : null;
  const mEval = activeModel ? evalsLoso[activeModel] : null;
  const pEval = activeModel ? evalsPooled[activeModel] : null;

  document.getElementById("top-active-model").textContent = activeModel ? `Model: ${activeModel}` : "No model loaded";
  document.getElementById("top-active-dataset").textContent = activeDataset
    ? `Dataset: ${activeDataset}${ws.dataset_rows ? ` (${ws.dataset_rows})` : ""}`
    : "No dataset selected";

  document.getElementById("ws-active-model").textContent = activeModel || "No model loaded";
  document.getElementById("ws-model-ver").textContent = activeModel && mCatalog
    ? `v${ws.active_model_version || mCatalog.version} · ${mCatalog.calibrated ? "Calibrated" : "Uncalibrated"}`
    : "Select or load a model in Model Management";

  if (activeDataset) {
    const matched = dsOptions.find((o) => o.key === activeDataset);
    document.getElementById("ws-active-dataset").textContent = matched ? matched.label : activeDataset;
    document.getElementById("ws-dataset-sub").textContent = `${dsOptions.length} datasets available in workspace`;
  } else {
    document.getElementById("ws-active-dataset").textContent = "No dataset selected";
    document.getElementById("ws-dataset-sub").textContent = "Choose or upload a CSV in Dataset Management";
  }

  if (state.jobs.length) {
    const j = state.jobs[0];
    document.getElementById("ws-last-exp").textContent = `${j.job_id} (${j.status})`;
    document.getElementById("ws-last-exp-sub").textContent = `${j.model} on ${j.dataset} · ${j.created_at}`;
  } else {
    document.getElementById("ws-last-exp").textContent = "No experiment runs";
    document.getElementById("ws-last-exp-sub").textContent = "Run a protocol in Robustness Lab";
  }

  if (state.backendError) {
    document.getElementById("ws-eval-status").textContent = "Backend unavailable";
    document.getElementById("ws-eval-sub").textContent = "Check server connection";
  } else if (!activeModel) {
    document.getElementById("ws-eval-status").textContent = "Pending (no model)";
    document.getElementById("ws-eval-sub").textContent = "Load a model to inspect metrics";
  } else if (mEval && pEval) {
    document.getElementById("ws-eval-status").textContent = `LOSO AUC ${mEval.roc_auc}`;
    document.getElementById("ws-eval-sub").textContent = `Pooled AUC ${pEval.roc_auc} · ECE ${mEval.ece}`;
  } else {
    document.getElementById("ws-eval-status").textContent = "Incomplete evaluation";
    document.getElementById("ws-eval-sub").textContent = "Run evaluation or check dataset";
  }

  // Recent predictions
  const pEl = document.getElementById("ws-recent-preds");
  if (!state.predictions.length) {
    pEl.innerHTML = `<div class="empty-box"><p>No predictions executed in this session yet.</p><button class="btn btn-secondary btn-xs" type="button" onclick="gotoView('predict')">Run Prediction</button></div>`;
  } else {
    pEl.innerHTML = `
      <div class="table-wrap">
        <table>
          <thead><tr><th>ID</th><th>Timestamp</th><th>Model</th><th>Status</th><th></th></tr></thead>
          <tbody>
            ${state.predictions
              .slice(0, 6)
              .map((p) => {
                const tag = p.status === "abstained" ? "tag-rose" : p.status === "high_uncertainty" ? "tag-warn" : "tag-ok";
                return `<tr><td class="mono">${esc(p.id)}</td><td class="mono">${esc(p.timestamp || "—")}</td><td>${esc(p.model)}</td><td><span class="tag ${tag}">${esc(p.status)}</span></td><td><button class="link-btn" onclick="viewPredictionDetails('${esc(p.id)}')">View details</button></td></tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>`;
  }

  // Recent experiments
  const eEl = document.getElementById("ws-recent-exps");
  if (!state.jobs.length) {
    eEl.innerHTML = `<div class="empty-box"><p>No experiment runs recorded in this session yet.</p><button class="btn btn-secondary btn-xs" type="button" onclick="gotoView('robustness')">Start Experiment</button></div>`;
  } else {
    eEl.innerHTML = `
      <div class="table-wrap">
        <table>
          <thead><tr><th>ID</th><th>Type</th><th>Dataset</th><th>Model</th><th>Status</th><th>Start Time</th><th></th></tr></thead>
          <tbody>
            ${state.jobs
              .slice(0, 6)
              .map((j) => {
                const tag = j.status === "completed" ? "tag-ok" : j.status === "failed" ? "tag-rose" : "tag-warn";
                return `<tr><td class="mono">${esc(j.job_id)}</td><td>${esc(j.shift_type)}</td><td>${esc(j.dataset)}</td><td>${esc(j.model)}</td><td><span class="tag ${tag}">${esc(j.status)}</span></td><td class="mono">${esc(j.created_at)}</td><td><button class="link-btn" onclick="viewExperimentResults('${esc(j.job_id)}')">View results</button></td></tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>`;
  }

  // System Activity
  const actList = ws.activity_log || [];
  document.getElementById("ws-activity").innerHTML = actList.length
    ? actList.slice(0, 8).map((a) => `<div class="log-row"><span class="mono">${esc(a.time)}</span> · <strong>${esc(a.type)}</strong> — ${esc(a.message)}</div>`).join("")
    : `<div class="empty-box"><p>No system activity logged yet.</p></div>`;

  // Pending / Diagnostic Notices + Saved Artifacts
  const notices = [...(ws.pending_ops || [])];
  if (state.backendError) {
    notices.unshift({ severity: "error", item: state.backendError });
  }
  const pendEl = document.getElementById("ws-pending");
  pendEl.innerHTML = notices.length
    ? notices.map((o) => `<div class="log-row"><span class="tag ${o.severity === "error" ? "tag-rose" : o.severity === "warn" ? "tag-warn" : ""}">${esc(o.severity)}</span> ${esc(o.item)}</div>`).join("")
    : `<div class="log-row"><span class="tag tag-ok">ok</span> All subsystems nominal.</div>`;

  const artifacts = ws.artifact_files || {};
  const artKeys = Object.keys(artifacts);
  document.getElementById("ws-artifacts").innerHTML = artKeys.length
    ? `<table>
        <thead><tr><th>Artifact CSV</th><th>State</th><th>Modified</th></tr></thead>
        <tbody>
          ${artKeys
            .map((k) => {
              const v = artifacts[k];
              return `<tr><td class="mono">${esc(k)}.csv</td><td><span class="tag ${v.exists ? "tag-ok" : "tag-warn"}">${v.exists ? "present" : "missing"}</span></td><td class="mono">${esc(v.mtime || "—")}</td></tr>`;
            })
            .join("")}
        </tbody>
      </table>`
    : `<div class="empty-box"><p>Saved evaluation artifacts unavailable until backend connects.</p></div>`;
}

/* ---------- 2. Patient Prediction ---------- */
function setFormValues(vals) {
  const form = document.getElementById("prediction-form");
  Object.entries(vals).forEach(([k, v]) => {
    const el = form.elements[k];
    if (el) el.value = v === null ? "" : String(v);
  });
}

function initPrediction() {
  const form = document.getElementById("prediction-form");
  const threshInput = document.getElementById("f-threshold");
  threshInput.addEventListener("input", () => {
    document.getElementById("f-thresh-label").textContent = Number(threshInput.value).toFixed(2);
  });

  document.getElementById("preset-high").addEventListener("click", () => {
    setFormValues({ age: 62, sex: 1, cp: 4, trestbps: 152, chol: 274, fbs: 1, restecg: 2, thalach: 118, exang: 1, oldpeak: 2.6, slope: 2, ca: 2, thal: 7 });
  });
  document.getElementById("preset-uncertain").addEventListener("click", () => {
    setFormValues({ age: 51, sex: 0, cp: 3, trestbps: 126, chol: "", fbs: "", restecg: 0, thalach: 150, exang: 0, oldpeak: 0.9, slope: "", ca: "", thal: "" });
  });
  document.getElementById("preset-low").addEventListener("click", () => {
    setFormValues({ age: 41, sex: 0, cp: 2, trestbps: 116, chol: 188, fbs: 0, restecg: 0, thalach: 174, exang: 0, oldpeak: 0.0, slope: 1, ca: 0, thal: 3 });
  });
  document.getElementById("clear-form-btn").addEventListener("click", () => {
    setFormValues({ age: "", sex: 1, cp: 1, trestbps: "", chol: "", fbs: "", restecg: "", thalach: "", exang: "", oldpeak: "", slope: "", ca: "", thal: "" });
    document.getElementById("predict-error").hidden = true;
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const errEl = document.getElementById("predict-error");
    errEl.hidden = true;

    const fd = new FormData(form);
    const numOrNull = (k) => {
      const s = (fd.get(k) || "").toString().trim();
      return s === "" ? null : Number(s);
    };

    const patient = {};
    ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"].forEach((k) => {
      patient[k] = numOrNull(k);
    });

    if (patient.age === null || Number.isNaN(patient.age) || patient.age < 18 || patient.age > 105) {
      errEl.textContent = "Validation error: Age must be between 18 and 105 years.";
      errEl.hidden = false;
      return;
    }

    document.getElementById("pred-empty").hidden = true;
    document.getElementById("pred-result").hidden = true;
    document.getElementById("pred-loading").hidden = false;
    const btn = document.getElementById("submit-predict-btn");
    btn.disabled = true;

    try {
      const res = await api("/api/predict", {
        method: "POST",
        body: JSON.stringify({
          patient,
          model: fd.get("model"),
          train_scope: fd.get("train_scope"),
          threshold: Number(fd.get("threshold")),
          rag_backend: document.getElementById("rag-backend-sel").value,
        }),
      });
      state.predictions.unshift(res);
      state.selectedPredId = res.id;
      if (state.boot?.workspace?.activity_log) {
        state.boot.workspace.activity_log.unshift({
          time: res.timestamp,
          type: "prediction",
          message: `${res.id} via ${res.model}: ${res.status}, conf=${res.confidence.toFixed(2)}.`,
        });
      }
      renderPredictionResult(res);
      renderExplainability();
      renderWorkspace();
    } catch (err) {
      errEl.textContent = err.message;
      errEl.hidden = false;
      document.getElementById("pred-empty").hidden = false;
    } finally {
      document.getElementById("pred-loading").hidden = true;
      btn.disabled = false;
    }
  });
}

function renderPredictionResult(r) {
  document.getElementById("pred-empty").hidden = true;
  document.getElementById("pred-result").hidden = false;
  document.getElementById("pred-out-id").textContent = `${r.id} · ${r.model} v${r.model_version}`;

  const banner = document.getElementById("pred-status-banner");
  const clsMap = { generated: "banner-ok", high_uncertainty: "banner-warn", abstained: "banner-error" };
  const msgMap = {
    generated: "Prediction accepted: confidence exceeds selective abstention threshold. Research prototype — not a medical diagnosis.",
    high_uncertainty: "High uncertainty flagged: elevated ensemble disagreement or missing attributes. Interpret with caution.",
    abstained: "Model abstained: confidence below threshold or excessive missing data. Refer case for human review.",
  };
  banner.className = `banner ${clsMap[r.status]}`;
  banner.textContent = msgMap[r.status];

  document.getElementById("pred-category").textContent = r.category;
  if (r.abstained) {
    document.getElementById("pred-prob").textContent = "Withheld (Abstained)";
  } else if (!r.is_calibrated) {
    document.getElementById("pred-prob").textContent = `Not calibrated (raw score ${(r.probability * 100).toFixed(1)}%)`;
  } else {
    document.getElementById("pred-prob").textContent = `${(r.probability * 100).toFixed(1)}%`;
  }
  document.getElementById("pred-cal-note").textContent = r.calibration_note;
  document.getElementById("pred-conf").textContent = `${(r.confidence * 100).toFixed(1)}% (H=${r.entropy})`;
  document.getElementById("pred-unc-meta").textContent = `Ensemble SD ${r.disagreement} · 5-NN dist ${r.nn_distance}`;
  document.getElementById("pred-gate").textContent = r.abstained ? "Abstained" : "Accepted";
  document.getElementById("pred-gate-meta").textContent = `Threshold ${(r.threshold * 100).toFixed(0)}% · Missing ${r.missing_count}/13`;

  renderDivergingShap(document.getElementById("pred-mini-shap"), r.shap, 6);

  const impBox = document.getElementById("pred-impute-box");
  if (r.imputation_report?.length) {
    impBox.hidden = false;
    document.getElementById("pred-impute-list").innerHTML = r.imputation_report
      .map((i) => `<div class="mono">• ${esc(i.label)} (${esc(i.feature)}) missing &rarr; imputed with training baseline ${i.imputed_with}</div>`)
      .join("");
  } else {
    impBox.hidden = true;
  }

  document.getElementById("pred-explanation").textContent = r.explanation;
}

function viewPredictionDetails(id) {
  const pred = state.predictions.find((p) => p.id === id);
  if (!pred) return;
  state.selectedPredId = id;
  renderPredictionResult(pred);
  gotoView("predict");
}

/* ---------- 3. Explainability ---------- */
function inspectPrediction(id) {
  state.selectedPredId = id;
  renderExplainability();
  gotoView("explainability");
}

function initExplainability() {
  document.getElementById("exp-pred-select").addEventListener("change", (e) => {
    state.selectedPredId = e.target.value;
    renderExplainability();
  });
  document.getElementById("exp-sample-btn").addEventListener("click", () => {
    gotoView("predict");
    document.getElementById("preset-high").click();
    document.getElementById("submit-predict-btn").click();
  });
}

function renderExplainability() {
  const sel = document.getElementById("exp-pred-select");
  sel.innerHTML = state.predictions.length
    ? state.predictions.map((p) => `<option value="${esc(p.id)}">${esc(p.id)} · ${esc(p.model)} (${esc(p.status)}, ${(p.confidence * 100).toFixed(0)}%)</option>`).join("")
    : `<option value="">No predictions available</option>`;

  if (!state.predictions.length) {
    document.getElementById("exp-empty").hidden = false;
    document.getElementById("exp-body").hidden = true;
    return;
  }
  document.getElementById("exp-empty").hidden = true;
  document.getElementById("exp-body").hidden = false;

  const r = state.predictions.find((p) => p.id === state.selectedPredId) || state.predictions[0];
  sel.value = r.id;

  document.getElementById("exp-method-tag").textContent = r.shap_method;
  renderDivergingShap(document.getElementById("exp-shap-chart"), r.shap, 13);

  const pos = r.shap.filter((x) => x.contribution > 0).slice(0, 3);
  const neg = r.shap.filter((x) => x.contribution < 0).slice(0, 3);
  document.getElementById("exp-summary-list").innerHTML = `
    <div class="log-row"><strong>Baseline &rarr; Prediction:</strong> Cohort baseline <span class="mono">${(r.baseline_probability * 100).toFixed(1)}%</span> &rarr; score <span class="mono">${(r.probability * 100).toFixed(1)}%</span> (${esc(r.status)}).</div>
    <div class="log-row"><strong>Positive Risk Drivers (+):</strong> ${pos.length ? pos.map((x) => `${esc(x.label)} (+${x.contribution.toFixed(3)})`).join(", ") : "None"}</div>
    <div class="log-row"><strong>Negative Risk Drivers (-):</strong> ${neg.length ? neg.map((x) => `${esc(x.label)} (${x.contribution.toFixed(3)})`).join(", ") : "None"}</div>
  `;

  const wt = state.boot?.results?.step7_weights;
  const gEl = document.getElementById("exp-global-chart");
  if (wt && wt.length) {
    const topW = [...wt].sort((a, b) => (b.llm || 0) - (a.llm || 0)).slice(0, 7);
    renderBarChart(
      gEl,
      topW.map((x) => x["Unnamed: 0"] || x.feature),
      [
        { label: "LLM Prior", color: COLORS.ink, values: topW.map((x) => Number(x.llm.toFixed(2))) },
        { label: "RF Imp", color: COLORS.accent, values: topW.map((x) => Number(x.rf.toFixed(2))) },
      ],
      { yMin: 0, yMax: 2.5 }
    );
  } else {
    gEl.innerHTML = `<div class="empty-box"><p>Global weight comparison CSV not loaded.</p></div>`;
  }

  document.getElementById("exp-table").innerHTML = `
    <table>
      <thead><tr><th>Feature</th><th>Input Value</th><th>Cohort Baseline</th><th>SHAP Contribution</th><th>LLM Weight</th></tr></thead>
      <tbody>
        ${r.shap
          .map((s) => `<tr><td><strong>${esc(s.label)}</strong> <span class="mono">${esc(s.feature)}</span></td><td>${s.value === null ? "Missing" : `${s.value} ${esc(s.unit)}`}</td><td class="mono">${s.baseline}</td><td class="mono" style="color:${s.contribution >= 0 ? COLORS.accent : COLORS.ok};">${s.contribution >= 0 ? "+" : ""}${s.contribution.toFixed(4)}</td><td class="mono">${s.llm_weight}</td></tr>`)
          .join("")}
      </tbody>
    </table>`;
}

/* ---------- 4. Robustness Lab ---------- */
function initRobustness() {
  document.getElementById("rob-start-btn").addEventListener("click", async () => {
    const btn = document.getElementById("rob-start-btn");
    btn.disabled = true;
    try {
      const job = await api("/api/robustness/start", {
        method: "POST",
        body: JSON.stringify({
          model: document.getElementById("rob-model").value,
          dataset: document.getElementById("rob-dataset").value,
          shift_type: document.getElementById("rob-shift").value,
          missing_pct: Number(document.getElementById("rob-missing").value),
          noise_std: Number(document.getElementById("rob-noise").value),
        }),
      });
      state.selectedJobId = job.job_id;
      await refreshJobs();
      if (!state.pollTimer) {
        state.pollTimer = setInterval(refreshJobs, 450);
      }
    } catch (err) {
      document.getElementById("rob-logs").textContent = `Error starting experiment: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });
}

async function refreshJobs() {
  try {
    const res = await api("/api/robustness/jobs");
    state.jobs = res.jobs || [];
    renderRobustness();
    renderWorkspace();
    const anyRunning = state.jobs.some((j) => j.status === "running");
    if (!anyRunning && state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  } catch (err) {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }
}

function viewExperimentResults(jobId) {
  state.selectedJobId = jobId;
  renderRobustness();
  gotoView("robustness");
}

function renderRobustness() {
  const dsOptions = state.boot?.datasets?.options || [];
  const dsSel = document.getElementById("rob-dataset");
  const curVal = dsSel.value || "va";
  const evalSets = dsOptions.filter((o) => o.key !== "uci_all");
  dsSel.innerHTML = evalSets.length
    ? evalSets.map((o) => `<option value="${esc(o.key)}">${esc(o.label)}</option>`).join("")
    : `<option value="">No evaluation dataset available</option>`;
  if ([...dsSel.options].some((o) => o.value === curVal)) dsSel.value = curVal;

  const selectedJob = state.jobs.find((j) => j.job_id === state.selectedJobId) || state.jobs[0];
  if (selectedJob) {
    document.getElementById("rob-job-badge").textContent = `${selectedJob.job_id} · ${selectedJob.status} (${selectedJob.progress}%)`;
    document.getElementById("rob-progress-bar").style.width = `${selectedJob.progress}%`;
    document.getElementById("rob-logs").textContent = (selectedJob.logs || []).join("\n");
  }

  const runsEl = document.getElementById("rob-runs-table");
  if (!state.jobs.length) {
    runsEl.innerHTML = `<div class="empty-box"><p>No experiment runs executed yet. Configure parameters above and click Start Experiment.</p></div>`;
  } else {
    runsEl.innerHTML = `
      <table>
        <thead><tr><th>Job</th><th>Model</th><th>Dataset</th><th>Protocol</th><th>Missing</th><th>Status</th><th>Clean AUC</th><th>Shifted AUC</th><th>Delta</th><th>Shifted F1</th><th>Shifted ECE</th><th></th></tr></thead>
        <tbody>
          ${state.jobs
            .map((j) => {
              const r = j.result;
              const tag = j.status === "completed" ? "tag-ok" : j.status === "failed" ? "tag-rose" : "tag-warn";
              return `<tr><td class="mono">${esc(j.job_id)}</td><td><strong>${esc(j.model)}</strong></td><td>${esc(j.dataset)}</td><td>${esc(j.shift_type)}</td><td>${j.missing_pct}%</td><td><span class="tag ${tag}">${esc(j.status)}</span></td><td>${r ? r.clean.roc_auc : "—"}</td><td><strong>${r ? r.shifted.roc_auc : "—"}</strong></td><td class="mono">${r ? (r.auc_delta >= 0 ? "+" : "") + r.auc_delta : "—"}</td><td>${r ? r.shifted.f1 : "—"}</td><td>${r ? r.shifted.ece : "—"}</td><td><button class="link-btn" onclick="viewExperimentResults('${esc(j.job_id)}')">Logs</button></td></tr>`;
            })
            .join("")}
        </tbody>
      </table>`;
  }

  const benchEl = document.getElementById("rob-benchmark-table");
  const ext = state.boot?.results?.step12_external;
  if (ext && ext.length) {
    const rows = ext.filter((r) => String(r.test).includes("external")).slice(0, 6);
    benchEl.innerHTML = `
      <table>
        <thead><tr><th>Feature Set</th><th>Model</th><th>External AUC</th><th>Recall</th><th>Spec.</th><th>ECE</th></tr></thead>
        <tbody>
          ${rows
            .map((r) => `<tr><td>${esc(r.feature_set)}</td><td>${esc(r.model)}</td><td>${Number(r.auc).toFixed(3)}</td><td>${Number(r.recall).toFixed(3)}</td><td>${Number(r.specificity).toFixed(3)}</td><td>${Number(r.ece).toFixed(3)}</td></tr>`)
            .join("")}
        </tbody>
      </table>`;
  } else {
    benchEl.innerHTML = `<div class="empty-box"><p>No saved external benchmark CSV available.</p></div>`;
  }
}

/* ---------- 5. Uncertainty Lab ---------- */
function initUncertainty() {
  const slider = document.getElementById("unc-threshold");
  slider.addEventListener("input", () => {
    document.getElementById("unc-thresh-val").textContent = Number(slider.value).toFixed(2);
  });
  document.getElementById("unc-recalc-btn").addEventListener("click", recalculateUncertainty);
  document.getElementById("unc-model").addEventListener("change", recalculateUncertainty);
  document.getElementById("unc-regime").addEventListener("change", recalculateUncertainty);
}

async function recalculateUncertainty() {
  const btn = document.getElementById("unc-recalc-btn");
  btn.disabled = true;
  try {
    const res = await api("/api/uncertainty/evaluate", {
      method: "POST",
      body: JSON.stringify({
        model: document.getElementById("unc-model").value,
        regime: document.getElementById("unc-regime").value,
        threshold: Number(document.getElementById("unc-threshold").value),
      }),
    });
    renderUncertainty(res);
  } catch (err) {
    showGlobalError(`Uncertainty calculation failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

function renderUncertainty(u) {
  if (!u) {
    document.getElementById("unc-accepted").textContent = "—";
    document.getElementById("unc-cov").textContent = "Pending evaluation";
    document.getElementById("unc-rejected").textContent = "—";
    document.getElementById("unc-acc").textContent = "—";
    document.getElementById("unc-gain").textContent = "Load a model and dataset";
    document.getElementById("unc-cal").textContent = "—";
    document.getElementById("unc-cal-sub").textContent = "—";
    ["unc-hist-chart", "unc-rc-chart", "unc-cal-chart"].forEach((id) => {
      document.getElementById(id).innerHTML = `<div class="empty-box"><p>No uncertainty data available yet.</p></div>`;
    });
    return;
  }

  document.getElementById("unc-thresh-val").textContent = Number(u.threshold).toFixed(2);
  document.getElementById("unc-accepted").textContent = `${u.accepted} / ${u.n}`;
  document.getElementById("unc-cov").textContent = `${(u.coverage * 100).toFixed(1)}% coverage`;
  document.getElementById("unc-rejected").textContent = String(u.rejected);
  document.getElementById("unc-acc").textContent = u.accepted_accuracy === null ? "N/A" : `${(u.accepted_accuracy * 100).toFixed(1)}% / ${(u.selective_risk * 100).toFixed(1)}%`;
  document.getElementById("unc-gain").textContent = u.accuracy_gain === null ? "No predictions accepted" : `${u.accuracy_gain >= 0 ? "+" : ""}${(u.accuracy_gain * 100).toFixed(1)} pts vs. 100% coverage`;
  document.getElementById("unc-cal").textContent = `${u.brier_full} / ${u.ece_full}`;
  document.getElementById("unc-cal-sub").textContent = u.ece_accepted !== null ? `Accepted ECE: ${u.ece_accepted} (${u.is_calibrated ? "calibrated" : "uncalibrated"})` : "—";

  renderBarChart(
    document.getElementById("unc-hist-chart"),
    u.histogram.bins.map((b) => b.split("-")[0]),
    [{ label: `${u.model} predictions`, color: COLORS.ink, values: u.histogram.counts }],
    { yMin: 0, yMax: Math.max(...u.histogram.counts, 10) }
  );

  const rcPts = u.risk_coverage_curve.filter((x) => x.accuracy !== null).map((x) => [x.coverage, x.accuracy]);
  const riskPts = u.risk_coverage_curve.filter((x) => x.selective_risk !== null).map((x) => [x.coverage, x.selective_risk]);
  renderLineChart(
    document.getElementById("unc-rc-chart"),
    [
      { label: "Selective Accuracy", color: COLORS.ok, points: rcPts, dots: true },
      { label: "Selective Risk", color: COLORS.accent, points: riskPts, dots: true },
    ],
    { xMin: 0, xMax: 1, yMin: 0, yMax: 1, xLabel: "Coverage", yLabel: "Rate" }
  );

  const calPts = u.cal_bins.map((b) => [b.pred_mean, b.obs_rate]);
  renderLineChart(
    document.getElementById("unc-cal-chart"),
    [{ label: `${u.model} Reliability`, color: COLORS.accent, points: calPts, dots: true }],
    { diagonal: true, xMin: 0, xMax: 1, yMin: 0, yMax: 1, xLabel: "Mean Predicted Prob.", yLabel: "Observed Rate" }
  );
}

/* ---------- 6. Dataset Management ---------- */
function initDatasets() {
  document.getElementById("ds-select").addEventListener("change", async (e) => {
    if (!e.target.value) return;
    try {
      const res = await api(`/api/datasets/inspect?key=${encodeURIComponent(e.target.value)}`);
      renderDatasetDetails(res);
    } catch (err) {
      const banner = document.getElementById("ds-status-banner");
      banner.className = "banner banner-error";
      banner.textContent = err.message;
      banner.hidden = false;
    }
  });

  document.getElementById("ds-set-active-btn").addEventListener("click", async () => {
    const key = document.getElementById("ds-select").value;
    if (!key) return;
    const banner = document.getElementById("ds-status-banner");
    try {
      const res = await api("/api/settings", { method: "POST", body: JSON.stringify({ active_dataset: key }) });
      if (state.boot) {
        state.boot.settings = res.settings;
        state.boot.workspace.active_dataset = key;
      }
      renderWorkspace();
      banner.className = "banner banner-ok";
      banner.textContent = `Active workspace dataset set to '${key}'.`;
      banner.hidden = false;
    } catch (err) {
      banner.className = "banner banner-error";
      banner.textContent = err.message;
      banner.hidden = false;
    }
  });

  document.getElementById("ds-upload-input").addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const banner = document.getElementById("ds-status-banner");
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const res = await api("/api/datasets/upload", {
          method: "POST",
          body: JSON.stringify({ filename: file.name, csv_text: reader.result }),
        });
        banner.className = "banner banner-ok";
        banner.textContent = `Uploaded and validated '${file.name}' (${res.rows} rows).`;
        banner.hidden = false;
        if (state.boot?.datasets?.options) {
          const opt = { key: res.key, label: `Uploaded: ${file.name} (${res.rows} rows)` };
          if (!state.boot.datasets.options.some((o) => o.key === opt.key)) {
            state.boot.datasets.options.push(opt);
          }
        }
        renderDatasetDropdowns();
        document.getElementById("ds-select").value = res.key;
        renderDatasetDetails(res);
        renderRobustness();
        renderWorkspace();
      } catch (err) {
        banner.className = "banner banner-error";
        banner.textContent = err.message;
        banner.hidden = false;
      }
      e.target.value = "";
    };
    reader.readAsText(file);
  });
}

function renderDatasetDropdowns() {
  const opts = state.boot?.datasets?.options || [];
  const sel = document.getElementById("ds-select");
  const cur = sel.value || state.boot?.workspace?.active_dataset || "uci_all";
  sel.innerHTML = opts.length
    ? opts.map((o) => `<option value="${esc(o.key)}">${esc(o.label)}</option>`).join("")
    : `<option value="">No datasets available</option>`;
  if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
}

function renderDatasetDetails(d) {
  state.currentDataset = d;
  if (!d) {
    document.getElementById("ds-title").textContent = "No dataset selected";
    document.getElementById("ds-source").textContent = "Upload a CSV or check backend connection";
    document.getElementById("ds-shape").textContent = "—";
    document.getElementById("ds-schema-status").textContent = "Pending";
    document.getElementById("ds-schema-sub").textContent = "—";
    document.getElementById("ds-target-dist").textContent = "—";
    document.getElementById("ds-schema-table").innerHTML = `<div class="empty-box"><p>No dataset loaded.</p></div>`;
    document.getElementById("ds-compare-table").innerHTML = `<div class="empty-box"><p>No cohorts loaded.</p></div>`;
    document.getElementById("ds-preview-table").innerHTML = `<div class="empty-box"><p>Upload or select a dataset to preview records.</p></div>`;
    return;
  }

  document.getElementById("ds-title").textContent = d.title;
  document.getElementById("ds-source").textContent = d.source;
  document.getElementById("ds-shape").textContent = `${d.rows} × ${d.cols}`;
  document.getElementById("ds-schema-status").textContent = d.schema_valid ? "Valid (13/13)" : "Partial / Non-UCI";
  document.getElementById("ds-schema-sub").textContent = d.schema_valid ? "All model features present" : `Missing: ${d.missing_required_cols.join(", ")}`;
  document.getElementById("ds-target-dist").textContent = d.target_dist ? `${d.target_dist.negative_0} / ${d.target_dist.positive_1}` : "Unlabeled";

  document.getElementById("ds-schema-table").innerHTML = `
    <table>
      <thead><tr><th>Column</th><th>Type</th><th>Missing</th><th>Missing %</th><th>Model Feature</th></tr></thead>
      <tbody>
        ${d.schema
          .map((c) => `<tr><td class="mono">${esc(c.column)}</td><td>${esc(c.dtype)}</td><td>${c.missing_count}</td><td>${c.missing_pct}%</td><td><span class="tag ${c.in_features ? "tag-ok" : ""}">${c.in_features ? "required" : "meta/target"}</span></td></tr>`)
          .join("")}
      </tbody>
    </table>`;

  const sites = state.boot?.datasets?.sites || [];
  document.getElementById("ds-compare-table").innerHTML = sites.length
    ? `<table>
        <thead><tr><th>UCI Cohort</th><th>Rows</th><th>Disease Rate</th><th>Avg Missing %</th></tr></thead>
        <tbody>
          ${sites
            .map((s) => `<tr><td><strong>${esc(s.site)}</strong></td><td>${s.rows}</td><td>${(s.disease_rate * 100).toFixed(1)}%</td><td>${s.missing_pct}%</td></tr>`)
            .join("")}
        </tbody>
      </table>`
    : `<div class="empty-box"><p>No cohort comparison data available.</p></div>`;

  document.getElementById("ds-logs").textContent = (d.logs || []).join("\n");

  if (!d.preview?.length) {
    document.getElementById("ds-preview-table").innerHTML = `<div class="empty-box"><p>No rows to preview.</p></div>`;
  } else {
    const cols = Object.keys(d.preview[0]);
    document.getElementById("ds-preview-table").innerHTML = `
      <table>
        <thead><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead>
        <tbody>
          ${d.preview.map((row) => `<tr>${cols.map((c) => `<td>${row[c] === null ? "<span class='mono'>NaN</span>" : esc(row[c])}</td>`).join("")}</tr>`).join("")}
        </tbody>
      </table>`;
  }
}

/* ---------- 7. Model Management ---------- */
function initModels() {
  document.getElementById("mod-inspect-sel").addEventListener("change", renderModelDiagnostics);
  document.getElementById("mod-regime-sel").addEventListener("change", renderModelDiagnostics);
  document.getElementById("mod-unload-btn").addEventListener("click", () => setActiveModel(null));
}

function renderModels() {
  const cat = state.boot?.models?.catalog || {};
  const run = state.boot?.models?.runtime || {};
  const evals = state.boot?.models?.evals?.loso_cross_site || {};
  const active = state.boot?.workspace?.active_model || null;

  const keys = Object.keys(cat);
  if (!keys.length) {
    document.getElementById("mod-registry-table").innerHTML = `<div class="empty-box"><p>Model catalog unavailable.</p></div>`;
    renderModelDiagnostics();
    return;
  }

  document.getElementById("mod-registry-table").innerHTML = `
    <table>
      <thead><tr><th>Model</th><th>Version</th><th>Family</th><th>Calibration</th><th>Runtime Status</th><th>LOSO AUC</th><th>ECE</th><th>Actions</th></tr></thead>
      <tbody>
        ${keys
          .map((k) => {
            const c = cat[k], rt = run[k] || {}, ev = evals[k];
            const isAct = k === active;
            return `<tr>
              <td><strong>${esc(c.name)}</strong> ${isAct ? "<span class='tag tag-rose'>active</span>" : ""}</td>
              <td class="mono">v${esc(c.version)}</td>
              <td>${esc(c.family)}</td>
              <td><span class="tag ${c.calibrated ? "tag-ok" : "tag-warn"}">${c.calibrated ? "calibrated" : "uncalibrated"}</span></td>
              <td class="mono">${esc(rt.status || "ready")}${rt.fit_ms ? ` (${rt.fit_ms} ms)` : ""}</td>
              <td>${ev ? ev.roc_auc : "Pending"}</td>
              <td>${ev ? ev.ece : "Pending"}</td>
              <td>
                <button class="btn btn-secondary btn-xs" onclick="trainModel('${esc(k)}', this)">Fit</button>
                <button class="btn btn-secondary btn-xs" onclick="setActiveModel('${esc(k)}')">${isAct ? "Active" : "Load"}</button>
              </td>
            </tr>`;
          })
          .join("")}
      </tbody>
    </table>`;
  renderModelDiagnostics();
}

async function trainModel(modelName, btn) {
  btn.disabled = true;
  btn.textContent = "Fitting...";
  showGlobalError(null);
  try {
    const res = await api("/api/models/train", {
      method: "POST",
      body: JSON.stringify({ model: modelName, train_scope: state.boot?.settings?.train_scope || "all" }),
    });
    if (state.boot?.models?.runtime) {
      state.boot.models.runtime[modelName] = res.meta;
    }
    renderModels();
    renderWorkspace();
  } catch (err) {
    showGlobalError(`Model training failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

async function setActiveModel(modelName) {
  showGlobalError(null);
  try {
    const res = await api("/api/settings", { method: "POST", body: JSON.stringify({ active_model: modelName }) });
    if (state.boot) {
      state.boot.settings = res.settings;
      state.boot.workspace.active_model = modelName;
      state.boot.workspace.active_model_version = modelName ? state.boot.models.catalog[modelName]?.version : null;
    }
    if (modelName) document.getElementById("f-model").value = modelName;
    renderModels();
    renderWorkspace();
  } catch (err) {
    showGlobalError(`Failed to update active model: ${err.message}`);
  }
}

function renderModelDiagnostics() {
  const mKey = document.getElementById("mod-inspect-sel").value;
  const reg = document.getElementById("mod-regime-sel").value;
  const m = state.boot?.models?.evals?.[reg]?.[mKey];
  if (!m) {
    document.getElementById("mod-cm").innerHTML = `<div class="empty-box"><p>Evaluation pending.</p></div>`;
    document.getElementById("mod-roc").innerHTML = `<div class="empty-box"><p>ROC curve pending.</p></div>`;
    document.getElementById("mod-pr").innerHTML = `<div class="empty-box"><p>PR curve pending.</p></div>`;
    return;
  }
  const [[tn, fp], [fn, tp]] = m.confusion_matrix;

  document.getElementById("mod-cm").innerHTML = `
    <div class="cm-grid">
      <div></div><div class="mono" style="text-align:center;">Pred 0</div><div class="mono" style="text-align:center;">Pred 1</div>
      <div class="mono">True 0</div>
      <div class="cm-cell cm-diag"><strong>${tn}</strong><span>TN</span></div>
      <div class="cm-cell cm-off"><strong>${fp}</strong><span>FP</span></div>
      <div class="mono">True 1</div>
      <div class="cm-cell cm-off"><strong>${fn}</strong><span>FN</span></div>
      <div class="cm-cell cm-diag"><strong>${tp}</strong><span>TP</span></div>
    </div>`;

  renderLineChart(document.getElementById("mod-roc"), [{ label: `ROC AUC ${m.roc_auc}`, color: COLORS.ink, points: m.roc_curve }], {
    diagonal: true, xLabel: "FPR", yLabel: "TPR",
  });
  renderLineChart(document.getElementById("mod-pr"), [{ label: `PR AP ${m.pr_auc}`, color: COLORS.accent, points: m.pr_curve }], {
    xLabel: "Recall", yLabel: "Precision",
  });
}

/* ---------- 8. Research Assistant ---------- */
function initAssistant() {
  document.querySelectorAll("[data-rag-q]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("rag-input").value = btn.dataset.ragQ;
      document.getElementById("rag-form").dispatchEvent(new Event("submit"));
    });
  });

  document.getElementById("rag-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = document.getElementById("rag-input");
    const q = input.value.trim();
    if (!q) return;
    input.value = "";

    const feed = document.getElementById("rag-messages");
    feed.innerHTML += `<div class="msg msg-user"><div class="msg-head">Query</div><div>${esc(q)}</div></div>`;
    const waitId = `w-${Date.now()}`;
    feed.innerHTML += `<div id="${waitId}" class="msg msg-assistant"><div class="msg-head">Retrieving...</div><div>Querying FAISS vector index...</div></div>`;
    feed.scrollTop = feed.scrollHeight;

    try {
      const res = await api("/api/rag", {
        method: "POST",
        body: JSON.stringify({
          query: q,
          backend: document.getElementById("rag-backend-sel").value,
          top_k: state.boot?.settings?.rag_top_k || 3,
        }),
      });
      if (state.boot?.rag?.history) {
        state.boot.rag.history.unshift(res);
        document.getElementById("rag-query-count").textContent = String(state.boot.rag.history.length);
      }
      document.getElementById(waitId).innerHTML = `<div class="msg-head">${esc(res.backend.toUpperCase())} + ${esc(res.vector_engine.toUpperCase())} · ${esc(res.time)}</div><div>${esc(res.answer)}</div>`;
      document.getElementById("rag-citations").innerHTML = res.sources
        .map((s) => `<div class="log-row"><div style="display:flex;justify-content:space-between;"><strong class="mono">[${esc(s.id)}]</strong><span class="tag">score ${s.score}</span></div><p style="margin-top:4px;color:${COLORS.muted};">${esc(s.text)}</p><button class="link-btn" onclick="openDoc('${esc(s.source)}')">Open ${esc(s.source)} &rarr;</button></div>`)
        .join("");
      renderRagHistory();
    } catch (err) {
      document.getElementById(waitId).innerHTML = `<div class="msg-head">Error</div><div>${esc(err.message)}</div>`;
    }
    feed.scrollTop = feed.scrollHeight;
  });
}

function renderAssistantMeta() {
  const st = state.boot?.rag?.index_status;
  if (!st) {
    document.getElementById("rag-doc-count").textContent = "0";
    document.getElementById("rag-engine-status").textContent = "Unavailable";
    document.getElementById("rag-chunk-count").textContent = "—";
    document.getElementById("rag-sbert-status").textContent = "Unknown";
    return;
  }
  document.getElementById("rag-doc-count").textContent = String(st.n_docs);
  document.getElementById("rag-engine-status").textContent = st.faiss_available ? "FAISS IndexFlatIP" : "NumPy Fallback";
  document.getElementById("rag-chunk-count").textContent = `${st.n_chunks_default} chunks (size=200)`;
  document.getElementById("rag-sbert-status").textContent = st.sbert_available ? "Installed" : "Not Installed";
  document.getElementById("rag-query-count").textContent = String((state.boot?.rag?.history || []).length);

  document.getElementById("rag-docs-list").innerHTML = (state.boot?.rag?.docs || [])
    .map((d) => `<div class="log-row" style="display:flex;justify-content:space-between;align-items:center;"><span><strong>${esc(d.name)}</strong> <span class="mono">(${d.words}w)</span></span><button class="btn btn-secondary btn-xs" onclick="openDoc('${esc(d.name)}')">Open</button></div>`)
    .join("");
  renderRagHistory();
}

function renderRagHistory() {
  const h = state.boot?.rag?.history || [];
  document.getElementById("rag-history-list").innerHTML = h.length
    ? h.slice(0, 5).map((x) => `<div class="log-row"><span class="mono">${esc(x.time)}</span> · ${esc(x.query)}</div>`).join("")
    : `<div class="log-row">No retrieval queries logged yet.</div>`;
}

async function openDoc(name) {
  document.getElementById("doc-modal-title").textContent = name;
  document.getElementById("doc-modal-content").textContent = "Loading...";
  document.getElementById("doc-modal").hidden = false;
  try {
    const res = await api(`/api/doc/${encodeURIComponent(name)}`);
    document.getElementById("doc-modal-content").textContent = res.text;
  } catch (err) {
    document.getElementById("doc-modal-content").textContent = `Failed to load document: ${err.message}`;
  }
}

/* ---------- Bootstrap ---------- */
async function bootstrap() {
  const loader = document.getElementById("global-loading");
  showGlobalError(null);
  state.backendError = null;
  loader.hidden = false;

  try {
    const payload = await api("/api/bootstrap");
    if (!payload || typeof payload !== "object" || !payload.workspace) {
      state.boot = null;
      state.backendError = "Backend schema mismatch: /api/bootstrap returned an outdated or unconfigured response (missing 'workspace'). Stop any old server process (Ctrl+C) and restart 'python ui_server.py'.";
      showGlobalError(state.backendError);
    } else {
      state.boot = payload;
      state.predictions = payload.predictions || [];
      state.jobs = payload.robustness_jobs || [];
      if (payload.workspace.active_model && document.getElementById("f-model")) {
        document.getElementById("f-model").value = payload.workspace.active_model;
      }
    }
  } catch (err) {
    state.boot = null;
    state.backendError = `Backend connection error: ${err.message}. Ensure 'python ui_server.py' is running.`;
    showGlobalError(state.backendError);
  } finally {
    renderWorkspace();
    renderExplainability();
    renderRobustness();
    renderUncertainty(state.boot?.uncertainty || null);
    renderDatasetDropdowns();
    renderDatasetDetails(state.boot?.datasets?.default_inspection || null);
    renderModels();
    renderAssistantMeta();
    loader.hidden = true;
  }
}

window.gotoView = gotoView;
window.viewPredictionDetails = viewPredictionDetails;
window.inspectPrediction = inspectPrediction;
window.viewExperimentResults = viewExperimentResults;
window.trainModel = trainModel;
window.setActiveModel = setActiveModel;
window.openDoc = openDoc;

document.addEventListener("DOMContentLoaded", () => {
  initNav();
  initPrediction();
  initExplainability();
  initRobustness();
  initUncertainty();
  initDatasets();
  initModels();
  initAssistant();
  bootstrap();
});
