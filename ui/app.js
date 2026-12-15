/* ShiftGuard — Premium Clinical ML Research Platform (React 18 + HTM) */
(function () {
  const { useState, useEffect, useMemo, useRef } = window.React;
  const { createRoot } = window.ReactDOM;
  const { html, COLORS, components } = window.SG;
  const {
    Icon,
    StatusBadge,
    EmptyState,
    SortableTable,
    SvgLineChart,
    SvgBarChart,
    ShapBarChart,
    ConfusionMatrix,
    Modal,
  } = components;

  const NAV_GROUPS = [
    {
      label: "OPERATIONS",
      items: [
        { id: "workspace", label: "Workspace", icon: "workspace" },
        { id: "predict", label: "Patient Prediction", icon: "predict" },
        { id: "explainability", label: "Explainability", icon: "explain" },
      ],
    },
    {
      label: "EVALUATION LABS",
      items: [
        { id: "robustness", label: "Robustness Lab", icon: "robust" },
        { id: "uncertainty", label: "Uncertainty Lab", icon: "uncertainty" },
        { id: "performance", label: "Model Performance", icon: "performance" },
      ],
    },
    {
      label: "RESOURCES",
      items: [
        { id: "datasets", label: "Dataset Management", icon: "dataset" },
        { id: "models", label: "Model Management", icon: "model" },
        { id: "assistant", label: "Research Assistant", icon: "assistant" },
      ],
    },
  ];

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    let data;
    try {
      data = await res.json();
    } catch {
      throw new Error(`Invalid JSON from ${url} (HTTP ${res.status})`);
    }
    if (!res.ok) throw new Error(data.error || data.detail || `HTTP ${res.status}`);
    return data;
  }

  /* ============================================================
     1. WORKSPACE
     ============================================================ */
  function WorkspacePage({ boot, backendError, predictions, jobs, onNavigate, onInspectPred, onSelectJob }) {
    const ws = boot?.workspace || {};
    const activeModel = ws.active_model || null;
    const activeDataset = ws.active_dataset || null;
    const catalog = boot?.models?.catalog || {};
    const losoEvals = boot?.models?.evals?.loso_cross_site || {};
    const pooledEvals = boot?.models?.evals?.pooled_cv || {};
    const mEval = activeModel ? losoEvals[activeModel] : null;
    const pEval = activeModel ? pooledEvals[activeModel] : null;
    const lastJob = jobs[0] || null;

    // Combine live session jobs + clearly labelled pre-computed baseline benchmark preview if session has 0 runs
    const runRows = useMemo(() => {
      if (jobs.length) {
        return jobs.map((j) => ({
          id: j.job_id,
          experiment: `${j.eval_mode} (${j.mechanism}, ${j.missing_pct}% missing)`,
          model: j.model,
          dataset: j.dataset,
          status: j.status,
          date: j.created_at,
          isSample: false,
          raw: j,
        }));
      }
      const s7 = boot?.results?.step7_summary;
      if (s7?.length) {
        return [
          {
            id: "BENCH-S7",
            experiment: "Pre-computed LOSO kernel benchmark (saved CSV)",
            model: "WeightedSVM_LLM",
            dataset: "4 UCI cohorts",
            status: "Saved CSV",
            date: ws.artifact_files?.step7_summary?.mtime || "Saved artifact",
            isSample: true,
            raw: null,
          },
        ];
      }
      return [];
    }, [jobs, boot, ws]);

    const siteMap = { cleveland: "Cleveland", hungarian: "Hungary", switzerland: "Switzerland", va: "VA Long Beach" };
    const sites = (boot?.datasets?.sites || []).map((s) => ({
      ...s,
      name: siteMap[s.site] || s.site,
      rateStr: `${(s.disease_rate * 100).toFixed(1)}%`,
      missStr: `${s.missing_pct}%`,
    }));

    return html`
      <div className="page">
        <div className="page-head">
          <div>
            <h1 className="page-title">Reliable predictions begin with reliable evaluation.</h1>
            <p className="page-sub">Monitor model configurations, inspect experiment activity and assess prediction reliability.</p>
          </div>
          <div className="head-actions">
            <button type="button" className="btn btn-secondary btn-sm" onClick=${() => onNavigate("robustness")}>Open Robustness Lab</button>
            <button type="button" className="btn btn-primary btn-sm" onClick=${() => onNavigate("predict")}>New Prediction</button>
          </div>
        </div>

        <!-- Active Configuration Ledger -->
        <div className="ledger-strip">
          <div className="ledger-cell">
            <span className="cell-label">Active Model</span>
            <span className="cell-val">${activeModel || "No model loaded"}</span>
            <span className="cell-sub">${activeModel && catalog[activeModel] ? catalog[activeModel].family : "Select in Model Management"}</span>
          </div>
          <div className="ledger-cell">
            <span className="cell-label">Model Version</span>
            <span className="cell-val mono">${activeModel ? `v${ws.active_model_version || catalog[activeModel]?.version || "1.0"}` : "—"}</span>
            <span className="cell-sub">${activeModel && catalog[activeModel]?.calibrated ? "Calibrated output" : activeModel ? "Uncalibrated" : "Pending"}</span>
          </div>
          <div className="ledger-cell">
            <span className="cell-label">Selected Dataset</span>
            <span className="cell-val">${activeDataset || "No dataset selected"}</span>
            <span className="cell-sub">${ws.dataset_rows ? `${ws.dataset_rows} UCI cohort rows` : "Select in Dataset Management"}</span>
          </div>
          <div className="ledger-cell">
            <span className="cell-label">Last Experiment</span>
            <span className="cell-val">${lastJob ? `${lastJob.job_id} · ${lastJob.status}` : "None in session"}</span>
            <span className="cell-sub">${lastJob ? `${lastJob.model} on ${lastJob.dataset}` : "Run protocol in Robustness Lab"}</span>
          </div>
          <div className="ledger-cell">
            <span className="cell-label">Evaluation Status</span>
            <span className="cell-val">${backendError ? "Backend offline" : mEval ? `LOSO AUC ${mEval.roc_auc}` : "Pending evaluation"}</span>
            <span className="cell-sub">${pEval && mEval ? `Pooled ${pEval.roc_auc} · ECE ${mEval.ece}` : "Awaiting active model"}</span>
          </div>
        </div>

        <!-- Recent Experiment Runs -->
        <div className="panel">
          <div className="panel-head">
            <div>
              <h2>Recent Experiment Runs</h2>
              <span className="cell-sub">Live Robustness Lab executions and saved benchmark reference</span>
            </div>
            <button type="button" className="link-btn" onClick=${() => onNavigate("robustness")}>Configure Experiment →</button>
          </div>
          <${SortableTable}
            columns=${[
              { key: "id", label: "Experiment ID", sortable: true, render: (r) => html`<span className="mono">${r.id}</span>` },
              { key: "experiment", label: "Experiment", sortable: true, render: (r) => html`<span>${r.experiment} ${r.isSample ? html`<${StatusBadge}>Saved CSV</${StatusBadge}>` : null}</span>` },
              { key: "model", label: "Model", sortable: true },
              { key: "dataset", label: "Dataset", sortable: true },
              {
                key: "status",
                label: "Status",
                sortable: true,
                render: (r) => html`<${StatusBadge} tone=${r.status === "completed" ? "sage" : r.status === "failed" ? "blush" : r.status === "running" ? "amber" : "neutral"}>${r.status}</${StatusBadge}>`,
              },
              { key: "date", label: "Date", sortable: true, render: (r) => html`<span className="mono">${r.date}</span>` },
              {
                key: "action",
                label: "",
                render: (r) => r.raw ? html`<button type="button" className="link-btn" onClick=${() => onSelectJob(r.raw.job_id)}>View results</button>` : html`<button type="button" className="link-btn" onClick=${() => onNavigate("performance")}>Inspect</button>`,
              },
            ]}
            rows=${runRows}
            emptyText="No experiment runs recorded yet. Launch an experiment in Robustness Lab."
          />
        </div>

        <div className="grid-2">
          <!-- Dataset Overview -->
          <div className="panel">
            <div className="panel-head">
              <h2>Dataset Overview (UCI Multi-Hospital Cohorts)</h2>
              <button type="button" className="link-btn" onClick=${() => onNavigate("datasets")}>Manage →</button>
            </div>
            <${SortableTable}
              columns=${[
                { key: "name", label: "Cohort", sortable: true },
                { key: "rows", label: "Records", sortable: true },
                { key: "rateStr", label: "CAD Rate", sortable: true, sortValue: (r) => r.disease_rate },
                { key: "missStr", label: "Missingness", sortable: true, sortValue: (r) => r.missing_pct },
              ]}
              rows=${sites}
              emptyText="UCI cohort metadata unavailable."
            />
          </div>

          <!-- Research Activity Timeline -->
          <div className="panel">
            <div className="panel-head">
              <h2>Research Activity</h2>
              <span className="mono">${(ws.activity_log || []).length} events</span>
            </div>
            ${(ws.activity_log || []).length === 0
              ? html`<${EmptyState} description="No workspace events recorded yet." />`
              : html`<div className="timeline">
                  ${(ws.activity_log || []).slice(0, 7).map((a, idx) => html`
                    <div key=${idx} className="timeline-item">
                      <div style=${{ display: "flex", justifyContent: "space-between", gap: "8px" }}>
                        <strong>${a.type}</strong>
                        <span className="mono">${a.time}</span>
                      </div>
                      <div style=${{ color: "#534F4C", marginTop: "2px" }}>${a.message}</div>
                    </div>`)}
                </div>`}
          </div>
        </div>

        ${predictions.length > 0
          ? html`<div className="panel">
              <div className="panel-head">
                <h2>Recent Prediction Activity</h2>
                <button type="button" className="link-btn" onClick=${() => onNavigate("predict")}>Patient Prediction →</button>
              </div>
              <${SortableTable}
                columns=${[
                  { key: "id", label: "Prediction ID", render: (p) => html`<span className="mono">${p.id}</span>` },
                  { key: "timestamp", label: "Timestamp", render: (p) => html`<span className="mono">${p.timestamp}</span>` },
                  { key: "model", label: "Model" },
                  { key: "status", label: "Gate", render: (p) => html`<${StatusBadge} tone=${p.status === "abstained" ? "blush" : p.status === "high_uncertainty" ? "amber" : "sage"}>${p.status}</${StatusBadge}>` },
                  { key: "action", label: "", render: (p) => html`<button type="button" className="link-btn" onClick=${() => onInspectPred(p.id)}>Explainability →</button>` },
                ]}
                rows=${predictions.slice(0, 5)}
              />
            </div>`
          : null}
      </div>`;
  }

  /* ============================================================
     2. PATIENT PREDICTION
     ============================================================ */
  const DEFAULT_PATIENT = {
    age: 58, sex: "1", trestbps: 142, chol: 248, fbs: "0", thalach: 132,
    cp: "1", restecg: "2", exang: "1", oldpeak: 2.1, slope: "2", ca: "1", thal: "7",
  };

  function PatientPredictionPage({ boot, predictions, onNewPrediction, onOpenExplain }) {
    const activeModel = boot?.workspace?.active_model || "WeightedSVM_LLM";
    const [form, setForm] = useState(DEFAULT_PATIENT);
    const [model, setModel] = useState(activeModel);
    const [trainScope, setTrainScope] = useState(boot?.settings?.train_scope || "all");
    const [threshold, setThreshold] = useState(boot?.settings?.threshold || 0.70);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(null);
    const [latest, setLatest] = useState(predictions[0] || null);

    useEffect(() => {
      if (boot?.workspace?.active_model) setModel(boot.workspace.active_model);
    }, [boot?.workspace?.active_model]);

    function updateField(k, v) {
      setForm((prev) => ({ ...prev, [k]: v }));
    }

    function applyPreset(preset) {
      setError(null);
      setForm(preset);
    }

    function clearForm() {
      setError(null);
      setForm({ age: "", sex: "1", trestbps: "", chol: "", fbs: "", thalach: "", cp: "1", restecg: "", exang: "", oldpeak: "", slope: "", ca: "", thal: "" });
    }

    async function handleSubmit(e) {
      e.preventDefault();
      setError(null);
      const ageNum = form.age === "" ? null : Number(form.age);
      if (ageNum === null || Number.isNaN(ageNum) || ageNum < 18 || ageNum > 105) {
        setError("Validation error: Age is required and must be between 18 and 105 years.");
        return;
      }

      const payloadPatient = {};
      Object.keys(DEFAULT_PATIENT).forEach((k) => {
        const raw = String(form[k] ?? "").trim();
        payloadPatient[k] = raw === "" ? null : Number(raw);
      });

      setLoading(true);
      try {
        const res = await api("/api/predict", {
          method: "POST",
          body: JSON.stringify({
            patient: payloadPatient,
            model,
            train_scope: trainScope,
            threshold: Number(threshold),
            rag_backend: boot?.settings?.rag_backend || "tfidf",
          }),
        });
        setLatest(res);
        onNewPrediction(res);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    }

    return html`
      <div className="page">
        <div className="page-head">
          <div>
            <h1 className="page-title">Patient Prediction</h1>
            <p className="page-sub">Non-diagnostic academic research prototype. Submit structured UCI clinical parameters to evaluate risk probability, uncertainty, and abstention.</p>
          </div>
          <div className="head-actions">
            <button type="button" className="btn btn-secondary btn-xs" onClick=${() => applyPreset({ age: 62, sex: "1", trestbps: 152, chol: 274, fbs: "1", thalach: 118, cp: "4", restecg: "2", exang: "1", oldpeak: 2.6, slope: "2", ca: "2", thal: "7" })}>Sample: High-Risk</button>
            <button type="button" className="btn btn-secondary btn-xs" onClick=${() => applyPreset({ age: 51, sex: "0", trestbps: 126, chol: "", fbs: "", thalach: 150, cp: "3", restecg: "0", exang: "0", oldpeak: 0.9, slope: "", ca: "", thal: "" })}>Sample: Uncertain / Missing</button>
            <button type="button" className="btn btn-secondary btn-xs" onClick=${() => applyPreset({ age: 41, sex: "0", trestbps: 116, chol: 188, fbs: "0", thalach: 174, cp: "2", restecg: "0", exang: "0", oldpeak: 0.0, slope: "1", ca: "0", thal: "3" })}>Sample: Lower-Risk</button>
          </div>
        </div>

        <div className="grid-pred">
          <form className="panel" onSubmit=${handleSubmit} noValidate>
            <div className="panel-head">
              <h2>Clinical Data Entry</h2>
              <span className="mono">Blank optional fields simulate missingness</span>
            </div>

            <div className="section-divider">Patient Information</div>
            <div className="form-grid">
              <div className="field">
                <label>Age (years) *</label>
                <input type="number" min="18" max="105" step="1" value=${form.age} onInput=${(e) => updateField("age", e.target.value)} required />
              </div>
              <div className="field">
                <label>Sex *</label>
                <select value=${form.sex} onChange=${(e) => updateField("sex", e.target.value)}>
                  <option value="1">Male (1)</option>
                  <option value="0">Female (0)</option>
                </select>
              </div>
            </div>

            <div className="section-divider">Clinical Measurements</div>
            <div className="form-grid">
              <div className="field">
                <label>Resting Blood Pressure (mmHg)</label>
                <input type="number" min="60" max="260" value=${form.trestbps} onInput=${(e) => updateField("trestbps", e.target.value)} />
              </div>
              <div className="field">
                <label>Serum Cholesterol (mg/dL)</label>
                <input type="number" min="70" max="700" value=${form.chol} onInput=${(e) => updateField("chol", e.target.value)} />
              </div>
              <div className="field">
                <label>Fasting Blood Sugar &gt; 120 mg/dL</label>
                <select value=${form.fbs} onChange=${(e) => updateField("fbs", e.target.value)}>
                  <option value="0">No (0)</option>
                  <option value="1">Yes (1)</option>
                  <option value="">Missing</option>
                </select>
              </div>
              <div className="field">
                <label>Maximum Heart Rate (bpm)</label>
                <input type="number" min="50" max="240" value=${form.thalach} onInput=${(e) => updateField("thalach", e.target.value)} />
              </div>
            </div>

            <div className="section-divider">Cardiac Indicators</div>
            <div className="form-grid">
              <div className="field">
                <label>Chest Pain Type (cp) *</label>
                <select value=${form.cp} onChange=${(e) => updateField("cp", e.target.value)}>
                  <option value="1">1 · Typical Angina</option>
                  <option value="2">2 · Atypical Angina</option>
                  <option value="3">3 · Non-anginal Pain</option>
                  <option value="4">4 · Asymptomatic</option>
                </select>
              </div>
              <div className="field">
                <label>Resting ECG (restecg)</label>
                <select value=${form.restecg} onChange=${(e) => updateField("restecg", e.target.value)}>
                  <option value="0">0 · Normal</option>
                  <option value="1">1 · ST-T Abnormality</option>
                  <option value="2">2 · LV Hypertrophy</option>
                  <option value="">Missing</option>
                </select>
              </div>
              <div className="field">
                <label>Exercise-Induced Angina (exang)</label>
                <select value=${form.exang} onChange=${(e) => updateField("exang", e.target.value)}>
                  <option value="1">Yes (1)</option>
                  <option value="0">No (0)</option>
                  <option value="">Missing</option>
                </select>
              </div>
              <div className="field">
                <label>ST Depression (oldpeak)</label>
                <input type="number" min="-3" max="8" step="0.1" value=${form.oldpeak} onInput=${(e) => updateField("oldpeak", e.target.value)} />
              </div>
              <div className="field">
                <label>ST Slope (slope)</label>
                <select value=${form.slope} onChange=${(e) => updateField("slope", e.target.value)}>
                  <option value="1">1 · Upsloping</option>
                  <option value="2">2 · Flat</option>
                  <option value="3">3 · Downsloping</option>
                  <option value="">Missing</option>
                </select>
              </div>
              <div className="field">
                <label>Major Vessels (ca)</label>
                <select value=${form.ca} onChange=${(e) => updateField("ca", e.target.value)}>
                  <option value="0">0</option><option value="1">1</option><option value="2">2</option><option value="3">3</option>
                  <option value="">Missing</option>
                </select>
              </div>
              <div className="field field-span">
                <label>Thalassemia (thal)</label>
                <select value=${form.thal} onChange=${(e) => updateField("thal", e.target.value)}>
                  <option value="3">3 · Normal</option><option value="6">6 · Fixed Defect</option><option value="7">7 · Reversible Defect</option>
                  <option value="">Missing</option>
                </select>
              </div>
            </div>

            <div className="section-divider">Model &amp; Gate Configuration</div>
            <div className="form-grid">
              <div className="field">
                <label>Model</label>
                <select value=${model} onChange=${(e) => setModel(e.target.value)}>
                  <option value="WeightedSVM_LLM">WeightedSVM_LLM (Proposed)</option>
                  <option value="LogReg">Logistic Regression</option>
                  <option value="RandomForest">Random Forest (Uncalibrated)</option>
                  <option value="SVM">RBF SVM</option>
                  <option value="NeuralNet">Compact Neural Net (Uncalibrated)</option>
                </select>
              </div>
              <div className="field">
                <label>Training Cohort</label>
                <select value=${trainScope} onChange=${(e) => setTrainScope(e.target.value)}>
                  <option value="all">All 4 UCI Sites (n=887)</option>
                  <option value="va">Leave-out VA Long Beach</option>
                  <option value="cleveland">Leave-out Cleveland</option>
                  <option value="hungarian">Leave-out Hungarian</option>
                  <option value="switzerland">Leave-out Switzerland</option>
                </select>
              </div>
              <div className="field field-span">
                <label>Abstention Confidence Threshold: <span className="mono">${Number(threshold).toFixed(2)}</span></label>
                <input type="range" min="0.50" max="0.95" step="0.01" value=${threshold} onInput=${(e) => setThreshold(e.target.value)} />
              </div>
            </div>

            ${error ? html`<div className="banner banner-blush" style=${{ marginTop: "12px" }}>${error}</div>` : null}

            <div className="form-footer">
              <span className="mono">Academic research only · Non-diagnostic</span>
              <div className="head-actions">
                <button type="button" className="btn btn-secondary btn-sm" onClick=${clearForm}>Clear form</button>
                <button type="submit" className="btn btn-primary btn-sm" disabled=${loading}>${loading ? "Computing..." : "Submit prediction"}</button>
              </div>
            </div>
          </form>

          <!-- Result & History Panel -->
          <div style=${{ display: "flex", flexDirection: "column", gap: "16px" }}>
            <div className="panel">
              <div className="panel-head">
                <h2>Prediction Result</h2>
                ${latest ? html`<span className="mono">${latest.id} · ${latest.model} v${latest.model_version}</span>` : null}
              </div>

              ${loading
                ? html`<${EmptyState} title="Running inference pipeline" description="Fitting/evaluating model, computing Monte Carlo Shapley attributions, and querying FAISS medical evidence..." />`
                : !latest
                ? html`<${EmptyState} title="No prediction executed" description="Submit patient measurements on the left to inspect calibrated probability, uncertainty, and selective abstention." />`
                : html`
                  <div>
                    <div className=${`banner ${latest.abstained ? "banner-blush" : latest.high_uncertainty ? "banner-amber" : "banner-sage"}`} style=${{ marginBottom: "12px" }}>
                      <strong>${latest.abstained ? "Abstained — Routed to Clinician Review" : latest.high_uncertainty ? "Generated with High Uncertainty" : "Prediction Generated"}</strong>
                      <${StatusBadge} tone=${latest.abstained ? "blush" : latest.high_uncertainty ? "amber" : "sage"}>${latest.status}</${StatusBadge}>
                    </div>

                    <div className="ledger-strip ledger-strip-4" style=${{ marginBottom: "12px" }}>
                      <div className="ledger-cell">
                        <span className="cell-label">Category</span>
                        <span className="cell-val" style=${{ fontSize: "13px" }}>${latest.category}</span>
                      </div>
                      <div className="ledger-cell">
                        <span className="cell-label">Probability</span>
                        <span className="cell-val">${latest.abstained ? "Withheld" : latest.is_calibrated ? `${(latest.probability * 100).toFixed(1)}%` : "Uncalibrated"}</span>
                        <span className="cell-sub">${latest.calibration_note}</span>
                      </div>
                      <div className="ledger-cell">
                        <span className="cell-label">Confidence / Entropy</span>
                        <span className="cell-val">${(latest.confidence * 100).toFixed(1)}%</span>
                        <span className="cell-sub">H=${latest.entropy} · SD=${latest.disagreement}</span>
                      </div>
                      <div className="ledger-cell">
                        <span className="cell-label">Missing Inputs</span>
                        <span className="cell-val">${latest.missing_count} / 13</span>
                        <span className="cell-sub">5-NN dist ${latest.nn_distance}</span>
                      </div>
                    </div>

                    <div style=${{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
                      <h3>Top Shapley Drivers</h3>
                      <button type="button" className="link-btn" onClick=${() => onOpenExplain(latest.id)}>Open Explainability →</button>
                    </div>
                    <${ShapBarChart} items=${latest.shap} limit=${5} />

                    <div style=${{ marginTop: "12px" }}>
                      <h3 style=${{ marginBottom: "6px" }}>Evidence Context &amp; Disclaimer</h3>
                      <pre className="pre-box">${latest.explanation}</pre>
                    </div>
                  </div>`}
            </div>

            <div className="panel">
              <div className="panel-head">
                <h2>Prediction History</h2>
                <span className="mono">${predictions.length} records</span>
              </div>
              <${SortableTable}
                columns=${[
                  { key: "id", label: "ID", render: (p) => html`<span className="mono">${p.id}</span>` },
                  { key: "model", label: "Model" },
                  { key: "status", label: "State", render: (p) => html`<${StatusBadge} tone=${p.status === "abstained" ? "blush" : p.status === "high_uncertainty" ? "amber" : "sage"}>${p.status}</${StatusBadge}>` },
                  { key: "confidence", label: "Conf.", render: (p) => `${(p.confidence * 100).toFixed(1)}%` },
                ]}
                rows=${predictions}
                onRowClick=${(p) => setLatest(p)}
                emptyText="No session predictions recorded yet."
              />
            </div>
          </div>
        </div>
      </div>`;
  }

  /* ============================================================
     3. EXPLAINABILITY
     ============================================================ */
  function ExplainabilityPage({ predictions, selectedPredId, onSelectPred, onNavigate }) {
    const active = predictions.find((p) => p.id === selectedPredId) || predictions[0] || null;

    return html`
      <div className="page">
        <div className="page-head">
          <div>
            <h1 className="page-title">Explainability</h1>
            <p className="page-sub">Inspect actual Shapley feature attributions computed from the trained model for an individual prediction.</p>
          </div>
          ${predictions.length
            ? html`<div className="head-actions">
                <select value=${active?.id || ""} onChange=${(e) => onSelectPred(e.target.value)}>
                  ${predictions.map((p) => html`<option key=${p.id} value=${p.id}>${p.id} · ${p.model} v${p.model_version} (${p.status})</option>`)}
                </select>
              </div>`
            : null}
        </div>

        <div className="banner banner-neutral">
          <span><strong>Model Association vs. Causation:</strong> Positive and negative feature contributions reflect model sensitivity relative to the cohort median/mode baseline, not biological causation.</span>
        </div>

        ${!active
          ? html`<div className="panel">
              <${EmptyState}
                title="No SHAP results available yet"
                description="Shapley attributions are computed per prediction. Submit a patient record in Patient Prediction to view actual positive and negative feature contributions."
                actionLabel="Go to Patient Prediction"
                onAction=${() => onNavigate("predict")}
              />
            </div>`
          : html`
            <div className="ledger-strip ledger-strip-4">
              <div className="ledger-cell"><span className="cell-label">Prediction ID</span><span className="cell-val mono">${active.id}</span></div>
              <div className="ledger-cell"><span className="cell-label">Model &amp; Version</span><span className="cell-val">${active.model} <span className="mono">v${active.model_version}</span></span></div>
              <div className="ledger-cell"><span className="cell-label">Prediction Context</span><span className="cell-val">${active.train_scope} (n=${active.train_rows})</span></div>
              <div className="ledger-cell"><span className="cell-label">Base → Output Score</span><span className="cell-val mono">${(active.baseline_probability * 100).toFixed(1)}% → ${(active.probability * 100).toFixed(1)}%</span></div>
            </div>

            <div className="grid-2">
              <div className="panel">
                <div className="panel-head">
                  <h2>SHAP Feature Contributions</h2>
                  <span className="mono">${active.shap_method}</span>
                </div>
                <${ShapBarChart} items=${active.shap} limit=${13} />
              </div>

              <div className="panel">
                <div className="panel-head"><h2>Individual Prediction Explanation</h2></div>
                <div style=${{ display: "flex", flexDirection: "column", gap: "8px", marginBottom: "12px" }}>
                  <div className="banner banner-neutral"><span><strong>Positive Drivers (+):</strong> ${active.shap.filter((s) => s.contribution > 0).slice(0, 3).map((s) => `${s.label} (+${s.contribution.toFixed(3)})`).join(", ") || "None"}</span></div>
                  <div className="banner banner-neutral"><span><strong>Negative Drivers (-):</strong> ${active.shap.filter((s) => s.contribution < 0).slice(0, 3).map((s) => `${s.label} (${s.contribution.toFixed(3)})`).join(", ") || "None"}</span></div>
                </div>
                <pre className="pre-box">${active.explanation}</pre>
              </div>
            </div>

            <div className="panel">
              <div className="panel-head"><h2>Feature Importance &amp; Attribution Ranking</h2></div>
              <${SortableTable}
                columns=${[
                  { key: "label", label: "Feature", sortable: true, render: (s) => html`<span><strong>${s.label}</strong> <span className="mono">${s.feature}</span></span>` },
                  { key: "value", label: "Patient Value", sortable: true, render: (s) => s.value === null ? html`<span className="mono">Missing</span>` : `${s.value} ${s.unit}` },
                  { key: "baseline", label: "Cohort Baseline", sortable: true },
                  { key: "contribution", label: "SHAP Value", sortable: true, render: (s) => html`<span className="mono" style=${{ color: s.contribution >= 0 ? "#783744" : "#2C4E39" }}>${s.contribution >= 0 ? "+" : ""}${s.contribution.toFixed(4)}</span>` },
                  { key: "abs_contribution", label: "|SHAP| Importance", sortable: true, render: (s) => html`<span className="mono">${s.abs_contribution.toFixed(4)}</span>` },
                  { key: "llm_weight", label: "LLM Kernel Prior", sortable: true },
                ]}
                rows=${active.shap}
                defaultSortKey="abs_contribution"
                filterPlaceholder="Filter attributes..."
              />
            </div>`}
      </div>`;
  }

  /* ============================================================
     4. ROBUSTNESS LAB
     ============================================================ */
  function RobustnessLabPage({ boot, jobs, selectedJobId, onSelectJob, onJobsUpdated }) {
    const [model, setModel] = useState(boot?.workspace?.active_model || "WeightedSVM_LLM");
    const [evalMode, setEvalMode] = useState("loso_all");
    const [dataset, setDataset] = useState("va");
    const [shiftType, setShiftType] = useState("missing_sim");
    const [mechanism, setMechanism] = useState("MCAR");
    const [missingPct, setMissingPct] = useState(20);
    const [noiseStd, setNoiseStd] = useState(0.5);
    const [starting, setStarting] = useState(false);

    const dsOptions = (boot?.datasets?.options || []).filter((o) => o.key !== "uci_all");
    const activeJob = jobs.find((j) => j.job_id === selectedJobId) || jobs[0] || null;

    async function startExperiment() {
      setStarting(true);
      try {
        const job = await api("/api/robustness/start", {
          method: "POST",
          body: JSON.stringify({
            model,
            eval_mode: evalMode,
            dataset: evalMode === "cross_dataset" ? "external_z_alizadeh" : dataset,
            shift_type: shiftType,
            mechanism,
            missing_pct: Number(missingPct),
            noise_std: Number(noiseStd),
          }),
        });
        onSelectJob(job.job_id);
        onJobsUpdated();
      } finally {
        setStarting(false);
      }
    }

    return html`
      <div className="page">
        <div className="page-head">
          <div>
            <h1 className="page-title">Robustness Lab</h1>
            <p className="page-sub">Configure Leave-One-Site-Out, cross-dataset, and missing-data perturbation protocols. All outputs are computed live on execution.</p>
          </div>
        </div>

        <div className="panel">
          <div className="panel-head"><h2>Experiment Configuration</h2></div>
          <div className="controls-bar">
            <div className="field">
              <label>Model</label>
              <select value=${model} onChange=${(e) => setModel(e.target.value)}>
                <option value="WeightedSVM_LLM">WeightedSVM_LLM (Proposed)</option>
                <option value="LogReg">Logistic Regression</option>
                <option value="RandomForest">Random Forest</option>
                <option value="SVM">RBF SVM</option>
                <option value="NeuralNet">Compact Neural Net</option>
              </select>
            </div>
            <div className="field">
              <label>Evaluation Mode</label>
              <select value=${evalMode} onChange=${(e) => setEvalMode(e.target.value)}>
                <option value="loso_all">Leave-One-Site-Out (All 4 Sites)</option>
                <option value="single_cohort">Single Held-Out / Uploaded Cohort</option>
                <option value="cross_dataset">Cross-Dataset (External Z-Alizadeh)</option>
              </select>
            </div>
            ${evalMode === "single_cohort"
              ? html`<div className="field">
                  <label>Dataset</label>
                  <select value=${dataset} onChange=${(e) => setDataset(e.target.value)}>
                    ${dsOptions.map((o) => html`<option key=${o.key} value=${o.key}>${o.label}</option>`)}
                  </select>
                </div>`
              : null}
            <div className="field">
              <label>Perturbation Type</label>
              <select value=${shiftType} onChange=${(e) => setShiftType(e.target.value)}>
                <option value="missing_sim">Missing-Data Simulation</option>
                <option value="gaussian_noise">Gaussian Noise Shift</option>
                <option value="combined_shift">Combined Shift + Missingness</option>
                <option value="drop_ca_thal">Drop Invasive Tests (ca, thal)</option>
                <option value="male_only">Subgroup Shift: Male Only</option>
                <option value="female_only">Subgroup Shift: Female Only</option>
              </select>
            </div>
            <div className="field">
              <label>Missingness Mechanism</label>
              <select value=${mechanism} onChange=${(e) => setMechanism(e.target.value)}>
                <option value="MCAR">MCAR (Uniform Random)</option>
                <option value="MAR">MAR (Age-Conditioned)</option>
                <option value="MNAR">MNAR (Value-Dependent)</option>
              </select>
            </div>
            <div className="field">
              <label>Missingness %</label>
              <select value=${missingPct} onChange=${(e) => setMissingPct(e.target.value)}>
                <option value="0">0%</option><option value="5">5%</option><option value="10">10%</option>
                <option value="20">20%</option><option value="30">30%</option><option value="40">40%</option>
              </select>
            </div>
            <div className="field">
              <label>Noise SD</label>
              <select value=${noiseStd} onChange=${(e) => setNoiseStd(e.target.value)}>
                <option value="0.0">0.0 SD</option><option value="0.5">0.5 SD</option><option value="1.0">1.0 SD</option>
              </select>
            </div>
            <div>
              <button type="button" className="btn btn-primary btn-sm" disabled=${starting} onClick=${startExperiment}>${starting ? "Starting..." : "Execute Experiment"}</button>
            </div>
          </div>
        </div>

        <div className="grid-2">
          <div className="panel">
            <div className="panel-head">
              <h2>Execution Progress &amp; Logs</h2>
              <span className="mono">${activeJob ? `${activeJob.job_id} · ${activeJob.status} (${activeJob.progress}%)` : "Idle"}</span>
            </div>
            <div className="progress-track"><div className="progress-fill" style=${{ width: `${activeJob ? activeJob.progress : 0}%` }}></div></div>
            <pre className="pre-box">${activeJob ? activeJob.logs.join("\n") : "Configure parameters above and click Execute Experiment."}</pre>
          </div>

          <div className="panel">
            <div className="panel-head">
              <h2>Dataset-Wise Breakdown</h2>
              <span className="mono">${activeJob ? activeJob.job_id : "—"}</span>
            </div>
            ${activeJob?.result?.dataset_wise
              ? html`<${SortableTable}
                  columns=${[
                    { key: "dataset", label: "Cohort", sortable: true },
                    { key: "n", label: "N", sortable: true },
                    { key: "clean_auc", label: "Clean AUC", render: (d) => d.clean.roc_auc },
                    { key: "sh_auc", label: "Shifted AUC", render: (d) => html`<strong>${d.shifted.roc_auc}</strong>` },
                    { key: "sh_acc", label: "Shifted Acc", render: (d) => d.shifted.accuracy },
                    { key: "sh_ece", label: "Shifted ECE", render: (d) => d.shifted.ece },
                  ]}
                  rows=${activeJob.result.dataset_wise}
                />`
              : html`<${EmptyState} description="Run an experiment to inspect cohort-level clean vs. shifted discrimination and calibration." />`}
          </div>
        </div>

        <div className="panel">
          <div className="panel-head"><h2>Evaluation Comparison (Session Runs)</h2></div>
          <${SortableTable}
            columns=${[
              { key: "job_id", label: "ID", sortable: true, render: (j) => html`<span className="mono">${j.job_id}</span>` },
              { key: "model", label: "Model", sortable: true },
              { key: "eval_mode", label: "Mode", sortable: true },
              { key: "mechanism", label: "Mech.", sortable: true },
              { key: "missing_pct", label: "Miss %", sortable: true, render: (j) => `${j.missing_pct}%` },
              { key: "status", label: "Status", sortable: true, render: (j) => html`<${StatusBadge} tone=${j.status === "completed" ? "sage" : j.status === "failed" ? "blush" : "amber"}>${j.status}</${StatusBadge}>` },
              { key: "roc_auc", label: "Shifted AUC", sortable: true, sortValue: (j) => j.result?.shifted?.roc_auc, render: (j) => j.result ? html`<strong>${j.result.shifted.roc_auc}</strong>` : "—" },
              { key: "accuracy", label: "Acc", render: (j) => j.result ? j.result.shifted.accuracy : "—" },
              { key: "precision", label: "Prec", render: (j) => j.result ? j.result.shifted.precision : "—" },
              { key: "recall", label: "Recall", render: (j) => j.result ? j.result.shifted.recall : "—" },
              { key: "f1", label: "F1", render: (j) => j.result ? j.result.shifted.f1 : "—" },
              { key: "ece", label: "ECE", render: (j) => j.result ? j.result.shifted.ece : "—" },
            ]}
            rows=${jobs}
            onRowClick=${(j) => onSelectJob(j.job_id)}
            emptyText="No robustness runs executed in this session yet."
          />
        </div>
      </div>`;
  }

  /* ============================================================
     5. UNCERTAINTY LAB
     ============================================================ */
  function UncertaintyLabPage({ boot }) {
    const [model, setModel] = useState(boot?.workspace?.active_model || "WeightedSVM_LLM");
    const [regime, setRegime] = useState("loso_cross_site");
    const [threshold, setThreshold] = useState(boot?.settings?.threshold || 0.70);
    const [data, setData] = useState(boot?.uncertainty || null);
    const [loading, setLoading] = useState(false);

    async function recalc(m = model, r = regime, t = threshold) {
      setLoading(true);
      try {
        const res = await api("/api/uncertainty/evaluate", {
          method: "POST",
          body: JSON.stringify({ model: m, regime: r, threshold: Number(t) }),
        });
        setData(res);
      } finally {
        setLoading(false);
      }
    }

    return html`
      <div className="page">
        <div className="page-head">
          <div>
            <h1 className="page-title">Uncertainty Lab</h1>
            <p className="page-sub">Inspect confidence distributions, calibration (ECE / Brier), and selective prediction risk–coverage tradeoffs.</p>
          </div>
        </div>

        <div className="panel">
          <div className="controls-bar">
            <div className="field">
              <label>Model</label>
              <select value=${model} onChange=${(e) => { setModel(e.target.value); recalc(e.target.value, regime, threshold); }}>
                <option value="WeightedSVM_LLM">WeightedSVM_LLM</option>
                <option value="LogReg">Logistic Regression</option>
                <option value="RandomForest">Random Forest</option>
                <option value="SVM">RBF SVM</option>
                <option value="NeuralNet">Compact Neural Net</option>
              </select>
            </div>
            <div className="field">
              <label>Validation Regime</label>
              <select value=${regime} onChange=${(e) => { setRegime(e.target.value); recalc(model, e.target.value, threshold); }}>
                <option value="loso_cross_site">Leave-One-Site-Out (Cross-Site)</option>
                <option value="pooled_cv">Pooled 5-Fold Stratified CV</option>
              </select>
            </div>
            <div className="field field-grow">
              <label>Abstention Threshold: <span className="mono">${Number(threshold).toFixed(2)}</span></label>
              <input type="range" min="0.50" max="0.95" step="0.01" value=${threshold} onInput=${(e) => setThreshold(e.target.value)} />
            </div>
            <button type="button" className="btn btn-primary btn-sm" disabled=${loading} onClick=${() => recalc()}>${loading ? "Calculating..." : "Apply Threshold"}</button>
          </div>
        </div>

        ${!data
          ? html`<div className="panel"><${EmptyState} description="Uncertainty metrics unavailable. Ensure backend dataset and models are loaded." /></div>`
          : html`
            <div className="ledger-strip ledger-strip-4">
              <div className="ledger-cell"><span className="cell-label">Accepted Predictions</span><span className="cell-val">${data.accepted} / ${data.n}</span><span className="cell-sub">${(data.coverage * 100).toFixed(1)}% coverage</span></div>
              <div className="ledger-cell"><span className="cell-label">Rejected / Abstained</span><span className="cell-val">${data.rejected}</span><span className="cell-sub">Referred for human review</span></div>
              <div className="ledger-cell"><span className="cell-label">Accepted Accuracy / Risk</span><span className="cell-val">${data.accepted_accuracy === null ? "N/A" : `${(data.accepted_accuracy * 100).toFixed(1)}% / ${(data.selective_risk * 100).toFixed(1)}%`}</span><span className="cell-sub">${data.accuracy_gain === null ? "0 accepted" : `${data.accuracy_gain >= 0 ? "+" : ""}${(data.accuracy_gain * 100).toFixed(1)} pts vs. 100%`}</span></div>
              <div className="ledger-cell"><span className="cell-label">Brier Score / ECE</span><span className="cell-val">${data.brier_full} / ${data.ece_full}</span><span className="cell-sub">${data.ece_accepted !== null ? `Accepted ECE: ${data.ece_accepted}` : "—"}</span></div>
            </div>

            <div className="grid-3">
              <div className="panel">
                <div className="panel-head"><h2>Confidence Distribution</h2></div>
                <${SvgBarChart}
                  labels=${data.histogram.bins.map((b) => b.split("-")[0])}
                  series=${[{ label: `${data.model} count`, color: COLORS.charcoal, values: data.histogram.counts }]}
                  yMin=${0}
                  yMax=${Math.max(...data.histogram.counts, 10)}
                />
              </div>
              <div className="panel">
                <div className="panel-head"><h2>Risk–Coverage Curve</h2></div>
                <${SvgLineChart}
                  series=${[
                    { label: "Selective Accuracy", color: COLORS.sage, points: data.risk_coverage_curve.filter((x) => x.accuracy !== null).map((x) => [x.coverage, x.accuracy]), dots: true },
                    { label: "Selective Risk", color: COLORS.burgundy, points: data.risk_coverage_curve.filter((x) => x.selective_risk !== null).map((x) => [x.coverage, x.selective_risk]), dots: true },
                  ]}
                  xLabel="Coverage"
                  yLabel="Rate"
                />
              </div>
              <div className="panel">
                <div className="panel-head"><h2>Calibration Assessment</h2></div>
                <${SvgLineChart}
                  series=${[{ label: `${data.model} Reliability`, color: COLORS.burgundy, points: data.cal_bins.map((b) => [b.pred_mean, b.obs_rate]), dots: true }]}
                  diagonal=${true}
                  xLabel="Predicted Prob."
                  yLabel="Observed Rate"
                />
              </div>
            </div>`}
      </div>`;
  }

  /* ============================================================
     6. MODEL PERFORMANCE
     ============================================================ */
  function ModelPerformancePage({ boot }) {
    const [tab, setTab] = useState("comparison");
    const [selectedModel, setSelectedModel] = useState("WeightedSVM_LLM");
    const pooled = boot?.models?.evals?.pooled_cv || {};
    const loso = boot?.models?.evals?.loso_cross_site || {};
    const external = boot?.results?.step12_external || [];
    const runtime = boot?.models?.runtime || {};

    const compareRows = ["LogReg", "RandomForest", "SVM", "WeightedSVM_LLM", "NeuralNet"]
      .filter((k) => pooled[k] && loso[k])
      .map((k) => ({
        model: k,
        pooled_auc: pooled[k].roc_auc,
        loso_auc: loso[k].roc_auc,
        loso_acc: loso[k].balanced_accuracy,
        loso_f1: loso[k].f1,
        pooled_ece: pooled[k].ece,
        loso_ece: loso[k].ece,
        loso_brier: loso[k].brier,
      }));

    const activeRegime = tab === "pooled" ? pooled : loso;
    const inspectObj = activeRegime[selectedModel];

    return html`
      <div className="page">
        <div className="page-head">
          <div>
            <h1 className="page-title">Model Performance</h1>
            <p className="page-sub">Measured comparison of Logistic Regression, Random Forest, RBF SVM, and Proposed Weighted SVM across validation regimes.</p>
          </div>
        </div>

        <div className="panel">
          <div className="tabs">
            ${[
              ["comparison", "Model Comparison"],
              ["pooled", "Pooled Validation"],
              ["cross_site", "Cross-Site Validation"],
              ["external", "External Cohort"],
              ["calibration", "Calibration Performance"],
              ["history", "Evaluation History"],
            ].map(([id, lbl]) => html`
              <button key=${id} type="button" className=${`tab-btn ${tab === id ? "active" : ""}`} onClick=${() => setTab(id)}>${lbl}</button>`)}
          </div>

          ${tab === "comparison"
            ? html`<${SortableTable}
                columns=${[
                  { key: "model", label: "Model", sortable: true, render: (r) => html`<strong>${r.model}</strong>` },
                  { key: "pooled_auc", label: "Pooled AUC", sortable: true },
                  { key: "loso_auc", label: "Cross-Site AUC", sortable: true },
                  { key: "loso_acc", label: "Cross-Site Bal. Acc", sortable: true },
                  { key: "loso_f1", label: "Cross-Site F1", sortable: true },
                  { key: "pooled_ece", label: "Pooled ECE", sortable: true },
                  { key: "loso_ece", label: "Cross-Site ECE", sortable: true },
                  { key: "loso_brier", label: "Cross-Site Brier", sortable: true },
                ]}
                rows=${compareRows}
                defaultSortKey="loso_auc"
                emptyText="Model evaluation metrics pending."
              />`
            : null}

          ${tab === "pooled" || tab === "cross_site"
            ? html`
              <div>
                <div className="controls-bar" style=${{ marginBottom: "14px" }}>
                  <div className="field">
                    <label>Inspect Model Diagnostics (${tab === "pooled" ? "Pooled 5-Fold CV" : "Leave-One-Site-Out"})</label>
                    <select value=${selectedModel} onChange=${(e) => setSelectedModel(e.target.value)}>
                      <option value="WeightedSVM_LLM">Proposed Weighted SVM</option>
                      <option value="LogReg">Logistic Regression</option>
                      <option value="RandomForest">Random Forest</option>
                      <option value="SVM">RBF SVM</option>
                      <option value="NeuralNet">Compact Neural Net</option>
                    </select>
                  </div>
                </div>
                ${!inspectObj
                  ? html`<${EmptyState} description="Evaluation pending." />`
                  : html`<div className="grid-3">
                      <div className="panel">
                        <div className="panel-head"><h3>Confusion Matrix</h3></div>
                        <${ConfusionMatrix} matrix=${inspectObj.confusion_matrix} />
                      </div>
                      <div className="panel">
                        <div className="panel-head"><h3>ROC Curve</h3></div>
                        <${SvgLineChart} series=${[{ label: `AUC ${inspectObj.roc_auc}`, color: COLORS.charcoal, points: inspectObj.roc_curve }]} diagonal=${true} xLabel="FPR" yLabel="TPR" />
                      </div>
                      <div className="panel">
                        <div className="panel-head"><h3>Precision–Recall</h3></div>
                        <${SvgLineChart} series=${[{ label: `AP ${inspectObj.pr_auc}`, color: COLORS.burgundy, points: inspectObj.pr_curve }]} xLabel="Recall" yLabel="Precision" />
                      </div>
                    </div>`}
              </div>`
            : null}

          ${tab === "external"
            ? html`<${SortableTable}
                columns=${[
                  { key: "feature_set", label: "Feature Set", sortable: true },
                  { key: "model", label: "Model", sortable: true },
                  { key: "test", label: "Cohort", sortable: true },
                  { key: "auc", label: "ROC-AUC", sortable: true, render: (r) => r.auc != null ? Number(r.auc).toFixed(3) : "—" },
                  { key: "recall", label: "Recall", sortable: true, render: (r) => r.recall != null ? Number(r.recall).toFixed(3) : "—" },
                  { key: "specificity", label: "Specificity", sortable: true, render: (r) => r.specificity != null ? Number(r.specificity).toFixed(3) : "—" },
                  { key: "ece", label: "ECE", sortable: true, render: (r) => r.ece != null ? Number(r.ece).toFixed(3) : "—" },
                ]}
                rows=${external}
                filterPlaceholder="Filter external validation..."
                emptyText="Saved external evaluation CSV (step12_external.csv) not found."
              />`
            : null}

          ${tab === "calibration"
            ? html`<div className="grid-2">
                <${SortableTable}
                  columns=${[
                    { key: "model", label: "Model", sortable: true },
                    { key: "pooled_ece", label: "Pooled ECE", sortable: true },
                    { key: "loso_ece", label: "Cross-Site ECE", sortable: true },
                    { key: "loso_brier", label: "Cross-Site Brier", sortable: true },
                  ]}
                  rows=${compareRows}
                />
                <div className="panel">
                  <div className="panel-head"><h3>WeightedSVM_LLM Cross-Site Reliability</h3></div>
                  ${loso.WeightedSVM_LLM
                    ? html`<${SvgLineChart} series=${[{ label: "Observed vs. Predicted", color: COLORS.burgundy, points: loso.WeightedSVM_LLM.cal_bins.map((b) => [b.pred_mean, b.obs_rate]), dots: true }]} diagonal=${true} xLabel="Mean Predicted" yLabel="Observed Positive" />`
                    : html`<${EmptyState} description="Calibration bins unavailable." />`}
                </div>
              </div>`
            : null}

          ${tab === "history"
            ? html`<${SortableTable}
                columns=${[
                  { key: "model", label: "Model" },
                  { key: "status", label: "Runtime Status", render: (r) => html`<${StatusBadge} tone=${r.status === "fitted" ? "sage" : "neutral"}>${r.status}</${StatusBadge}>` },
                  { key: "last_trained", label: "Last Fitted", render: (r) => html`<span className="mono">${r.last_trained || "On-demand"}</span>` },
                  { key: "fit_ms", label: "Fit Time", render: (r) => r.fit_ms ? `${r.fit_ms} ms` : "—" },
                ]}
                rows=${Object.entries(runtime).map(([k, v]) => ({ model: k, ...v }))}
              />`
            : null}
        </div>
      </div>`;
  }

  /* ============================================================
     7. DATASET MANAGEMENT
     ============================================================ */
  function DatasetManagementPage({ boot, onDatasetActivated, onDatasetUploaded }) {
    const options = boot?.datasets?.options || [];
    const [selectedKey, setSelectedKey] = useState(boot?.workspace?.active_dataset || "uci_all");
    const [detail, setDetail] = useState(boot?.datasets?.default_inspection || null);
    const [banner, setBanner] = useState(null);
    const fileInputRef = useRef(null);

    async function inspect(key) {
      setSelectedKey(key);
      try {
        const res = await api(`/api/datasets/inspect?key=${encodeURIComponent(key)}`);
        setDetail(res);
      } catch (err) {
        setBanner({ tone: "blush", text: err.message });
      }
    }

    async function activateDataset() {
      try {
        await api("/api/settings", { method: "POST", body: JSON.stringify({ active_dataset: selectedKey }) });
        setBanner({ tone: "sage", text: `Selected '${selectedKey}' as active workspace dataset.` });
        onDatasetActivated(selectedKey);
      } catch (err) {
        setBanner({ tone: "blush", text: err.message });
      }
    }

    function handleUpload(e) {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = async () => {
        try {
          const res = await api("/api/datasets/upload", {
            method: "POST",
            body: JSON.stringify({ filename: file.name, csv_text: reader.result }),
          });
          setDetail(res);
          setSelectedKey(res.key);
          setBanner({ tone: "sage", text: `Uploaded and validated '${file.name}' (${res.rows} rows).` });
          onDatasetUploaded({ key: res.key, label: `Uploaded: ${file.name} (${res.rows} rows)` });
        } catch (err) {
          setBanner({ tone: "blush", text: err.message });
        }
        e.target.value = "";
      };
      reader.readAsText(file);
    }

    const previewCols = detail?.preview?.length ? Object.keys(detail.preview[0]) : [];

    return html`
      <div className="page">
        <div className="page-head">
          <div>
            <h1 className="page-title">Dataset Management</h1>
            <p className="page-sub">Upload CSV cohorts, inspect feature compatibility, analyze missing values, and preview patient records.</p>
          </div>
          <div className="head-actions">
            <select value=${selectedKey} onChange=${(e) => inspect(e.target.value)}>
              ${options.map((o) => html`<option key=${o.key} value=${o.key}>${o.label}</option>`)}
            </select>
            <button type="button" className="btn btn-secondary btn-sm" onClick=${activateDataset}>Set Active Cohort</button>
            <button type="button" className="btn btn-primary btn-sm" onClick=${() => fileInputRef.current?.click()}>Upload CSV</button>
            <input ref=${fileInputRef} type="file" accept=".csv" hidden onChange=${handleUpload} />
          </div>
        </div>

        ${banner ? html`<div className=${`banner banner-${banner.tone}`}><span>${banner.text}</span><button type="button" className="link-btn" onClick=${() => setBanner(null)}>Dismiss</button></div>` : null}

        ${!detail
          ? html`<div className="panel"><${EmptyState} description="No dataset loaded or backend disconnected." /></div>`
          : html`
            <div className="ledger-strip ledger-strip-4">
              <div className="ledger-cell"><span className="cell-label">Dataset</span><span className="cell-val">${detail.title}</span><span className="cell-sub">${detail.source}</span></div>
              <div className="ledger-cell"><span className="cell-label">Dimensions</span><span className="cell-val mono">${detail.rows} × ${detail.cols}</span><span className="cell-sub">Records × Columns</span></div>
              <div className="ledger-cell"><span className="cell-label">Feature Compatibility</span><span className="cell-val">${detail.schema_valid ? "Compatible (13/13)" : "Partial Schema"}</span><span className="cell-sub">${detail.schema_valid ? "All clinical inputs present" : `Missing: ${detail.missing_required_cols.join(", ")}`}</span></div>
              <div className="ledger-cell"><span className="cell-label">Target Distribution</span><span className="cell-val">${detail.target_dist ? `${detail.target_dist.negative_0} (0) / ${detail.target_dist.positive_1} (1)` : "Unlabeled"}</span><span className="cell-sub">Negative / Positive CAD</span></div>
            </div>

            <div className="grid-2">
              <div className="panel">
                <div className="panel-head"><h2>Schema, Data Types &amp; Missingness</h2></div>
                <${SortableTable}
                  columns=${[
                    { key: "column", label: "Column", sortable: true, render: (c) => html`<span className="mono">${c.column}</span>` },
                    { key: "dtype", label: "Type", sortable: true },
                    { key: "missing_count", label: "Missing", sortable: true },
                    { key: "missing_pct", label: "Missing %", sortable: true, render: (c) => `${c.missing_pct}%` },
                    { key: "in_features", label: "Compatibility", sortable: true, render: (c) => html`<${StatusBadge} tone=${c.in_features ? "sage" : "neutral"}>${c.in_features ? "model input" : "meta/target"}</${StatusBadge}>` },
                  ]}
                  rows=${detail.schema}
                  filterPlaceholder="Filter columns..."
                />
              </div>

              <div className="panel">
                <div className="panel-head"><h2>Data-Processing Logs</h2></div>
                <pre className="pre-box">${(detail.logs || []).join("\n")}</pre>
              </div>
            </div>

            <div className="panel">
              <div className="panel-head"><h2>Dataset Preview (First 20 Records)</h2></div>
              ${previewCols.length === 0
                ? html`<${EmptyState} description="No records available to preview." />`
                : html`<div className="table-wrap">
                    <table>
                      <thead><tr>${previewCols.map((c) => html`<th key=${c}>${c}</th>`)}</tr></thead>
                      <tbody>
                        ${detail.preview.map((row, i) => html`
                          <tr key=${i}>${previewCols.map((c) => html`<td key=${c}>${row[c] === null ? html`<span className="mono">NaN</span>` : String(row[c])}</td>`)}</tr>`)}
                      </tbody>
                    </table>
                  </div>`}
            </div>`}
      </div>`;
  }

  /* ============================================================
     8. MODEL MANAGEMENT
     ============================================================ */
  function ModelManagementPage({ boot, onModelLoaded, onModelFitted }) {
    const catalog = boot?.models?.catalog || {};
    const runtime = boot?.models?.runtime || {};
    const evals = boot?.models?.evals?.loso_cross_site || {};
    const activeModel = boot?.workspace?.active_model || null;
    const [busyModel, setBusyModel] = useState(null);
    const [notice, setNotice] = useState(null);

    const rows = Object.keys(catalog).map((k) => {
      const rt = runtime[k] || {};
      const ev = evals[k];
      let stage = "Registered";
      if (k === activeModel) stage = "Loaded (Active)";
      else if (rt.status === "fitted") stage = "Loaded";
      else if (ev) stage = "Evaluated";
      return {
        key: k,
        ...catalog[k],
        rt,
        ev,
        stage,
      };
    });

    async function fitModel(key) {
      setBusyModel(key);
      setNotice(null);
      try {
        const res = await api("/api/models/train", {
          method: "POST",
          body: JSON.stringify({ model: key, train_scope: boot?.settings?.train_scope || "all" }),
        });
        setNotice({ tone: "sage", text: `Fitted ${key} in ${res.meta.fit_ms} ms (n=${res.meta.train_rows}).` });
        onModelFitted(key, res.meta);
      } catch (err) {
        setNotice({ tone: "blush", text: err.message });
      } finally {
        setBusyModel(null);
      }
    }

    async function selectModel(key) {
      setNotice(null);
      try {
        await api("/api/settings", { method: "POST", body: JSON.stringify({ active_model: key }) });
        setNotice({ tone: "sage", text: key ? `Active model set to ${key}.` : "Unloaded active model." });
        onModelLoaded(key);
      } catch (err) {
        setNotice({ tone: "blush", text: err.message });
      }
    }

    return html`
      <div className="page">
        <div className="page-head">
          <div>
            <h1 className="page-title">Model Management</h1>
            <p className="page-sub">Manage registered, loaded, and evaluated models, inspect pipeline configurations, and fit estimators.</p>
          </div>
          <div className="head-actions">
            <button type="button" className="btn btn-secondary btn-sm" onClick=${() => selectModel(null)}>Unload Active Model</button>
          </div>
        </div>

        ${notice ? html`<div className=${`banner banner-${notice.tone}`}><span>${notice.text}</span><button type="button" className="link-btn" onClick=${() => setNotice(null)}>Dismiss</button></div>` : null}

        <div className="panel">
          <div className="panel-head"><h2>Available Model Registry</h2></div>
          <${SortableTable}
            columns=${[
              { key: "name", label: "Model", sortable: true, render: (r) => html`<strong>${r.name}</strong>` },
              { key: "version", label: "Version", sortable: true, render: (r) => html`<span className="mono">v${r.version}</span>` },
              { key: "stage", label: "Lifecycle State", sortable: true, render: (r) => html`<${StatusBadge} tone=${r.key === activeModel ? "blush" : r.rt.status === "fitted" ? "sage" : "neutral"}>${r.stage}</${StatusBadge}>` },
              { key: "calibrated", label: "Calibration", render: (r) => html`<${StatusBadge} tone=${r.calibrated ? "sage" : "amber"}>${r.calibrated ? "calibrated" : "uncalibrated"}</${StatusBadge}>` },
              { key: "config", label: "Configuration" },
              { key: "fit", label: "Training Metadata", render: (r) => html`<span className="mono">${r.rt.last_trained ? `${r.rt.fit_ms} ms (${r.rt.train_scope})` : "On-demand fit"}</span>` },
              { key: "auc", label: "LOSO AUC", render: (r) => r.ev ? r.ev.roc_auc : "Pending" },
              {
                key: "actions",
                label: "Actions",
                render: (r) => html`<div className="head-actions">
                  <button type="button" className="btn btn-secondary btn-xs" disabled=${busyModel === r.key} onClick=${() => fitModel(r.key)}>${busyModel === r.key ? "Fitting..." : "Fit"}</button>
                  <button type="button" className="btn btn-primary btn-xs" disabled=${r.key === activeModel} onClick=${() => selectModel(r.key)}>${r.key === activeModel ? "Loaded" : "Load"}</button>
                </div>`,
              },
            ]}
            rows=${rows}
          />
        </div>
      </div>`;
  }

  /* ============================================================
     9. RESEARCH ASSISTANT
     ============================================================ */
  function ResearchAssistantPage({ boot, onOpenDoc }) {
    const idxStatus = boot?.rag?.index_status;
    const docs = boot?.rag?.docs || [];
    const [backend, setBackend] = useState(boot?.settings?.rag_backend || "tfidf");
    const [input, setInput] = useState("");
    const [messages, setMessages] = useState([
      {
        role: "assistant",
        meta: "ShiftGuard Literature Workspace · Non-Diagnostic",
        text: "Ask a cardiovascular research question. Responses retrieve and cite passages strictly from indexed medical reference documents.",
      },
    ]);
    const [citations, setCitations] = useState([]);
    const [history, setHistory] = useState(boot?.rag?.history || []);
    const [loading, setLoading] = useState(false);

    async function submitQuery(qText) {
      const q = qText.trim();
      if (!q || loading) return;
      setInput("");
      setMessages((m) => [...m, { role: "user", meta: "Researcher Query", text: q }]);
      setLoading(true);
      try {
        const res = await api("/api/rag", {
          method: "POST",
          body: JSON.stringify({ query: q, backend, top_k: boot?.settings?.rag_top_k || 3 }),
        });
        setMessages((m) => [
          ...m,
          { role: "assistant", meta: `${res.backend.toUpperCase()} + ${res.vector_engine.toUpperCase()} · ${res.time}`, text: res.answer },
        ]);
        setCitations(res.sources || []);
        setHistory((h) => [res, ...h]);
      } catch (err) {
        setMessages((m) => [...m, { role: "assistant", meta: "Retrieval Error", text: err.message }]);
      } finally {
        setLoading(false);
      }
    }

    return html`
      <div className="page">
        <div className="page-head">
          <div>
            <h1 className="page-title">Research Assistant</h1>
            <p className="page-sub">Evidence-grounded medical literature retrieval backed by FAISS. Strictly separate from clinical risk prediction.</p>
          </div>
          <div className="head-actions">
            <select value=${backend} onChange=${(e) => setBackend(e.target.value)}>
              <option value="tfidf">TF-IDF + FAISS</option>
              <option value="sbert" disabled=${!idxStatus?.sbert_available}>SBERT + FAISS ${idxStatus?.sbert_available ? "" : "(not installed)"}</option>
            </select>
          </div>
        </div>

        <div className="ledger-strip ledger-strip-4">
          <div className="ledger-cell"><span className="cell-label">Knowledge Base</span><span className="cell-val">${idxStatus?.n_docs ?? 0} Documents</span><span className="cell-sub">CDC, HHS, MedlinePlus</span></div>
          <div className="ledger-cell"><span className="cell-label">FAISS Index Status</span><span className="cell-val">${idxStatus?.faiss_available ? "Active (IndexFlatIP)" : "NumPy Fallback"}</span><span className="cell-sub">${idxStatus?.n_chunks_default ?? 0} indexed chunks</span></div>
          <div className="ledger-cell"><span className="cell-label">Dense Embeddings</span><span className="cell-val">${idxStatus?.sbert_available ? "SBERT Ready" : "Pending"}</span><span className="cell-sub">all-MiniLM-L6-v2</span></div>
          <div className="ledger-cell"><span className="cell-label">Retrieval History</span><span className="cell-val">${history.length} Queries</span><span className="cell-sub">Session audit log</span></div>
        </div>

        <div className="grid-7-5">
          <div className="panel chat-box">
            <div className="chip-row">
              ${[
                "Why are cholesterol and resting blood pressure relevant to cardiovascular risk?",
                "What is the difference between stable and unstable angina?",
                "How does diabetes affect heart disease risk?",
              ].map((q) => html`<button key=${q} type="button" className="chip" onClick=${() => submitQuery(q)}>${q}</button>`)}
            </div>

            <div className="chat-feed">
              ${messages.map((m, i) => html`
                <div key=${i} className=${`chat-msg ${m.role}`}>
                  <div className="mono" style=${{ marginBottom: "4px" }}>${m.meta}</div>
                  <div>${m.text}</div>
                </div>`)}
              ${loading ? html`<div className="chat-msg assistant"><span className="mono">Querying FAISS vector index...</span></div>` : null}
            </div>

            <form className="chat-input-row" onSubmit=${(e) => { e.preventDefault(); submitQuery(input); }}>
              <input type="text" value=${input} onInput=${(e) => setInput(e.target.value)} placeholder="Ask a question about indexed cardiovascular literature..." />
              <button type="submit" className="btn btn-primary btn-sm" disabled=${loading}>Retrieve</button>
            </form>
          </div>

          <div style=${{ display: "flex", flexDirection: "column", gap: "16px" }}>
            <div className="panel">
              <div className="panel-head"><h2>Retrieved Passages &amp; Citations</h2></div>
              ${citations.length === 0
                ? html`<${EmptyState} description="Submit a query to view retrieved source passages and similarity scores." />`
                : html`<div style=${{ display: "flex", flexDirection: "column", gap: "8px" }}>
                    ${citations.map((c) => html`
                      <div key=${c.id} className="panel" style=${{ padding: "10px 12px", background: "#F8F7F4" }}>
                        <div style=${{ display: "flex", justifyContent: "space-between", marginBottom: "4px" }}>
                          <span className="mono">[${c.id}]</span>
                          <${StatusBadge} tone="sage">score ${c.score}</${StatusBadge}>
                        </div>
                        <p style=${{ fontSize: "12.5px", color: "#534F4C", marginBottom: "6px" }}>${c.text}</p>
                        <button type="button" className="link-btn" onClick=${() => onOpenDoc(c.source)}>Preview ${c.source} →</button>
                      </div>`)}
                  </div>`}
            </div>

            <div className="panel">
              <div className="panel-head"><h2>Source Document Library</h2></div>
              <div style=${{ display: "flex", flexDirection: "column", gap: "6px" }}>
                ${docs.map((d) => html`
                  <div key=${d.name} style=${{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "6px 8px", border: "1px solid var(--border)", borderRadius: "4px" }}>
                    <span><strong>${d.name}</strong> <span className="mono">(${d.words} words)</span></span>
                    <button type="button" className="btn btn-secondary btn-xs" onClick=${() => onOpenDoc(d.name)}>Preview</button>
                  </div>`)}
              </div>
            </div>
          </div>
        </div>
      </div>`;
  }

  /* ============================================================
     ROOT APPLICATION
     ============================================================ */
  function App() {
    const [page, setPage] = useState("workspace");
    const [boot, setBoot] = useState(null);
    const [loading, setLoading] = useState(true);
    const [backendError, setBackendError] = useState(null);
    const [predictions, setPredictions] = useState([]);
    const [selectedPredId, setSelectedPredId] = useState(null);
    const [jobs, setJobs] = useState([]);
    const [selectedJobId, setSelectedJobId] = useState(null);
    const [mobileMenu, setMobileMenu] = useState(false);
    const [notifOpen, setNotifOpen] = useState(false);
    const [settingsOpen, setSettingsOpen] = useState(false);
    const [docModal, setDocModal] = useState(null);

    async function loadBootstrap() {
      setLoading(true);
      setBackendError(null);
      try {
        const res = await api("/api/bootstrap");
        if (!res || !res.workspace) {
          setBoot(null);
          setBackendError("Backend schema mismatch: restart 'python ui_server.py' to serve API v2.0.");
        } else {
          setBoot(res);
          setPredictions(res.predictions || []);
          setJobs(res.robustness_jobs || []);
        }
      } catch (err) {
        setBoot(null);
        setBackendError(`Backend connectivity error: ${err.message}`);
      } finally {
        setLoading(false);
      }
    }

    useEffect(() => {
      loadBootstrap();
    }, []);

    useEffect(() => {
      const anyRunning = jobs.some((j) => j.status === "running");
      if (!anyRunning) return;
      const t = setInterval(async () => {
        try {
          const res = await api("/api/robustness/jobs");
          setJobs(res.jobs || []);
        } catch {
          clearInterval(t);
        }
      }, 450);
      return () => clearInterval(t);
    }, [jobs]);

    async function refreshJobs() {
      try {
        const res = await api("/api/robustness/jobs");
        setJobs(res.jobs || []);
      } catch {
        // handled by job state
      }
    }

    async function openDoc(name) {
      setDocModal({ name, text: "Loading document..." });
      try {
        const res = await api(`/api/doc/${encodeURIComponent(name)}`);
        setDocModal({ name: res.name, text: res.text });
      } catch (err) {
        setDocModal({ name, text: `Failed to load document: ${err.message}` });
      }
    }

    const activeNav = NAV_GROUPS.flatMap((g) => g.items.map((i) => ({ ...i, group: g.label }))).find((i) => i.id === page);
    const ws = boot?.workspace || {};
    const activeModel = ws.active_model || null;
    const activeDataset = ws.active_dataset || null;
    const notices = [...(ws.pending_ops || []), ...(backendError ? [{ severity: "error", item: backendError }] : [])];

    return html`
      <div className="shell">
        ${mobileMenu ? html`<div className="sidebar-backdrop" onClick=${() => setMobileMenu(false)}></div>` : null}

        <aside className=${`sidebar ${mobileMenu ? "open" : ""}`}>
          <div className="sidebar-brand">
            <div className="brand-row">
              <span className="brand-mark">SG</span>
              <div>
                <div className="brand-title">SHIFTGUARD</div>
                <div className="brand-sub">Clinical ML Workbench</div>
              </div>
            </div>
          </div>

          <nav className="sidebar-nav">
            ${NAV_GROUPS.map((g) => html`
              <div key=${g.label}>
                <div className="nav-group">${g.label}</div>
                ${g.items.map((item) => html`
                  <button
                    key=${item.id}
                    type="button"
                    className=${`nav-btn ${page === item.id ? "active" : ""}`}
                    onClick=${() => { setPage(item.id); setMobileMenu(false); }}
                  >
                    <${Icon} name=${item.icon} size=${14} />
                    <span>${item.label}</span>
                  </button>`)}
              </div>`)}
          </nav>

          <div className="sidebar-bottom">
            <button type="button" className="nav-btn" onClick=${() => setSettingsOpen(true)}>
              <${Icon} name="settings" size=${14} />
              <span>Workspace settings</span>
            </button>
            <div className="proto-indicator">
              <strong>RESEARCH PROTOTYPE</strong>
              <span>Non-diagnostic evaluation platform</span>
            </div>
            <div className="user-row">
              <span className="user-avatar">CR</span>
              <div>
                <div className="user-name">Charan Royal</div>
                <div className="user-role">ML Researcher</div>
              </div>
            </div>
          </div>
        </aside>

        <div className="workspace-main">
          <header className="topbar">
            <div className="topbar-left">
              <button type="button" className="btn btn-secondary btn-xs mobile-only" onClick=${() => setMobileMenu((v) => !v)}>Menu</button>
              <div className="breadcrumb">
                <span className="crumb-muted">ShiftGuard</span>
                <span className="crumb-sep">/</span>
                <span className="crumb-muted">${activeNav?.group || "Operations"}</span>
                <span className="crumb-sep">/</span>
                <span className="crumb-cur">${activeNav?.label || "Workspace"}</span>
              </div>
            </div>

            <div className="topbar-right">
              <span className=${`indicator-chip ${!activeModel ? "muted" : ""}`}>
                ${activeModel ? `${activeModel} v${ws.active_model_version || "1.0"}` : "No model loaded"}
              </span>
              <span className=${`indicator-chip ${!activeDataset ? "muted" : ""}`}>
                ${activeDataset ? `${activeDataset}${ws.dataset_rows ? ` (${ws.dataset_rows})` : ""}` : "No dataset selected"}
              </span>

              <div className="notif-wrap">
                <button type="button" className="icon-btn" aria-label="Notifications" onClick=${() => setNotifOpen((v) => !v)}>
                  <${Icon} name="bell" size=${15} />
                  ${notices.length > 0 ? html`<span className="notif-dot"></span>` : null}
                </button>
                ${notifOpen
                  ? html`<div className="popover">
                      <div className="popover-head">System &amp; Diagnostic Notices</div>
                      <div className="popover-body">
                        ${notices.length === 0
                          ? html`<span className="mono">All systems operational.</span>`
                          : notices.map((n, i) => html`
                            <div key=${i} style=${{ fontSize: "12px" }}>
                              <${StatusBadge} tone=${n.severity === "error" ? "blush" : n.severity === "warn" ? "amber" : "neutral"}>${n.severity}</${StatusBadge}>
                              <span style=${{ marginLeft: "6px" }}>${n.item}</span>
                            </div>`)}
                      </div>
                    </div>`
                  : null}
              </div>

              <button type="button" className="btn btn-primary btn-xs" onClick=${() => setPage("predict")}>New Prediction</button>
            </div>
          </header>

          ${loading
            ? html`<div style=${{ padding: "14px 26px 0" }}><div className="banner banner-neutral"><span>Initializing ShiftGuard backend, cross-site evaluations, and FAISS index...</span></div></div>`
            : null}

          ${backendError
            ? html`<div style=${{ padding: "14px 26px 0" }}>
                <div className="banner banner-blush">
                  <span>${backendError}</span>
                  <button type="button" className="btn btn-secondary btn-xs" onClick=${loadBootstrap}>Retry Connection</button>
                </div>
              </div>`
            : null}

          ${page === "workspace"
            ? html`<${WorkspacePage}
                boot=${boot}
                backendError=${backendError}
                predictions=${predictions}
                jobs=${jobs}
                onNavigate=${setPage}
                onInspectPred=${(id) => { setSelectedPredId(id); setPage("explainability"); }}
                onSelectJob=${(jid) => { setSelectedJobId(jid); setPage("robustness"); }}
              />`
            : null}

          ${page === "predict"
            ? html`<${PatientPredictionPage}
                boot=${boot}
                predictions=${predictions}
                onNewPrediction=${(res) => {
                  setPredictions((p) => [res, ...p]);
                  setSelectedPredId(res.id);
                  setBoot((b) => b ? {
                    ...b,
                    workspace: {
                      ...b.workspace,
                      activity_log: [
                        { time: res.timestamp, type: "prediction", message: `${res.id} via ${res.model}: ${res.status}, conf=${res.confidence.toFixed(2)}.` },
                        ...(b.workspace.activity_log || []),
                      ],
                    },
                  } : b);
                }}
                onOpenExplain=${(id) => { setSelectedPredId(id); setPage("explainability"); }}
              />`
            : null}

          ${page === "explainability"
            ? html`<${ExplainabilityPage}
                predictions=${predictions}
                selectedPredId=${selectedPredId}
                onSelectPred=${setSelectedPredId}
                onNavigate=${setPage}
              />`
            : null}

          ${page === "robustness"
            ? html`<${RobustnessLabPage}
                boot=${boot}
                jobs=${jobs}
                selectedJobId=${selectedJobId}
                onSelectJob=${setSelectedJobId}
                onJobsUpdated=${refreshJobs}
              />`
            : null}

          ${page === "uncertainty" ? html`<${UncertaintyLabPage} boot=${boot} />` : null}
          ${page === "performance" ? html`<${ModelPerformancePage} boot=${boot} />` : null}

          ${page === "datasets"
            ? html`<${DatasetManagementPage}
                boot=${boot}
                onDatasetActivated=${(key) => setBoot((b) => b ? { ...b, workspace: { ...b.workspace, active_dataset: key }, settings: { ...b.settings, active_dataset: key } } : b)}
                onDatasetUploaded=${(opt) => setBoot((b) => b ? { ...b, datasets: { ...b.datasets, options: [...b.datasets.options, opt] } } : b)}
              />`
            : null}

          ${page === "models"
            ? html`<${ModelManagementPage}
                boot=${boot}
                onModelLoaded=${(key) => setBoot((b) => b ? { ...b, workspace: { ...b.workspace, active_model: key, active_model_version: key ? b.models.catalog[key]?.version : null }, settings: { ...b.settings, active_model: key } } : b)}
                onModelFitted=${(key, meta) => setBoot((b) => b ? { ...b, models: { ...b.models, runtime: { ...b.models.runtime, [key]: meta } } } : b)}
              />`
            : null}

          ${page === "assistant" ? html`<${ResearchAssistantPage} boot=${boot} onOpenDoc=${openDoc} />` : null}
        </div>

        <${Modal} open=${!!docModal} title=${docModal?.name || ""} subtitle="Indexed Clinical Reference Document" onClose=${() => setDocModal(null)}>
          <pre className="pre-box" style=${{ maxHeight: "65vh", fontFamily: "'DM Sans', sans-serif", fontSize: "13px" }}>${docModal?.text}</pre>
        </${Modal}>

        <${Modal} open=${settingsOpen} title="Workspace Settings" subtitle="Session Inference & Retrieval Defaults" onClose=${() => setSettingsOpen(false)}>
          <${SettingsForm} boot=${boot} onSaved=${(s) => { setBoot((b) => b ? { ...b, settings: s, workspace: { ...b.workspace, active_model: s.active_model, active_dataset: s.active_dataset } } : b); setSettingsOpen(false); }} />
        </${Modal}>
      </div>`;
  }

  function SettingsForm({ boot, onSaved }) {
    const s = boot?.settings || {};
    const [thresh, setThresh] = useState(s.threshold ?? 0.70);
    const [topK, setTopK] = useState(s.rag_top_k ?? 3);
    const [ragBackend, setRagBackend] = useState(s.rag_backend || "tfidf");
    const [saving, setSaving] = useState(false);

    async function save(e) {
      e.preventDefault();
      setSaving(true);
      try {
        const res = await api("/api/settings", {
          method: "POST",
          body: JSON.stringify({ threshold: Number(thresh), rag_top_k: Number(topK), rag_backend: ragBackend }),
        });
        onSaved(res.settings);
      } finally {
        setSaving(false);
      }
    }

    return html`
      <form onSubmit=${save} className="form-grid">
        <div className="field">
          <label>Default Abstention Threshold</label>
          <input type="number" min="0.50" max="0.95" step="0.05" value=${thresh} onInput=${(e) => setThresh(e.target.value)} />
        </div>
        <div className="field">
          <label>RAG Passages Retrieved (top_k)</label>
          <input type="number" min="1" max="5" step="1" value=${topK} onInput=${(e) => setTopK(e.target.value)} />
        </div>
        <div className="field field-span">
          <label>Default RAG Backend</label>
          <select value=${ragBackend} onChange=${(e) => setRagBackend(e.target.value)}>
            <option value="tfidf">TF-IDF + FAISS</option>
            <option value="sbert">SBERT + FAISS</option>
          </select>
        </div>
        <div className="field field-span" style=${{ flexDirection: "row", justifyContent: "flex-end", marginTop: "8px" }}>
          <button type="submit" className="btn btn-primary btn-sm" disabled=${saving}>${saving ? "Saving..." : "Save Settings"}</button>
        </div>
      </form>`;
  }

  const root = createRoot(document.getElementById("root"));
  root.render(html`<${App} />`);
})();
