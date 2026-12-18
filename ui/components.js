/* Reusable ShiftGuard React Components (Warm Ivory & Deep Burgundy Design System) */
window.SG = window.SG || {};
window.SG.html = window.htm.bind(window.React.createElement);

(function () {
  const { useState, useMemo } = window.React;
  const html = window.SG.html;

  const COLORS = {
    charcoal: "#272525",
    burgundy: "#783744",
    sage: "#3D5E49",
    grey: "#85817D",
    amber: "#8A6520",
    grid: "#EFECE7",
    axis: "#272525",
  };

  function Icon({ name, size = 14 }) {
    const paths = {
      workspace: html`<rect x="3" y="3" width="7" height="7" rx="1" /><rect x="14" y="3" width="7" height="7" rx="1" /><rect x="3" y="14" width="7" height="7" rx="1" /><rect x="14" y="14" width="7" height="7" rx="1" />`,
      predict: html`<path d="M22 12h-4l-3 9L9 3l-3 9H2" />`,
      explain: html`<line x1="18" y1="20" x2="18" y2="10" /><line x1="12" y1="20" x2="12" y2="4" /><line x1="6" y1="20" x2="6" y2="14" />`,
      robust: html`<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />`,
      uncertainty: html`<circle cx="12" cy="12" r="9" /><path d="M9.5 9a2.5 2.5 0 0 1 5 0c0 1.5-2.5 2-2.5 4" /><line x1="12" y1="17" x2="12.01" y2="17" />`,
      performance: html`<path d="M3 3v18h18" /><path d="m19 9-5 5-4-4-3 3" />`,
      dataset: html`<ellipse cx="12" cy="5" rx="9" ry="3" /><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5" /><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3" />`,
      model: html`<rect x="4" y="4" width="16" height="16" rx="2" /><rect x="9" y="9" width="6" height="6" />`,
      cardiac: html`<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z" />`,
      history: html`<circle cx="12" cy="12" r="9" /><polyline points="12 7 12 12 15 15" />`,
      assistant: html`<path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20" />`,
      bell: html`<path d="M18 8a6 6 0 0 0-12 0c0 7-3 9-3 9h18s-3-2-3-9" /><path d="M13.73 21a2 2 0 0 1-3.46 0" />`,
      settings: html`<circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />`,
    };
    return html`
      <svg width=${size} height=${size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        ${paths[name] || null}
      </svg>`;
  }

  function StatusBadge({ tone = "neutral", children }) {
    const cls = tone === "sage" ? "badge badge-sage" : tone === "blush" ? "badge badge-blush" : tone === "amber" ? "badge badge-amber" : "badge";
    return html`<span className=${cls}>${children}</span>`;
  }

  function EmptyState({ title, description, actionLabel, onAction }) {
    return html`
      <div className="empty-state">
        ${title ? html`<strong>${title}</strong>` : null}
        <p>${description}</p>
        ${actionLabel && onAction
          ? html`<button type="button" className="btn btn-secondary btn-xs" onClick=${onAction}>${actionLabel}</button>`
          : null}
      </div>`;
  }

  function SortableTable({ columns, rows, defaultSortKey = null, defaultDir = "desc", filterPlaceholder = null, onRowClick = null, emptyText = "No records available." }) {
    const [sortKey, setSortKey] = useState(defaultSortKey);
    const [sortDir, setSortDir] = useState(defaultDir);
    const [filter, setFilter] = useState("");

    const filteredRows = useMemo(() => {
      const q = filter.trim().toLowerCase();
      let list = rows || [];
      if (q) {
        list = list.filter((r) =>
          columns.some((c) => String(c.sortValue ? c.sortValue(r) : r[c.key] ?? "").toLowerCase().includes(q))
        );
      }
      if (sortKey) {
        const col = columns.find((c) => c.key === sortKey);
        list = [...list].sort((a, b) => {
          const va = col?.sortValue ? col.sortValue(a) : a[sortKey];
          const vb = col?.sortValue ? col.sortValue(b) : b[sortKey];
          if (va == null && vb == null) return 0;
          if (va == null) return 1;
          if (vb == null) return -1;
          if (typeof va === "number" && typeof vb === "number") {
            return sortDir === "asc" ? va - vb : vb - va;
          }
          return sortDir === "asc"
            ? String(va).localeCompare(String(vb))
            : String(vb).localeCompare(String(va));
        });
      }
      return list;
    }, [rows, filter, sortKey, sortDir, columns]);

    function toggleSort(key) {
      if (sortKey === key) {
        setSortDir((d) => (d === "asc" ? "desc" : "asc"));
      } else {
        setSortKey(key);
        setSortDir("desc");
      }
    }

    return html`
      <div>
        ${filterPlaceholder
          ? html`<div style=${{ marginBottom: "8px", display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" }}>
              <input type="search" value=${filter} onInput=${(e) => setFilter(e.target.value)} placeholder=${filterPlaceholder} style=${{ width: "260px", maxWidth: "100%" }} />
              <span className="mono">${filteredRows.length} rows</span>
            </div>`
          : null}
        ${filteredRows.length === 0
          ? html`<${EmptyState} description=${emptyText} />`
          : html`<div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    ${columns.map((c) => html`
                      <th key=${c.key} className=${c.sortable ? "sortable" : ""} onClick=${c.sortable ? () => toggleSort(c.key) : null}>
                        ${c.label}${c.sortable && sortKey === c.key ? (sortDir === "asc" ? " ↑" : " ↓") : ""}
                      </th>`)}
                  </tr>
                </thead>
                <tbody>
                  ${filteredRows.map((r, i) => html`
                    <tr key=${r.id || r.job_id || r.column || i} className=${onRowClick ? "clickable" : ""} onClick=${onRowClick ? () => onRowClick(r) : null}>
                      ${columns.map((c) => html`<td key=${c.key}>${c.render ? c.render(r) : (r[c.key] ?? "—")}</td>`)}
                    </tr>`)}
                </tbody>
              </table>
            </div>`}
      </div>`;
  }

  function SvgLineChart({ series, xMin = 0, xMax = 1, yMin = 0, yMax = 1, xLabel = "", yLabel = "", diagonal = false }) {
    const W = 420, H = 210, pad = { l: 42, r: 14, t: 14, b: 32 };
    const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin || 1)) * (W - pad.l - pad.r);
    const sy = (y) => H - pad.b - ((y - yMin) / (yMax - yMin || 1)) * (H - pad.t - pad.b);

    const ticks = [0, 0.25, 0.5, 0.75, 1];
    return html`
      <div>
        <div style=${{ display: "flex", gap: "12px", flexWrap: "wrap", marginBottom: "6px" }}>
          ${series.map((s) => html`
            <span key=${s.label} style=${{ display: "inline-flex", alignItems: "center", gap: "5px", fontFamily: "'IBM Plex Mono', monospace", fontSize: "10.5px", color: COLORS.charcoal }}>
              <span style=${{ width: "12px", height: "2px", background: s.color, display: "inline-block" }}></span>
              ${s.label}
            </span>`)}
        </div>
        <svg viewBox=${`0 0 ${W} ${H}`} style=${{ width: "100%", height: "auto", display: "block" }}>
          ${ticks.map((t) => {
            const yv = yMin + t * (yMax - yMin);
            const yp = sy(yv);
            const xv = xMin + t * (xMax - xMin);
            const xp = sx(xv);
            return html`
              <g key=${t}>
                <line x1=${pad.l} y1=${yp} x2=${W - pad.r} y2=${yp} stroke=${COLORS.grid} strokeWidth="1" />
                <text x=${pad.l - 6} y=${yp + 3} textAnchor="end" fontFamily="IBM Plex Mono, monospace" fontSize="9.5" fill=${COLORS.grey}>${yv.toFixed(2)}</text>
                <text x=${xp} y=${H - 13} textAnchor="middle" fontFamily="IBM Plex Mono, monospace" fontSize="9.5" fill=${COLORS.grey}>${xv.toFixed(2)}</text>
              </g>`;
          })}
          <line x1=${pad.l} y1=${pad.t} x2=${pad.l} y2=${H - pad.b} stroke=${COLORS.axis} strokeWidth="1" />
          <line x1=${pad.l} y1=${H - pad.b} x2=${W - pad.r} y2=${H - pad.b} stroke=${COLORS.axis} strokeWidth="1" />
          ${diagonal ? html`<line x1=${sx(xMin)} y1=${sy(yMin)} x2=${sx(xMax)} y2=${sy(yMax)} stroke="#D5CFC9" strokeDasharray="3 3" strokeWidth="1" />` : null}
          ${series.map((s) => {
            if (!s.points?.length) return null;
            const d = s.points.map(([x, y], i) => `${i === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(" ");
            return html`
              <g key=${s.label}>
                <path d=${d} fill="none" stroke=${s.color} strokeWidth="1.9" />
                ${s.dots ? s.points.map(([x, y], idx) => html`<circle key=${idx} cx=${sx(x).toFixed(1)} cy=${sy(y).toFixed(1)} r="2.6" fill=${s.color} />`) : null}
              </g>`;
          })}
          <text x=${(pad.l + W - pad.r) / 2} y=${H - 1} textAnchor="middle" fontFamily="IBM Plex Mono, monospace" fontSize="9.5" fill=${COLORS.grey}>${xLabel}</text>
          <text x="11" y=${(pad.t + H - pad.b) / 2} textAnchor="middle" fontFamily="IBM Plex Mono, monospace" fontSize="9.5" fill=${COLORS.grey} transform=${`rotate(-90 11 ${(pad.t + H - pad.b) / 2})`}>${yLabel}</text>
        </svg>
      </div>`;
  }

  function SvgBarChart({ labels, series, yMin = 0, yMax = 1 }) {
    const W = 420, H = 205, pad = { l: 38, r: 10, t: 14, b: 34 };
    const cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;
    const sy = (v) => pad.t + ch - ((Math.max(v, yMin) - yMin) / (yMax - yMin || 1)) * ch;
    const gw = cw / Math.max(labels.length, 1);
    const bw = Math.min(18, (gw * 0.7) / Math.max(series.length, 1));
    const ticks = [0, 0.25, 0.5, 0.75, 1];

    return html`
      <div>
        <div style=${{ display: "flex", gap: "12px", flexWrap: "wrap", marginBottom: "6px" }}>
          ${series.map((s) => html`
            <span key=${s.label} style=${{ display: "inline-flex", alignItems: "center", gap: "5px", fontFamily: "'IBM Plex Mono', monospace", fontSize: "10.5px", color: COLORS.charcoal }}>
              <span style=${{ width: "9px", height: "9px", background: s.color, borderRadius: "2px", display: "inline-block" }}></span>
              ${s.label}
            </span>`)}
        </div>
        <svg viewBox=${`0 0 ${W} ${H}`} style=${{ width: "100%", height: "auto", display: "block" }}>
          ${ticks.map((t) => {
            const v = yMin + t * (yMax - yMin);
            const y = sy(v);
            return html`
              <g key=${t}>
                <line x1=${pad.l} y1=${y} x2=${W - pad.r} y2=${y} stroke=${COLORS.grid} />
                <text x=${pad.l - 5} y=${y + 3} textAnchor="end" fontFamily="IBM Plex Mono, monospace" fontSize="9.5" fill=${COLORS.grey}>${yMax > 2 ? Math.round(v) : v.toFixed(2)}</text>
              </g>`;
          })}
          <line x1=${pad.l} y1=${pad.t + ch} x2=${W - pad.r} y2=${pad.t + ch} stroke=${COLORS.axis} />
          ${labels.map((lbl, gi) => {
            const cx = pad.l + gi * gw + gw / 2;
            const tw = bw * series.length + (series.length - 1) * 3;
            return html`
              <g key=${lbl}>
                ${series.map((s, si) => {
                  const val = s.values[gi] ?? 0;
                  const x = cx - tw / 2 + si * (bw + 3);
                  const y = sy(val);
                  const h = Math.max(1.5, pad.t + ch - y);
                  return html`<rect key=${s.label} x=${x.toFixed(1)} y=${y.toFixed(1)} width=${bw.toFixed(1)} height=${h.toFixed(1)} rx="2" fill=${s.color}><title>${`${lbl} · ${s.label}: ${val}`}</title></rect>`;
                })}
                <text x=${cx.toFixed(1)} y=${H - 14} textAnchor="middle" fontFamily="IBM Plex Mono, monospace" fontSize="9" fill=${COLORS.grey}>${lbl}</text>
              </g>`;
          })}
        </svg>
      </div>`;
  }

  function ShapBarChart({ items, limit = 13 }) {
    if (!items || !items.length) {
      return html`<${EmptyState} title="No SHAP explanation available" description="Run a prediction on Patient Prediction to compute Shapley attributions." />`;
    }
    const top = items.slice(0, limit);
    const maxAbs = Math.max(...top.map((d) => d.abs_contribution), 0.02);
    return html`
      <div>
        ${top.map((d) => {
          const pct = Math.min(100, (d.abs_contribution / maxAbs) * 100);
          const pos = d.contribution >= 0;
          const fill = pos ? COLORS.burgundy : COLORS.sage;
          return html`
            <div key=${d.feature} className="bar-row">
              <div title=${d.feature}><strong>${d.label}</strong> <span className="mono">(${d.value === null ? "Missing" : d.value})</span></div>
              <div style=${{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "4px", alignItems: "center" }}>
                <div style=${{ display: "flex", justifyContent: "flex-end" }}>
                  ${!pos ? html`<div style=${{ height: "8px", width: `${pct.toFixed(1)}%`, background: fill, borderRadius: "2px 0 0 2px" }}></div>` : null}
                </div>
                <div style=${{ display: "flex", justifyContent: "flex-start" }}>
                  ${pos ? html`<div style=${{ height: "8px", width: `${pct.toFixed(1)}%`, background: fill, borderRadius: "0 2px 2px 0" }}></div>` : null}
                </div>
              </div>
              <div className="mono" style=${{ textAlign: "right", color: fill }}>${pos ? "+" : ""}${d.contribution.toFixed(3)}</div>
            </div>`;
        })}
      </div>`;
  }

  function ConfusionMatrix({ matrix }) {
    if (!matrix) return html`<${EmptyState} description="Confusion matrix unavailable." />`;
    const [[tn, fp], [fn, tp]] = matrix;
    return html`
      <div className="cm-grid">
        <div></div><div className="mono" style=${{ textAlign: "center" }}>Pred 0</div><div className="mono" style=${{ textAlign: "center" }}>Pred 1</div>
        <div className="mono">Actual 0</div>
        <div className="cm-cell cm-diag"><strong>${tn}</strong><span>TN</span></div>
        <div className="cm-cell cm-off"><strong>${fp}</strong><span>FP</span></div>
        <div className="mono">Actual 1</div>
        <div className="cm-cell cm-off"><strong>${fn}</strong><span>FN</span></div>
        <div className="cm-cell cm-diag"><strong>${tp}</strong><span>TP</span></div>
      </div>`;
  }

  function Modal({ open, title, subtitle, onClose, children }) {
    if (!open) return null;
    return html`
      <div className="modal" role="dialog" aria-modal="true">
        <div className="modal-bg" onClick=${onClose}></div>
        <div className="modal-dialog">
          <div className="panel-head">
            <div>
              <h2>${title}</h2>
              ${subtitle ? html`<div className="mono">${subtitle}</div>` : null}
            </div>
            <button type="button" className="btn btn-secondary btn-xs" onClick=${onClose}>Close</button>
          </div>
          <div style=${{ overflowY: "auto" }}>${children}</div>
        </div>
      </div>`;
  }

  window.SG.COLORS = COLORS;
  window.SG.components = {
    Icon,
    StatusBadge,
    EmptyState,
    SortableTable,
    SvgLineChart,
    SvgBarChart,
    ShapBarChart,
    ConfusionMatrix,
    Modal,
  };
})();
