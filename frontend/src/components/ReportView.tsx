import { Download, Printer } from "lucide-react";
import type { SessionAssessmentRecord } from "../types/api";
import { CitationLink } from "./CitationLink";
import { StatusBadge } from "./StatusBadge";
import { WarningBanner } from "./WarningBanner";

export function ReportView({ session }: { session: SessionAssessmentRecord }) {
  const { prediction, reliability } = session;

  const handleExportJson = () => {
    const safeReport = {
      report_id: session.id,
      generated_at_iso: session.timestampIso,
      disclaimer: "Academic research prototype only — NOT clinically validated.",
      task_id: session.taskId,
      model_version: prediction.model_version,
      submitted_features_count: Object.keys(session.submittedFeatures).length,
      submitted_features: session.submittedFeatures,
      prediction_status: prediction.prediction_status,
      predicted_class: prediction.predicted_class,
      calibrated_probability: prediction.calibrated_probability,
      abstention_reasons: prediction.abstention_reasons,
      reliability_details: reliability?.reliability_explanation?.details ?? [],
      explanation_summary: prediction.explanation?.plain_language_summary ?? null,
      evidence_citations: prediction.evidence.map((e) => ({
        document_id: e.document_id,
        title: e.source_title,
        url: e.source_url,
      })),
      limitations: prediction.limitations,
    };
    const blob = new Blob([JSON.stringify(safeReport, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `shiftguard-report-${session.id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-4 rounded-md border border-borderSubtle bg-surface p-6 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-borderSubtle pb-4">
        <div>
          <h3 className="text-base font-bold text-navy">ShiftGuard Research Assessment Report</h3>
          <p className="mt-0.5 font-mono text-xs text-slateMuted">
            Report ID: {session.id} · Timestamp: {session.timestampIso} · Model:{" "}
            {prediction.model_version ?? "N/A"}
          </p>
        </div>
        <div className="no-print flex gap-2">
          <button
            type="button"
            onClick={() => window.print()}
            className="inline-flex items-center gap-1.5 rounded border border-borderSubtle px-3 py-1.5 text-xs font-medium text-navy hover:bg-slate-50"
          >
            <Printer className="h-3.5 w-3.5" /> Print
          </button>
          <button
            type="button"
            onClick={handleExportJson}
            className="inline-flex items-center gap-1.5 rounded bg-tealAccent px-3 py-1.5 text-xs font-medium text-white hover:bg-tealAccent/90"
          >
            <Download className="h-3.5 w-3.5" /> Export JSON
          </button>
        </div>
      </div>

      <WarningBanner variant="warning" title="Academic Research Prototype Disclaimer">
        Experimental research output only. Not clinically validated for diagnosis or emergency triage.
      </WarningBanner>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="rounded border border-borderSubtle p-4">
          <div className="flex items-center justify-between">
            <h4 className="text-xs font-semibold uppercase text-slateMuted">Prediction Summary</h4>
            <StatusBadge status={prediction.prediction_status} />
          </div>
          <dl className="mt-3 space-y-1.5 text-xs">
            <div className="flex justify-between">
              <dt className="text-slateMuted">Task ID</dt>
              <dd className="font-mono text-navy">{session.taskId}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slateMuted">Predicted Class</dt>
              <dd className="font-mono text-navy">
                {prediction.prediction_status === "ACCEPTED"
                  ? `${prediction.predicted_label ?? prediction.predicted_class}`
                  : "Withheld"}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slateMuted">Calibrated Probability</dt>
              <dd className="font-mono text-navy">
                {prediction.calibrated_probability !== null
                  ? `${(prediction.calibrated_probability * 100).toFixed(2)}%`
                  : "Unavailable"}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slateMuted">Abstention Reasons</dt>
              <dd className="font-mono text-navy">
                {prediction.abstention_reasons.length > 0 ? prediction.abstention_reasons.join(", ") : "None"}
              </dd>
            </div>
          </dl>
        </div>

        <div className="rounded border border-borderSubtle p-4">
          <h4 className="text-xs font-semibold uppercase text-slateMuted">Submitted Clinical Inputs</h4>
          <div className="mt-2 max-h-40 overflow-y-auto font-mono text-[11px] text-navy">
            {Object.entries(session.submittedFeatures).map(([k, v]) => (
              <div key={k} className="flex justify-between border-b border-borderSubtle/50 py-1">
                <span className="text-slateMuted">{k}</span>
                <span>{v === null || v === "" ? "missing" : String(v)}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {prediction.explanation && (
        <div className="rounded border border-borderSubtle p-4 text-xs">
          <h4 className="font-semibold uppercase text-slateMuted">Model Explainability Summary</h4>
          <p className="mt-1.5 text-navy/90">
            {prediction.explanation.plain_language_summary ??
              prediction.explanation.reason ??
              "Explanation attached."}
          </p>
        </div>
      )}

      {prediction.evidence.length > 0 && (
        <div className="rounded border border-borderSubtle p-4">
          <h4 className="mb-2 text-xs font-semibold uppercase text-slateMuted">
            Cited Research Evidence
          </h4>
          <div className="space-y-2">
            {prediction.evidence.map((ev) => (
              <CitationLink
                key={ev.chunk_id}
                title={ev.source_title}
                url={ev.source_url}
                publicationDate={ev.publication_date}
              />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
