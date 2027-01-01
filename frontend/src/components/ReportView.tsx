import { useState } from "react";
import { Download, FileDown, Printer } from "lucide-react";
import { ApiClientError, shiftGuardApi } from "../api/client";
import type { SessionAssessmentRecord } from "../types/api";
import {
  getCalibrationFriendlyLabel,
  getFeatureFriendlyName,
  getFriendlyRejectionExplanation,
  getModelFriendlyName,
  getTaskFriendlyTitle,
  getUncertaintySummary,
} from "../utils/plainEnglish";
import { StatusBadge } from "./StatusBadge";

interface ReportViewProps {
  session: SessionAssessmentRecord;
}

export function ReportView({ session }: ReportViewProps) {
  const { prediction, reliability } = session;
  const [pdfDownloading, setPdfDownloading] = useState(false);
  const [pdfError, setPdfError] = useState<string | null>(null);

  const isAccepted = prediction.prediction_status === "ACCEPTED";
  const uncertainty = getUncertaintySummary(prediction.uncertainty?.entropy_norm);
  const isUnusual = Boolean(
    prediction.ood_assessment?.is_ood_combined ?? prediction.ood_assessment?.is_ood_flagged,
  );
  const expectedCount = prediction.input_quality?.expected_feature_count ?? 0;
  const missingCount =
    prediction.input_quality?.missing_count ??
    prediction.input_quality?.missing_features?.length ??
    null;
  const missingPct =
    expectedCount > 0 && missingCount !== null
      ? Math.round((missingCount / expectedCount) * 100)
      : Math.round((prediction.input_quality?.missing_fraction ?? 0) * 100);
  const submittedEntries = Object.entries(session.submittedFeatures ?? {});

  const exportJson = () => {
    const payload = {
      report_type: "ShiftGuard Assessment Report",
      generated_utc: new Date().toISOString(),
      disclaimer: "Academic research prototype. Not intended for medical diagnosis.",
      assessment_title: getTaskFriendlyTitle(session.taskId),
      model_display_name: getModelFriendlyName(session.modelName),
      session_record: session,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `shiftguard-report-${prediction.request_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportPdf = async () => {
    setPdfError(null);
    setPdfDownloading(true);
    try {
      const blob = await shiftGuardApi.downloadAssessmentReportPdf({
        assessment_id: session.id,
        timestamp_iso: session.timestampIso,
        task_id: session.taskId,
        task_name: session.taskName,
        model_name: session.modelName ?? prediction.model_name,
        model_version: prediction.model_version,
        prediction,
        reliability,
        submitted_features: session.submittedFeatures,
        feature_labels: session.featureLabels ?? {},
        feature_units: session.featureUnits ?? {},
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `shiftguard-report-${prediction.request_id}.pdf`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setPdfError(
        err instanceof ApiClientError ? err.message : "Could not generate the PDF report right now.",
      );
    } finally {
      setPdfDownloading(false);
    }
  };

  return (
    <div className="space-y-6 rounded-xl border border-borderSubtle bg-surface p-6 shadow-card print:border-0 print:shadow-none">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-borderSubtle pb-5">
        <div>
          <p className="text-xs font-medium text-tealAccent">Assessment Summary Report</p>
          <h3 className="mt-0.5 font-display text-lg font-semibold text-navy">
            {getTaskFriendlyTitle(session.taskId)}
          </h3>
          <p className="mt-1 text-xs text-slateMuted">
            {getModelFriendlyName(session.modelName)} · Saved{" "}
            {new Date(session.timestampIso).toLocaleString()}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 print:hidden">
          <StatusBadge
            status={prediction.prediction_status}
            label={isAccepted ? "Result Issued" : "Withheld for Safety"}
          />
          <button
            type="button"
            onClick={exportPdf}
            disabled={pdfDownloading}
            className="inline-flex items-center gap-1.5 rounded-lg bg-tealAccent px-3.5 py-2 text-xs font-medium text-white hover:bg-tealHover disabled:opacity-60"
          >
            <FileDown className="h-3.5 w-3.5" />
            <span>{pdfDownloading ? "Preparing PDF..." : "Download Report (PDF)"}</span>
          </button>
          <button
            type="button"
            onClick={exportJson}
            className="inline-flex items-center gap-1.5 rounded-lg border border-borderSubtle bg-surface px-3 py-2 text-xs font-medium text-navy hover:bg-zinc-50"
          >
            <Download className="h-3.5 w-3.5" />
            <span>JSON</span>
          </button>
          <button
            type="button"
            onClick={() => window.print()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-borderSubtle bg-surface px-3 py-2 text-xs font-medium text-navy hover:bg-zinc-50"
          >
            <Printer className="h-3.5 w-3.5" />
            <span>Print</span>
          </button>
        </div>
      </div>

      {pdfError && (
        <div className="rounded-lg border border-amber-200 bg-warmSand px-4 py-2.5 text-xs text-warnAmber">
          {pdfError}
        </div>
      )}

      {!isAccepted && (
        <div className="rounded-xl border border-amber-200/80 bg-warmSand p-4 text-xs leading-relaxed text-navy">
          <div className="font-semibold text-warnAmber">No result was issued for this entry</div>
          <p className="mt-1 text-slateMuted">
            {getFriendlyRejectionExplanation(prediction, reliability)}
          </p>
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-lg border border-borderSubtle bg-canvas/60 p-4">
          <div className="text-xs font-medium text-slateMuted">Result</div>
          <div className="mt-1 font-display text-base font-semibold text-navy">
            {isAccepted ? (prediction.predicted_label ?? "Completed") : "No result issued"}
          </div>
        </div>
        <div className="rounded-lg border border-borderSubtle bg-canvas/60 p-4">
          <div className="text-xs font-medium text-slateMuted">Estimated Likelihood</div>
          <div className="mt-1 font-display text-base font-semibold tabular-nums text-navy">
            {isAccepted && prediction.calibrated_probability !== null
              ? `${(prediction.calibrated_probability * 100).toFixed(1)}%`
              : "Not issued"}
          </div>
        </div>
        <div className="rounded-lg border border-borderSubtle bg-canvas/60 p-4">
          <div className="text-xs font-medium text-slateMuted">Uncertainty Level</div>
          <div className="mt-1 font-display text-base font-semibold text-navy">
            {uncertainty.level}
          </div>
        </div>
        <div className="rounded-lg border border-borderSubtle bg-canvas/60 p-4">
          <div className="text-xs font-medium text-slateMuted">Information &amp; Pattern Check</div>
          <div className="mt-1 font-display text-base font-semibold text-navy">
            {missingPct}% missing · {isUnusual ? "Unusual" : "Typical"}
          </div>
        </div>
      </div>

      {submittedEntries.length > 0 && (
        <div>
          <h4 className="text-sm font-semibold text-navy">Entered Information</h4>
          <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {submittedEntries.map(([key, val]) => {
              const label = session.featureLabels?.[key] ?? getFeatureFriendlyName(key);
              const unit = session.featureUnits?.[key];
              const cleanUnit = unit && unit !== "numeric" && unit !== "category" ? ` ${unit}` : "";
              return (
                <div
                  key={key}
                  className="flex items-center justify-between rounded-lg border border-borderSubtle bg-canvas/40 px-3 py-2 text-xs"
                >
                  <span className="truncate pr-2 text-slateMuted">{label}</span>
                  <span className="shrink-0 font-medium tabular-nums text-navy">
                    {val === null || val === undefined || val === ""
                      ? "Not provided"
                      : `${String(val)}${cleanUnit}`}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {isAccepted &&
        prediction.explanation &&
        prediction.explanation.feature_contributions.length > 0 && (
          <div>
            <h4 className="text-sm font-semibold text-navy">Key Factors Behind This Result</h4>
            <ul className="mt-3 divide-y divide-borderSubtle rounded-lg border border-borderSubtle">
              {prediction.explanation.feature_contributions.slice(0, 6).map((f) => (
                <li
                  key={f.feature}
                  className="flex items-center justify-between px-4 py-2.5 text-xs"
                >
                  <span className="font-medium text-navy">
                    {getFeatureFriendlyName(f.feature)}
                  </span>
                  <span
                    className={`font-mono font-semibold tabular-nums ${
                      f.contribution >= 0 ? "text-warnAmber" : "text-tealAccent"
                    }`}
                  >
                    {f.contribution >= 0 ? "Increases score" : "Lowers score"} (
                    {f.contribution >= 0 ? "+" : ""}
                    {f.contribution.toFixed(3)})
                  </span>
                </li>
              ))}
            </ul>
          </div>
        )}

      <details className="rounded-lg border border-borderSubtle bg-canvas/40 p-4 text-xs">
        <summary className="cursor-pointer font-semibold text-navy">
          Technical Details (Model Version, Calibration &amp; Thresholds)
        </summary>
        <div className="mt-3 grid grid-cols-1 gap-2 font-mono text-[11px] sm:grid-cols-2">
          <div>Request ID: {prediction.request_id}</div>
          <div>
            Task / Version: {session.taskId} · {prediction.model_version ?? "N/A"}
          </div>
          <div>Probability Adjustment: {getCalibrationFriendlyLabel(prediction.calibration?.method)}</div>
          <div>
            Uncertainty Level (Entropy):{" "}
            {prediction.uncertainty?.entropy_norm?.toFixed(4) ?? "N/A"} (limit{" "}
            {prediction.uncertainty?.entropy_threshold_norm?.toFixed(2) ?? "N/A"})
          </div>
          <div>
            Unusual Input Check (Mahalanobis):{" "}
            {prediction.ood_assessment?.mahalanobis_distance?.toFixed(3) ?? "N/A"}
          </div>
          <div>
            Pre-gate raw score:{" "}
            {isAccepted && prediction.model_score !== null && prediction.model_score !== undefined
              ? prediction.model_score.toFixed(4)
              : "Withheld"}
          </div>
        </div>
      </details>
    </div>
  );
}
