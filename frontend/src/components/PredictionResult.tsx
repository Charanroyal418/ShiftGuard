import { Download } from "lucide-react";
import type { PredictionResponse, ReliabilityEvaluateResponse } from "../types/api";
import {
  getCalibrationFriendlyLabel,
  getFriendlyRejectionExplanation,
  getModelFriendlyName,
  getTaskFriendlyTitle,
  getUncertaintySummary,
} from "../utils/plainEnglish";
import { MissingDataAnalysis } from "./MissingDataAnalysis";
import { StatusBadge } from "./StatusBadge";

export function PredictionResult({
  result,
  reliability,
  submittedFeatures,
  featureLabels,
  onDownloadPdf,
  onEditInputs,
  onStartNew,
  isDownloadingPdf = false,
}: {
  result: PredictionResponse;
  reliability?: ReliabilityEvaluateResponse | null;
  submittedFeatures?: Record<string, unknown>;
  featureLabels?: Record<string, string>;
  onDownloadPdf?: () => void;
  onEditInputs?: () => void;
  onStartNew?: () => void;
  isDownloadingPdf?: boolean;
}) {
  const isAccepted = result.prediction_status === "ACCEPTED";
  // Authoritative missingness strictly from the backend payload tied to this request_id
  const totalExpected =
    result.input_quality.expected_feature_count ??
    (submittedFeatures ? Object.keys(submittedFeatures).length : 0);
  const missingFeatures =
    result.input_quality.missing_features ??
    (submittedFeatures
      ? Object.entries(submittedFeatures)
          .filter(([, v]) => v === null || v === "")
          .map(([k]) => k)
      : []);
  const missingCount = result.input_quality.missing_count ?? missingFeatures.length;
  const completedCount = Math.max(0, totalExpected - missingCount);
  const completenessPct =
    totalExpected > 0 ? Math.round((completedCount / totalExpected) * 100) : 100;

  const taskTitle = getTaskFriendlyTitle(result.task_id);
  const modelFriendly = getModelFriendlyName(result.model_name);
  const uncertainty = getUncertaintySummary(result.uncertainty.entropy_norm);
  const calMethod = result.calibration?.method ?? reliability?.calibration_method;
  const rejectionExplanation = !isAccepted
    ? getFriendlyRejectionExplanation(result, reliability)
    : null;

  const probPercent =
    isAccepted && result.calibrated_probability !== null
      ? Math.round(result.calibrated_probability * 100)
      : null;

  return (
    <div className="space-y-5">
      <div className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
        {/* Top Outcome Header */}
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-borderSubtle pb-5">
          <div>
            <div className="flex flex-wrap items-center gap-2.5">
              <StatusBadge
                status={isAccepted ? "accepted" : "abstained"}
                label={isAccepted ? "Result available" : "No result could be provided"}
              />
              <span className="text-xs text-slateMuted">{taskTitle}</span>
            </div>
            <h3 className="mt-2.5 font-display text-lg font-semibold text-navy">
              {isAccepted
                ? `The model estimates a ${probPercent ?? "—"}% likelihood for the selected assessment.`
                : "A reliable result could not be provided for these entries."}
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slateMuted">
              {isAccepted
                ? result.predicted_label ?? "Completed with all reliability checks passing."
                : rejectionExplanation}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {onEditInputs && (
              <button
                type="button"
                onClick={onEditInputs}
                className="rounded-lg border border-borderSubtle bg-surface px-3.5 py-2 text-xs font-medium text-navy transition-colors hover:bg-zinc-50"
              >
                Edit Information
              </button>
            )}
            {onStartNew && (
              <button
                type="button"
                onClick={onStartNew}
                className="rounded-lg border border-borderSubtle bg-surface px-3.5 py-2 text-xs font-medium text-navy transition-colors hover:bg-zinc-50"
              >
                New Assessment
              </button>
            )}
            {onDownloadPdf && (
              <button
                type="button"
                onClick={onDownloadPdf}
                disabled={isDownloadingPdf}
                className="inline-flex items-center gap-1.5 rounded-lg bg-tealAccent px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-tealAccent/90 disabled:opacity-60"
              >
                <Download className="h-3.5 w-3.5" />
                {isDownloadingPdf ? "Preparing PDF..." : "Download Report (PDF)"}
              </button>
            )}
          </div>
        </div>

        {/* Clean 4-Part Outcome Strip (never exposes withheld probabilities as issued results) */}
        <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-lg border border-borderSubtle bg-canvas/50 p-4">
            <div className="text-xs font-medium text-slateMuted">Outcome</div>
            <div
              className={`mt-1 text-base font-semibold ${
                isAccepted ? "text-tealAccent" : "text-warnAmber"
              }`}
            >
              {isAccepted ? "Result accepted" : "Result withheld"}
            </div>
            <div className="mt-0.5 text-[11px] text-slateMuted">
              {isAccepted ? `Using ${modelFriendly}` : "Safety checks did not pass"}
            </div>
          </div>

          <div className="rounded-lg border border-borderSubtle bg-canvas/50 p-4">
            <div className="text-xs font-medium text-slateMuted">Estimated Probability</div>
            <div className="mt-1 font-display text-base font-semibold tabular-nums text-navy">
              {isAccepted && result.calibrated_probability !== null
                ? `${(result.calibrated_probability * 100).toFixed(1)}%`
                : "Not issued"}
            </div>
            <div className="mt-0.5 text-[11px] text-slateMuted">
              {isAccepted
                ? "Statistical estimate, not clinical certainty"
                : "Withheld to avoid misleading output"}
            </div>
          </div>

          <div className="rounded-lg border border-borderSubtle bg-canvas/50 p-4">
            <div className="text-xs font-medium text-slateMuted">Information Completeness</div>
            <div className="mt-1 font-display text-base font-semibold tabular-nums text-navy">
              {completenessPct}% complete
            </div>
            <div className="mt-0.5 text-[11px] text-slateMuted">
              {completedCount} of {totalExpected} measurements entered
            </div>
          </div>

          <div className="rounded-lg border border-borderSubtle bg-canvas/50 p-4">
            <div className="text-xs font-medium text-slateMuted">Uncertainty Level</div>
            <div className="mt-1 font-display text-base font-semibold text-navy">
              {isAccepted ? uncertainty.level : "Too high / unusual"}
            </div>
            <div className="mt-0.5 text-[11px] text-slateMuted">
              {isAccepted ? uncertainty.description : "See Result Reliability for details"}
            </div>
          </div>
        </div>

        {totalExpected > 0 && (
          <div className="mt-4">
            <MissingDataAnalysis
              totalExpected={totalExpected}
              missingFeatures={missingFeatures}
              featureLabels={featureLabels}
              maxMissingFraction={result.input_quality.max_missing_fraction_allowed ?? 0.35}
              compact={!missingFeatures.length}
              showThresholdNotice={!isAccepted}
            />
          </div>
        )}

        {/* Expandable Reviewer Technical Details */}
        <details className="mt-5 rounded-lg border border-borderSubtle bg-canvas/40 px-4 py-3 text-xs">
          <summary className="cursor-pointer font-medium text-navy">
            Technical Details (for academic reviewers)
          </summary>
          <dl className="mt-3 grid grid-cols-1 gap-x-6 gap-y-2 border-t border-borderSubtle pt-3 font-mono text-[11px] sm:grid-cols-2">
            <div>
              <dt className="text-slateMuted">Assessment ID</dt>
              <dd className="text-navy">{result.request_id}</dd>
            </div>
            <div>
              <dt className="text-slateMuted">Timestamp (UTC)</dt>
              <dd className="text-navy">{result.prediction_timestamp_utc ?? "Session"}</dd>
            </div>
            <div>
              <dt className="text-slateMuted">Task &amp; Model</dt>
              <dd className="text-navy">
                {result.task_id} · {result.model_name ?? "N/A"} ({result.model_version ?? "N/A"})
              </dd>
            </div>
            <div>
              <dt className="text-slateMuted">Probability Adjustment</dt>
              <dd className="text-navy">
                {calMethod ?? "uncalibrated"} — {getCalibrationFriendlyLabel(calMethod)}
              </dd>
            </div>
            <div>
              <dt className="text-slateMuted">Entropy / Cutoff</dt>
              <dd className="text-navy">
                {result.uncertainty.entropy_norm?.toFixed(4) ?? "N/A"} /{" "}
                {result.uncertainty.entropy_threshold_norm?.toFixed(4) ?? "N/A"}
              </dd>
            </div>
            <div>
              <dt className="text-slateMuted">Unusual Input Check (Mahalanobis / IF)</dt>
              <dd className="text-navy">
                {result.ood_assessment.mahalanobis_distance?.toFixed(3) ?? "N/A"} (cutoff{" "}
                {result.ood_assessment.mahalanobis_threshold?.toFixed(3) ?? "N/A"}) · IF{" "}
                {result.ood_assessment.isolation_forest_score?.toFixed(3) ?? "N/A"}
              </dd>
            </div>
            <div>
              <dt className="text-slateMuted">Backend Status / Reasons</dt>
              <dd className="text-navy">
                {result.prediction_status} (
                {result.abstention_reasons.length > 0
                  ? result.abstention_reasons.join(", ")
                  : "NONE"}
                )
              </dd>
            </div>
            <div>
              <dt className="text-slateMuted">Internal Pre-Gate Score</dt>
              <dd className="text-navy">
                {isAccepted && result.model_score !== null ? result.model_score.toFixed(4) : "Withheld"}
              </dd>
            </div>
          </dl>
        </details>
      </div>
    </div>
  );
}
