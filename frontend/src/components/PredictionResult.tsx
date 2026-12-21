import type { PredictionResponse } from "../types/api";
import { MetricCard } from "./MetricCard";
import { StatusBadge } from "./StatusBadge";
import { WarningBanner } from "./WarningBanner";

export function PredictionResult({ result }: { result: PredictionResponse }) {
  const isAccepted = result.prediction_status === "ACCEPTED";
  const isAbstainedOrInvalid = !isAccepted;

  return (
    <div className="space-y-4">
      {isAbstainedOrInvalid && (
        <WarningBanner
          variant="critical"
          title={`Primary Result: ${result.prediction_status} — Prediction Withheld`}
        >
          <p>
            The reliability engine withheld a class output for this input. Do NOT interpret a
            suppressed prediction or partial score as negative cardiac risk or safe discharge.
          </p>
          {result.abstention_reasons.length > 0 && (
            <div className="mt-2 flex flex-wrap gap-1.5">
              {result.abstention_reasons.map((r) => (
                <StatusBadge key={r} status="error" label={r} />
              ))}
            </div>
          )}
        </WarningBanner>
      )}

      <div className="rounded-md border border-borderSubtle bg-surface p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-borderSubtle pb-3">
          <div>
            <h3 className="text-sm font-semibold text-navy">Structured Assessment Output</h3>
            <p className="font-mono text-[11px] text-slateMuted">
              request_id: {result.request_id} · task: {result.task_id} · version:{" "}
              {result.model_version ?? "N/A"}
            </p>
          </div>
          <StatusBadge status={result.prediction_status} />
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            label="Predicted Class"
            value={isAccepted ? (result.predicted_label ?? String(result.predicted_class)) : "Withheld"}
            subtitle={isAccepted ? `Binary output: ${result.predicted_class}` : result.prediction_status}
            accent={isAccepted ? "teal" : "red"}
          />
          <MetricCard
            label="Calibrated Probability"
            value={
              result.calibrated_probability !== null
                ? `${(result.calibrated_probability * 100).toFixed(1)}%`
                : "Unavailable"
            }
            subtitle={`Raw model score: ${result.model_score !== null ? result.model_score.toFixed(4) : "N/A"}`}
            tooltip="In-distribution post-hoc calibrated frequency — NOT a clinically validated probability."
          />
          <MetricCard
            label="Normalized Entropy"
            value={
              result.uncertainty.entropy_norm !== null && result.uncertainty.entropy_norm !== undefined
                ? result.uncertainty.entropy_norm.toFixed(4)
                : "N/A"
            }
            subtitle={
              result.uncertainty.conformal_set
                ? `Conformal 90% set: [${result.uncertainty.conformal_set.join(", ")}]`
                : "1.0 = maximum boundary uncertainty"
            }
          />
          <MetricCard
            label="OOD Mahalanobis"
            value={
              result.ood_assessment.mahalanobis_distance !== null &&
              result.ood_assessment.mahalanobis_distance !== undefined
                ? result.ood_assessment.mahalanobis_distance.toFixed(3)
                : "N/A"
            }
            subtitle={
              result.ood_assessment.is_ood_flagged
                ? "Outside validation reference envelope"
                : `Missing: ${Math.round((result.input_quality.missing_fraction ?? 0) * 100)}%`
            }
            accent={result.ood_assessment.is_ood_flagged ? "amber" : "default"}
          />
        </div>

        {result.limitations.length > 0 && (
          <div className="mt-4 rounded border border-borderSubtle bg-canvas px-3 py-2 text-xs text-slateMuted">
            <span className="font-semibold text-navy">Research Scope: </span>
            {result.limitations.join(" ")}
          </div>
        )}
      </div>
    </div>
  );
}
