import type { ReliabilityEvaluateResponse } from "../types/api";
import {
  getCalibrationFriendlyLabel,
  getFriendlyRejectionExplanation,
  getUncertaintySummary,
} from "../utils/plainEnglish";
import { StatusBadge } from "./StatusBadge";

export function ReliabilityPanel({ data }: { data: ReliabilityEvaluateResponse }) {
  const relExp = data.reliability_explanation;
  const oodDet = data.ood_details;
  const thresholds = data.thresholds ?? {};
  const isAccepted = data.prediction_status === "ACCEPTED";

  const totalExpected = data.expected_feature_count ?? 0;
  const missCount =
    data.missing_count ?? (data.missing_features ? data.missing_features.length : null);
  const missPct =
    totalExpected > 0 && missCount !== null
      ? Math.round((missCount / totalExpected) * 100)
      : data.missing_fraction !== null && data.missing_fraction !== undefined
      ? Math.round(data.missing_fraction * 100)
      : 0;
  const completenessPct = Math.max(0, 100 - missPct);
  const maxMissPct = Math.round((thresholds.max_missing_fraction_allowed ?? 0.35) * 100);
  const infoPassed =
    !data.abstention_reasons.includes("MISSING_REQUIRED_FEATURES") &&
    !data.abstention_reasons.includes("INVALID_INPUT") &&
    !data.abstention_reasons.includes("LOW_SIGNAL_QUALITY");

  const uncertainty = getUncertaintySummary(data.uncertainty_score);
  const uncertaintyPassed = !data.abstention_reasons.includes("HIGH_UNCERTAINTY");
  const unusualPassed =
    !data.abstention_reasons.includes("OOD_DETECTED") &&
    !data.abstention_reasons.includes("OUT_OF_DISTRIBUTION");

  const friendlyReason = !isAccepted ? getFriendlyRejectionExplanation(
    {
      request_id: data.request_id,
      task_id: data.task_id,
      model_version: data.model_version,
      prediction_status: data.prediction_status,
      predicted_class: data.predicted_class,
      predicted_label: data.predicted_label,
      model_score: data.raw_score,
      calibrated_probability: data.calibrated_probability,
      uncertainty: { entropy_norm: data.uncertainty_score, entropy_threshold_norm: thresholds.entropy_threshold_norm },
      ood_assessment: { mahalanobis_distance: data.ood_score, mahalanobis_threshold: oodDet?.mahalanobis_threshold },
      input_quality: { missing_fraction: data.missing_fraction, max_missing_fraction_allowed: thresholds.max_missing_fraction_allowed },
      abstention_reasons: data.abstention_reasons,
      explanation: null,
      evidence: [],
      limitations: [],
      research_use_only: true,
    },
    data,
  ) : "All automatic information, uncertainty, and unusual-input safety checks passed.";

  return (
    <div className="space-y-5">
      {/* 4 Clean Plain-English Check Cards */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-navy">Information Check</h3>
            <StatusBadge
              status={infoPassed ? "pass" : "warning"}
              label={infoPassed ? "Passed" : "Needs attention"}
            />
          </div>
          <p className="mt-2 text-xs leading-relaxed text-slateMuted">
            {infoPassed
              ? `${completenessPct}% of expected patient items were provided and fall within realistic ranges.`
              : `${missPct}% of required items are missing or invalid (limit: ${maxMissPct}%).`}
          </p>
        </div>

        <div className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-navy">Uncertainty Level</h3>
            <StatusBadge
              status={uncertaintyPassed ? "pass" : "warning"}
              label={uncertaintyPassed ? `${uncertainty.level} uncertainty` : "Too uncertain"}
            />
          </div>
          <p className="mt-2 text-xs leading-relaxed text-slateMuted">
            {uncertaintyPassed
              ? uncertainty.description
              : "The model found this pattern borderline and avoided guessing."}
          </p>
        </div>

        <div className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-navy">Unusual Input Check</h3>
            <StatusBadge
              status={unusualPassed ? "pass" : "warning"}
              label={unusualPassed ? "Familiar pattern" : "Unusual input"}
            />
          </div>
          <p className="mt-2 text-xs leading-relaxed text-slateMuted">
            {unusualPassed
              ? "The entered measurements align reasonably with patterns seen in the training data."
              : "These measurements sit far outside the patient profiles the model learned from."}
          </p>
        </div>

        <div className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-navy">When a Result Cannot Be Given</h3>
            <StatusBadge
              status={isAccepted ? "accepted" : "abstained"}
              label={isAccepted ? "Result accepted" : "Result withheld"}
            />
          </div>
          <p className="mt-2 text-xs leading-relaxed text-slateMuted">{friendlyReason}</p>
        </div>
      </div>

      {/* Expandable Technical Details for Academic Reviewers */}
      <details className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
        <summary className="cursor-pointer text-xs font-semibold text-navy">
          Technical Details (Calibration, Entropy, Mahalanobis &amp; Isolation Forest Thresholds)
        </summary>

        <div className="mt-4 space-y-4 border-t border-borderSubtle pt-4">
          <dl className="grid grid-cols-1 gap-4 font-mono text-[11px] sm:grid-cols-2 lg:grid-cols-4">
            <div>
              <dt className="text-slateMuted">Probability Adjustment</dt>
              <dd className="mt-0.5 text-navy">
                {data.calibration_method ?? "uncalibrated"} (
                {getCalibrationFriendlyLabel(data.calibration_method)})
              </dd>
            </div>
            <div>
              <dt className="text-slateMuted">Normalized Entropy</dt>
              <dd className="mt-0.5 text-navy">
                {data.uncertainty_score?.toFixed(4) ?? "N/A"} (cutoff{" "}
                {thresholds.entropy_threshold_norm?.toFixed(4) ?? "N/A"})
              </dd>
            </div>
            <div>
              <dt className="text-slateMuted">Mahalanobis / Isolation Forest</dt>
              <dd className="mt-0.5 text-navy">
                {data.ood_score?.toFixed(3) ?? "N/A"} ({oodDet?.mahalanobis_threshold?.toFixed(3) ?? "N/A"}) ·{" "}
                {data.isolation_forest_score?.toFixed(3) ?? "N/A"} (
                {oodDet?.isolation_forest_threshold?.toFixed(3) ?? "N/A"}) · AND=
                {String(Boolean(oodDet?.is_ood_combined))}
              </dd>
            </div>
            <div>
              <dt className="text-slateMuted">Policy Version &amp; Conformal Set</dt>
              <dd className="mt-0.5 text-navy">
                {relExp?.policy_version ?? data.policy_version ?? "N/A"} ·{" "}
                {data.conformal_prediction_set
                  ? `[${data.conformal_prediction_set.join(", ")}]`
                  : "Deferred"}
              </dd>
            </div>
          </dl>

          {(relExp?.details?.length ?? 0) > 0 && (
            <div className="overflow-x-auto rounded-lg border border-borderSubtle">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-borderSubtle bg-canvas text-[11px] text-slateMuted">
                  <tr>
                    <th className="px-4 py-2">Check</th>
                    <th className="px-3 py-2">Measured</th>
                    <th className="px-3 py-2">Threshold</th>
                    <th className="px-4 py-2">Outcome</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-borderSubtle font-mono text-[11px]">
                  {relExp.details.map((item, idx) => (
                    <tr key={`${item.reason_code}-${idx}`}>
                      <td className="px-4 py-2 text-navy">{item.reason_code}</td>
                      <td className="px-3 py-2 text-navy">
                        {item.measured_score !== null && item.measured_score !== undefined
                          ? String(item.measured_score)
                          : "N/A"}
                      </td>
                      <td className="px-3 py-2 text-slateMuted">
                        {item.threshold !== null && item.threshold !== undefined
                          ? String(item.threshold)
                          : "N/A"}
                      </td>
                      <td className="px-4 py-2 text-slateMuted">{item.comparison}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </details>
    </div>
  );
}
