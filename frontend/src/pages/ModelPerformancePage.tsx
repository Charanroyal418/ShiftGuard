import { useQuery } from "@tanstack/react-query";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { shiftGuardApi } from "../api/client";
import { useResearchSession } from "../context/SessionContext";
import { ConfusionMatrix } from "../components/ConfusionMatrix";
import { EmptyState } from "../components/EmptyState";
import { ErrorState } from "../components/ErrorState";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { StatusBadge } from "../components/StatusBadge";
import { getModelFriendlyName, getTaskFriendlyTitle } from "../utils/plainEnglish";

function fmtPct(v: number | null | undefined): string {
  return v === null || v === undefined ? "N/A" : `${(v * 100).toFixed(1)}%`;
}

export function ModelPerformancePage() {
  const { selectedTaskId, setSelectedTaskId } = useResearchSession();

  const modelsQ = useQuery({ queryKey: ["models"], queryFn: shiftGuardApi.getModels });
  const perfQ = useQuery({
    queryKey: ["performance", selectedTaskId],
    queryFn: () => shiftGuardApi.getModelPerformance(selectedTaskId),
    enabled: Boolean(selectedTaskId),
  });

  const perf = perfQ.data;
  const valM = perf?.validation_metrics;
  const testM = perf?.test_metrics_at_selected_threshold;
  const calBins =
    perf?.reliability_summary?.calibration?.test_after_selected?.reliability_bins ??
    perf?.reliability_summary?.calibration?.validation_comparison?.[
      perf?.reliability_summary?.calibration?.selected_method ?? "uncalibrated"
    ]?.reliability_bins ??
    [];

  const calChartData = calBins
    .filter(
      (b) =>
        b.count > 0 &&
        b.mean_pred_prob !== null &&
        b.mean_pred_prob !== undefined &&
        b.empirical_positive_rate !== null &&
        b.empirical_positive_rate !== undefined,
    )
    .map((b) => ({
      predicted: Number(b.mean_pred_prob.toFixed(3)),
      empirical: Number(b.empirical_positive_rate.toFixed(3)),
      count: b.count,
    }));

  return (
    <div className="space-y-6">
      <section className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
        <div>
          <h2 className="font-display text-lg font-semibold text-navy">
            How Well the Models Perform
          </h2>
          <p className="mt-1 text-xs text-slateMuted">
            Measured on held-out test records that were never used during training.
          </p>
        </div>

        <div className="flex w-full min-w-0 flex-wrap items-center gap-2 sm:w-auto">
          <label htmlFor="perf-model-select" className="shrink-0 text-xs font-medium text-navy">
            Assessment:
          </label>
          <select
            id="perf-model-select"
            value={selectedTaskId}
            onChange={(e) => setSelectedTaskId(e.target.value)}
            className="w-full min-w-0 max-w-full truncate rounded-lg border border-borderSubtle bg-surface px-3 py-1.5 text-xs font-medium text-navy sm:w-auto"
          >
            {(modelsQ.data ?? []).map((m) => (
              <option key={m.task_id} value={m.task_id}>
                {getTaskFriendlyTitle(m.task_id)} ({getModelFriendlyName(m.model_name)})
              </option>
            ))}
          </select>
        </div>
      </section>

      {perfQ.isLoading ? (
        <LoadingSkeleton rows={6} />
      ) : perfQ.isError ? (
        <ErrorState message={perfQ.error.message} onRetry={() => perfQ.refetch()} />
      ) : !perf ? (
        <EmptyState
          title="No evaluation data loaded"
          description="Select an assessment above to view its measured test accuracy and calibration."
        />
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
              <div className="text-xs font-medium text-slateMuted">Overall Test Accuracy</div>
              <div className="mt-1.5 font-display text-2xl font-semibold tabular-nums text-tealAccent">
                {fmtPct(testM?.accuracy)}
              </div>
              <p className="mt-1 text-xs text-slateMuted">
                Tested on {testM?.n_samples ?? "?"} unseen records
              </p>
            </div>
            <div className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
              <div className="text-xs font-medium text-slateMuted">
                Condition Detection (Sensitivity)
              </div>
              <div className="mt-1.5 font-display text-2xl font-semibold tabular-nums text-navy">
                {fmtPct(testM?.recall_sensitivity)}
              </div>
              <p className="mt-1 text-xs text-slateMuted">
                How often positive cases are caught
              </p>
            </div>
            <div className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
              <div className="text-xs font-medium text-slateMuted">
                Healthy Recognition (Specificity)
              </div>
              <div className="mt-1.5 font-display text-2xl font-semibold tabular-nums text-navy">
                {fmtPct(testM?.specificity)}
              </div>
              <p className="mt-1 text-xs text-slateMuted">
                How often negative cases stay clear
              </p>
            </div>
            <div className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
              <div className="text-xs font-medium text-slateMuted">
                Separation Score (ROC-AUC)
              </div>
              <div className="mt-1.5 font-display text-2xl font-semibold tabular-nums text-navy">
                {testM?.roc_auc !== null && testM?.roc_auc !== undefined
                  ? testM.roc_auc.toFixed(3)
                  : "N/A"}
              </div>
              <p className="mt-1 text-xs text-slateMuted">
                1.000 = perfect separation
              </p>
            </div>
          </div>

          <div className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-navy">
                  How Well Predicted Probabilities Match Reality
                </h3>
                <p className="mt-0.5 text-xs text-slateMuted">
                  Points near the dashed diagonal indicate well-calibrated probability estimates.
                </p>
              </div>
            </div>
            {calChartData.length > 0 ? (
              <div className="mt-4 h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={calChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E7E5E4" />
                    <XAxis dataKey="predicted" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <ReferenceLine
                      segment={[
                        { x: 0, y: 0 },
                        { x: 1, y: 1 },
                      ]}
                      stroke="#71717A"
                      strokeDasharray="4 4"
                    />
                    <Line
                      type="monotone"
                      dataKey="empirical"
                      name="Actual Positive Rate"
                      stroke="#0D6E6E"
                      strokeWidth={2}
                      dot={{ r: 3 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p className="mt-4 text-xs text-slateMuted">
                Probability curve data is not available for this assessment.
              </p>
            )}
          </div>

          {/* Academic Reviewer Technical Details */}
          <details className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
            <summary className="cursor-pointer text-xs font-semibold text-navy">
              Technical Details (Confusion Matrix, Splits &amp; Candidate Model Comparison)
            </summary>
            <div className="mt-5 space-y-6 border-t border-borderSubtle pt-5">
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                {testM?.confusion_matrix ? (
                  <ConfusionMatrix
                    matrix={testM.confusion_matrix}
                    title="Held-Out Test Confusion Matrix"
                  />
                ) : (
                  <EmptyState
                    title="Confusion matrix unavailable"
                    description="Saved test metrics did not include a 2x2 confusion matrix."
                  />
                )}
                <div className="rounded-xl border border-borderSubtle bg-canvas/50 p-5 text-xs">
                  <h4 className="font-semibold text-navy">Split &amp; Threshold Metadata</h4>
                  <dl className="mt-3 space-y-2 font-mono text-[11px]">
                    <div className="flex justify-between">
                      <dt className="text-slateMuted">Task ID / Model</dt>
                      <dd className="text-navy">
                        {perf.task_id} · {perf.model_name} ({perf.model_version})
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slateMuted">Train / Val / Test</dt>
                      <dd className="text-navy">
                        {perf.split_counts?.train ?? "?"} / {perf.split_counts?.val ?? "?"} /{" "}
                        {perf.split_counts?.test ?? "?"}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slateMuted">Decision Threshold</dt>
                      <dd className="text-navy">{perf.selected_threshold?.toFixed(4) ?? "0.5000"}</dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slateMuted">Validation ROC-AUC / Test PR-AUC</dt>
                      <dd className="text-navy">
                        {valM?.roc_auc?.toFixed(4) ?? "N/A"} / {testM?.pr_auc?.toFixed(4) ?? "N/A"}
                      </dd>
                    </div>
                  </dl>
                </div>
              </div>

              <div className="overflow-x-auto rounded-lg border border-borderSubtle">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-borderSubtle bg-canvas text-[11px] font-medium text-slateMuted">
                    <tr>
                      <th className="px-4 py-2.5">Candidate Model</th>
                      <th className="px-3 py-2.5">Role</th>
                      <th className="px-3 py-2.5">Train CV AUC</th>
                      <th className="px-3 py-2.5">Val AUC</th>
                      <th className="px-4 py-2.5">Test AUC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-borderSubtle">
                    {perf.model_comparisons.map((c, idx) => (
                      <tr key={`${c.experiment_id ?? c.model_name}-${idx}`}>
                        <td className="px-4 py-2.5 font-mono text-navy">{c.model_name}</td>
                        <td className="px-3 py-2.5">
                          <StatusBadge
                            status={c.selection_status === "selected" ? "accepted" : "pending"}
                            label={c.selection_status}
                          />
                        </td>
                        <td className="px-3 py-2.5 font-mono tabular-nums">
                          {c.cv_roc_auc_mean !== null && c.cv_roc_auc_mean !== undefined
                            ? c.cv_roc_auc_mean.toFixed(4)
                            : "N/A"}
                        </td>
                        <td className="px-3 py-2.5 font-mono tabular-nums">
                          {c.validation_metrics?.roc_auc?.toFixed(4) ?? "N/A"}
                        </td>
                        <td className="px-4 py-2.5 font-mono tabular-nums">
                          {c.test_metrics?.roc_auc !== null && c.test_metrics?.roc_auc !== undefined
                            ? c.test_metrics.roc_auc.toFixed(4)
                            : "Val-only"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </details>
        </>
      )}
    </div>
  );
}
