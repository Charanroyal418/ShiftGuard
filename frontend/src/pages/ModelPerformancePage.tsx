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
import { MetricCard } from "../components/MetricCard";
import { StatusBadge } from "../components/StatusBadge";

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

  const calChartData = calBins.map((b) => ({
    predicted: Number(b.mean_pred_prob.toFixed(3)),
    empirical: Number(b.empirical_positive_rate.toFixed(3)),
    count: b.count,
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-md border border-borderSubtle bg-surface p-4 shadow-sm">
        <div>
          <h2 className="text-base font-semibold text-navy">
            Saved Model Evaluation &amp; Calibration Performance
          </h2>
          <p className="text-xs text-slateMuted">
            Frozen Phase 4 training/validation/held-out test splits and Phase 5 calibration curves.
            No metrics are extrapolated or invented.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="perf-model-select" className="text-xs font-medium text-navy">
            Trained Model:
          </label>
          <select
            id="perf-model-select"
            value={selectedTaskId}
            onChange={(e) => setSelectedTaskId(e.target.value)}
            className="rounded border border-borderSubtle bg-surface px-3 py-1.5 text-xs font-medium text-navy"
          >
            {(modelsQ.data ?? []).map((m) => (
              <option key={m.task_id} value={m.task_id}>
                {m.task_id} — {m.model_name}
              </option>
            ))}
          </select>
        </div>
      </div>

      {perfQ.isLoading ? (
        <LoadingSkeleton rows={6} />
      ) : perfQ.isError ? (
        <ErrorState message={perfQ.error.message} onRetry={() => perfQ.refetch()} />
      ) : !perf ? (
        <EmptyState
          title="No model performance report loaded"
          description="Select a trained model task to view saved validation and test metrics."
        />
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <MetricCard
              label="Held-Out Test ROC-AUC"
              value={testM?.roc_auc !== null && testM?.roc_auc !== undefined ? testM.roc_auc.toFixed(4) : "N/A"}
              subtitle={
                perf.test_bootstrap_ci?.roc_auc
                  ? `95% CI: [${perf.test_bootstrap_ci.roc_auc.lower.toFixed(3)}, ${perf.test_bootstrap_ci.roc_auc.upper.toFixed(3)}]`
                  : `n=${testM?.n_samples ?? "?"}`
              }
              accent="teal"
            />
            <MetricCard
              label="Test PR-AUC"
              value={testM?.pr_auc !== null && testM?.pr_auc !== undefined ? testM.pr_auc.toFixed(4) : "N/A"}
              subtitle={`Validation AUC: ${valM?.roc_auc?.toFixed(4) ?? "N/A"}`}
            />
            <MetricCard
              label="Test Accuracy / F1"
              value={`${fmtPct(testM?.accuracy)} / ${fmtPct(testM?.f1)}`}
              subtitle={`Precision: ${fmtPct(testM?.precision)}`}
            />
            <MetricCard
              label="Sensitivity / Specificity"
              value={`${fmtPct(testM?.recall_sensitivity)} / ${fmtPct(testM?.specificity)}`}
              subtitle={`Threshold: ${perf.selected_threshold?.toFixed(3) ?? "0.500"}`}
            />
            <MetricCard
              label="Split Counts"
              value={perf.split_counts?.total ?? "N/A"}
              subtitle={`Train ${perf.split_counts?.train ?? "?"} / Val ${perf.split_counts?.val ?? "?"} / Test ${perf.split_counts?.test ?? "?"}`}
            />
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {testM?.confusion_matrix ? (
              <ConfusionMatrix
                matrix={testM.confusion_matrix}
                title="Held-Out Test Confusion Matrix (Selected Threshold)"
              />
            ) : (
              <EmptyState
                title="Confusion matrix unavailable"
                description="Saved test metrics did not include a 2x2 confusion matrix."
              />
            )}

            <div className="rounded-md border border-borderSubtle bg-surface p-4 shadow-sm">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-semibold uppercase tracking-wide text-navy">
                  Calibration Curve (Predicted vs Empirical)
                </h4>
                <span className="font-mono text-[11px] text-slateMuted">
                  method: {perf.reliability_summary?.calibration?.selected_method ?? "N/A"}
                </span>
              </div>
              {calChartData.length > 0 ? (
                <div className="mt-3 h-52 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={calChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis dataKey="predicted" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <ReferenceLine
                        segment={[
                          { x: 0, y: 0 },
                          { x: 1, y: 1 },
                        ]}
                        stroke="#64748B"
                        strokeDasharray="4 4"
                      />
                      <Line
                        type="monotone"
                        dataKey="empirical"
                        name="Empirical Positive Rate"
                        stroke="#0F766E"
                        strokeWidth={2}
                        dot={{ r: 3 }}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="mt-4 text-xs text-slateMuted">
                  Calibration bin data not available for this task.
                </p>
              )}
            </div>
          </div>

          <section className="rounded-md border border-borderSubtle bg-surface p-5 shadow-sm">
            <h3 className="text-sm font-semibold text-navy">
              Candidate Model Family Comparison (Strict Train CV + Validation Selection)
            </h3>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-borderSubtle bg-canvas text-[11px] uppercase text-slateMuted">
                  <tr>
                    <th className="px-3 py-2">Model Family</th>
                    <th className="px-3 py-2">Role</th>
                    <th className="px-3 py-2">Train CV AUC</th>
                    <th className="px-3 py-2">Val AUC</th>
                    <th className="px-3 py-2">Val F1</th>
                    <th className="px-3 py-2">Test AUC (Frozen)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-borderSubtle">
                  {perf.model_comparisons.map((c) => (
                    <tr key={c.experiment_id}>
                      <td className="px-3 py-2 font-mono font-medium text-navy">{c.model_name}</td>
                      <td className="px-3 py-2">
                        <StatusBadge
                          status={c.selection_status === "selected" ? "accepted" : "pending"}
                          label={c.selection_status}
                        />
                      </td>
                      <td className="px-3 py-2 font-mono">
                        {c.cv_roc_auc_mean !== null ? c.cv_roc_auc_mean.toFixed(4) : "N/A"}
                      </td>
                      <td className="px-3 py-2 font-mono">
                        {c.validation_metrics?.roc_auc?.toFixed(4) ?? "N/A"}
                      </td>
                      <td className="px-3 py-2 font-mono">
                        {c.validation_metrics?.f1?.toFixed(4) ?? "N/A"}
                      </td>
                      <td className="px-3 py-2 font-mono">
                        {c.test_metrics?.roc_auc !== null && c.test_metrics?.roc_auc !== undefined
                          ? c.test_metrics.roc_auc.toFixed(4)
                          : "Val-only candidate"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
