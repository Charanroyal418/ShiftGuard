import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { shiftGuardApi } from "../api/client";
import { useResearchSession } from "../context/SessionContext";
import { EmptyState } from "../components/EmptyState";
import { ErrorState } from "../components/ErrorState";
import { FeatureContributionChart } from "../components/FeatureContributionChart";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { MetricCard } from "../components/MetricCard";
import { WarningBanner } from "../components/WarningBanner";

export function ExplainabilityPage() {
  const { activeSession, selectedTaskId } = useResearchSession();
  const taskId = activeSession?.taskId ?? selectedTaskId;

  const globalQ = useQuery({
    queryKey: ["global-xai", taskId],
    queryFn: () => shiftGuardApi.getGlobalExplanation(taskId),
    enabled: Boolean(taskId),
  });

  const localExp = activeSession?.prediction.explanation;
  const globalItems = (globalQ.data?.global_explanation.top_grouped_original_features ?? []).map(
    (g) => ({
      feature: g.feature,
      contribution: g.mean_abs_shap,
    }),
  );

  return (
    <div className="space-y-6">
      <WarningBanner variant="info" title="Interpreting SHAP Feature Attributions Safely">
        SHAP values measure statistical contribution to the trained model&apos;s output (either
        probability or log-odds relative to training background) — NEVER causal medical proof or
        clinical intervention guidance.
      </WarningBanner>

      {localExp ? (
        localExp.prediction_status === "ACCEPTED" && localExp.feature_contributions.length > 0 ? (
          <div className="space-y-4">
            <FeatureContributionChart
              title={`Local Prediction Explanation (${localExp.explanation_method})`}
              items={localExp.feature_contributions}
              scaleLabel={localExp.output_scale}
            />
            <div className="rounded-md border border-borderSubtle bg-surface p-5 shadow-sm">
              <h3 className="text-sm font-semibold text-navy">Feature Value &amp; Attribution Table</h3>
              {localExp.plain_language_summary && (
                <p className="mt-1 text-xs leading-relaxed text-slateMuted">
                  {localExp.plain_language_summary}
                </p>
              )}
              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-borderSubtle bg-canvas text-[11px] uppercase text-slateMuted">
                    <tr>
                      <th className="px-3 py-2">Feature</th>
                      <th className="px-3 py-2">Input Value</th>
                      <th className="px-3 py-2">Unit</th>
                      <th className="px-3 py-2">SHAP ({localExp.output_scale})</th>
                      <th className="px-3 py-2">Direction</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-borderSubtle">
                    {localExp.feature_contributions.map((f) => (
                      <tr key={f.feature}>
                        <td className="px-3 py-2 font-mono font-medium text-navy">{f.feature}</td>
                        <td className="px-3 py-2 font-mono text-navy">
                          {f.raw_value === null || f.raw_value === undefined
                            ? "missing"
                            : String(f.raw_value)}
                        </td>
                        <td className="px-3 py-2 text-slateMuted">{f.unit ?? "-"}</td>
                        <td
                          className={`px-3 py-2 font-mono font-medium ${
                            f.contribution >= 0 ? "text-criticalRed" : "text-tealAccent"
                          }`}
                        >
                          {f.contribution >= 0 ? `+${f.contribution.toFixed(4)}` : f.contribution.toFixed(4)}
                        </td>
                        <td className="px-3 py-2 text-slateMuted">
                          {f.contribution >= 0 ? "Toward positive class" : "Toward negative class"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        ) : (
          <WarningBanner
            variant="warning"
            title={`Local Explanation Not Emitted (${localExp.prediction_status ?? localExp.status})`}
          >
            {localExp.plain_language_summary ??
              localExp.reason ??
              "SHAP feature attributions are withheld when the reliability engine abstains or artifacts are unavailable."}
          </WarningBanner>
        )
      ) : (
        <EmptyState
          title="No local assessment explanation loaded"
          description="Submit an assessment with SHAP explanations enabled on the Clinical Assessment page to view individual feature contributions."
          action={
            <Link
              to="/assess"
              className="rounded-md bg-tealAccent px-4 py-2 text-xs font-semibold text-white hover:bg-tealAccent/90"
            >
              Assess Synthetic Case
            </Link>
          }
        />
      )}

      {globalQ.isLoading ? (
        <LoadingSkeleton rows={4} />
      ) : globalQ.isError ? (
        <ErrorState message={globalQ.error.message} />
      ) : globalQ.data ? (
        <div className="space-y-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricCard
              label="Explainer Method"
              value={globalQ.data.global_explanation.explainer_method}
              subtitle={`Scale: ${globalQ.data.global_explanation.output_scale}`}
            />
            <MetricCard
              label="SHAP vs Permutation ρ"
              value={
                globalQ.data.global_explanation.agreement_metrics.shap_vs_permutation_spearman ??
                "N/A"
              }
              subtitle="Validation rank correlation"
            />
            <MetricCard
              label="Additivity Max Err"
              value={
                globalQ.data.quality_and_faithfulness?.additivity_max_abs_error !== undefined
                  ? String(globalQ.data.quality_and_faithfulness.additivity_max_abs_error)
                  : "N/A"
              }
              subtitle="Sum(SHAP) + base vs output"
              accent="teal"
            />
            <MetricCard
              label="Top-3 Mask Prob Drop"
              value={
                globalQ.data.quality_and_faithfulness?.faithfulness_top3_pos_mask_mean_prob_drop !==
                undefined
                  ? String(
                      globalQ.data.quality_and_faithfulness.faithfulness_top3_pos_mask_mean_prob_drop,
                    )
                  : "N/A"
              }
              subtitle="Faithfulness check on val"
            />
          </div>
          <FeatureContributionChart
            title={`Global Grouped Mean |SHAP| Importance (${taskId})`}
            items={globalItems}
            scaleLabel={globalQ.data.global_explanation.output_scale}
          />
        </div>
      ) : null}
    </div>
  );
}
