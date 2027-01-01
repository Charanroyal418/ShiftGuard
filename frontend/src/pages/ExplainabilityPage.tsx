import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { shiftGuardApi } from "../api/client";
import { useResearchSession } from "../context/SessionContext";
import type { FeatureContributionItem } from "../types/api";
import { EmptyState } from "../components/EmptyState";
import { ErrorState } from "../components/ErrorState";
import { FeatureContributionChart } from "../components/FeatureContributionChart";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { getFeatureFriendlyName, getTaskFriendlyTitle } from "../utils/plainEnglish";

function formatInputForUser(f: FeatureContributionItem): string {
  if (f.raw_value !== null && f.raw_value !== undefined) {
    const unit = f.unit && f.unit !== "numeric" && f.unit !== "category" ? ` ${f.unit}` : "";
    return `${f.raw_value}${unit}`;
  }
  const comps = f.transformed_components ?? f.components ?? [];
  if (f.is_engineered || comps.some((c) => c.component_type === "engineered_numeric")) {
    return "Calculated from inputs";
  }
  return "Not provided";
}

export function ExplainabilityPage() {
  const { activeSession, selectedTaskId } = useResearchSession();
  const matchingSession =
    activeSession && activeSession.taskId === selectedTaskId ? activeSession : null;
  const taskId = selectedTaskId || activeSession?.taskId || "heart_disease_cleveland";

  const globalQ = useQuery({
    queryKey: ["global-xai", taskId],
    queryFn: () => shiftGuardApi.getGlobalExplanation(taskId),
    enabled: Boolean(taskId),
  });

  const localExp = matchingSession?.prediction.explanation;
  const isAccepted = localExp?.prediction_status === "ACCEPTED" && (localExp.feature_contributions?.length ?? 0) > 0;
  const positiveContribs = (localExp?.feature_contributions ?? []).filter((f) => f.contribution >= 0);
  const negativeContribs = (localExp?.feature_contributions ?? []).filter((f) => f.contribution < 0);

  const globalItems = (globalQ.data?.global_explanation.top_grouped_original_features ?? []).map(
    (g) => ({
      feature: g.feature,
      contribution: g.mean_abs_shap,
    }),
  );

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
        <h2 className="font-display text-lg font-semibold text-navy">What Influenced the Result?</h2>
        <p className="mt-1 text-xs leading-relaxed text-slateMuted">
          See which entered measurements pushed the model&apos;s score higher or lower for your
          assessment. These insights explain how the model weighed the numbers — they do not prove
          medical cause and effect.
        </p>
      </section>

      {matchingSession && localExp ? (
        isAccepted ? (
          <div className="space-y-6">
            <FeatureContributionChart
              title={`Key Factors for This Assessment (${getTaskFriendlyTitle(matchingSession.taskId)})`}
              items={localExp.feature_contributions}
              scaleLabel={localExp.output_scale}
            />

            <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
              <div className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
                <h3 className="text-sm font-semibold text-navy">
                  Factors that increased the model&apos;s predicted score
                </h3>
                {positiveContribs.length === 0 ? (
                  <p className="mt-3 text-xs text-slateMuted">
                    None of the measurements pushed the score upward.
                  </p>
                ) : (
                  <ul className="mt-3 space-y-2.5 text-xs">
                    {positiveContribs.map((f) => (
                      <li
                        key={f.feature}
                        className="flex items-center justify-between border-b border-borderSubtle/60 pb-2 last:border-b-0 last:pb-0"
                      >
                        <div>
                          <div className="font-medium text-navy">
                            {getFeatureFriendlyName(f.feature)}
                          </div>
                          <div className="text-[11px] text-slateMuted">
                            Value: {formatInputForUser(f)}
                          </div>
                        </div>
                        <span className="font-mono text-xs font-semibold tabular-nums text-warnAmber">
                          +{f.contribution.toFixed(3)}
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>

              <div className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
                <h3 className="text-sm font-semibold text-navy">
                  Factors that decreased the model&apos;s predicted score
                </h3>
                {negativeContribs.length === 0 ? (
                  <p className="mt-3 text-xs text-slateMuted">
                    None of the top measurements pulled the score downward.
                  </p>
                ) : (
                  <ul className="mt-3 space-y-2.5 text-xs">
                    {negativeContribs.map((f) => (
                      <li
                        key={f.feature}
                        className="flex items-center justify-between border-b border-borderSubtle/60 pb-2 last:border-b-0 last:pb-0"
                      >
                        <div>
                          <div className="font-medium text-navy">
                            {getFeatureFriendlyName(f.feature)}
                          </div>
                          <div className="text-[11px] text-slateMuted">
                            Value: {formatInputForUser(f)}
                          </div>
                        </div>
                        <span className="font-mono text-xs font-semibold tabular-nums text-tealAccent">
                          {f.contribution.toFixed(3)}
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>

            {localExp.plain_language_summary && (
              <div className="rounded-xl border border-borderSubtle bg-surface p-5 text-xs leading-relaxed text-slateMuted shadow-card">
                <span className="font-semibold text-navy">Summary: </span>
                {localExp.plain_language_summary}
              </div>
            )}

            <details className="rounded-xl border border-borderSubtle bg-surface px-5 py-4 text-xs shadow-card">
              <summary className="cursor-pointer font-medium text-navy">
                Technical Details (SHAP explainer &amp; raw values)
              </summary>
              <div className="mt-3 space-y-3 border-t border-borderSubtle pt-3">
                <p className="font-mono text-[11px] text-slateMuted">
                  session_id: {matchingSession.id} · method: {localExp.explanation_method} · scale:{" "}
                  {localExp.output_scale}
                  {localExp.additivity_max_abs_error !== null &&
                  localExp.additivity_max_abs_error !== undefined
                    ? ` · additivity_max_err: ${localExp.additivity_max_abs_error}`
                    : ""}
                </p>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-borderSubtle bg-canvas text-[11px] text-slateMuted">
                      <tr>
                        <th className="px-3 py-2">Raw Key</th>
                        <th className="px-3 py-2">Input</th>
                        <th className="px-3 py-2">SHAP Value</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-borderSubtle font-mono text-[11px]">
                      {localExp.feature_contributions.map((f) => (
                        <tr key={f.feature}>
                          <td className="px-3 py-2 text-navy">{f.feature}</td>
                          <td className="px-3 py-2 text-slateMuted">{formatInputForUser(f)}</td>
                          <td className="px-3 py-2 text-navy">
                            {f.contribution >= 0 ? `+${f.contribution.toFixed(4)}` : f.contribution.toFixed(4)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </details>
          </div>
        ) : (
          <div className="rounded-xl border border-amber-200 bg-warmSand/70 p-5 text-xs text-navy shadow-card">
            <div className="font-semibold">Factor breakdown withheld</div>
            <p className="mt-1 text-slateMuted">
              Because no prediction result could be safely given for this entry, individual factor
              weights were not issued.
            </p>
          </div>
        )
      ) : (
        <EmptyState
          title="No assessment completed yet"
          description="Run an assessment first to see which measurements had the biggest impact on the result."
          action={
            <Link
              to="/assess"
              className="inline-block rounded-lg bg-tealAccent px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-tealAccent/90"
            >
              Start Assessment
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
          <FeatureContributionChart
            title={`Overall Most Important Factors (${getTaskFriendlyTitle(taskId)})`}
            items={globalItems}
            scaleLabel={globalQ.data.global_explanation.output_scale}
          />
          <details className="rounded-xl border border-borderSubtle bg-surface px-5 py-4 text-xs shadow-card">
            <summary className="cursor-pointer font-medium text-navy">
              Technical Details (Global SHAP Verification Metrics)
            </summary>
            <dl className="mt-3 grid grid-cols-1 gap-3 border-t border-borderSubtle pt-3 font-mono text-[11px] sm:grid-cols-4">
              <div>
                <dt className="text-slateMuted">Explainer Method</dt>
                <dd className="text-navy">{globalQ.data.global_explanation.explainer_method}</dd>
              </div>
              <div>
                <dt className="text-slateMuted">SHAP vs Permutation ρ</dt>
                <dd className="text-navy">
                  {globalQ.data.global_explanation.agreement_metrics.shap_vs_permutation_spearman ??
                    "N/A"}
                </dd>
              </div>
              <div>
                <dt className="text-slateMuted">Additivity Max Err</dt>
                <dd className="text-navy">
                  {globalQ.data.quality_and_faithfulness?.additivity_max_abs_error ?? "N/A"}
                </dd>
              </div>
              <div>
                <dt className="text-slateMuted">Top-3 Mask Prob Drop</dt>
                <dd className="text-navy">
                  {globalQ.data.quality_and_faithfulness?.faithfulness_top3_pos_mask_mean_prob_drop ??
                    "N/A"}
                </dd>
              </div>
            </dl>
          </details>
        </div>
      ) : null}
    </div>
  );
}
