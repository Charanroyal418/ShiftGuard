import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight } from "lucide-react";
import { shiftGuardApi } from "../api/client";
import { useResearchSession } from "../context/SessionContext";
import { EmptyState } from "../components/EmptyState";
import { ErrorState } from "../components/ErrorState";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { MetricCard } from "../components/MetricCard";
import { StatusBadge } from "../components/StatusBadge";
import { WarningBanner } from "../components/WarningBanner";

export function OverviewPage() {
  const { selectedTaskId, sessions, clearSessions } = useResearchSession();

  const statusQ = useQuery({ queryKey: ["system-status"], queryFn: shiftGuardApi.getSystemStatus });
  const tasksQ = useQuery({ queryKey: ["tasks"], queryFn: shiftGuardApi.getTasks });
  const modelsQ = useQuery({ queryKey: ["models"], queryFn: shiftGuardApi.getModels });
  const perfQ = useQuery({
    queryKey: ["performance", selectedTaskId],
    queryFn: () => shiftGuardApi.getModelPerformance(selectedTaskId),
    enabled: Boolean(selectedTaskId),
  });
  const ragEvalQ = useQuery({ queryKey: ["rag-eval"], queryFn: shiftGuardApi.getRagEvaluation });

  const testMetrics = perfQ.data?.test_metrics_at_selected_threshold;
  const ragSummary = ragEvalQ.data?.rag_answer_evaluation;

  return (
    <div className="space-y-6">
      <WarningBanner variant="warning" title="Academic Research Prototype — Not Clinically Validated">
        ShiftGuard evaluates machine learning reliability, distribution shift, uncertainty abstention,
        SHAP attributions, and literature retrieval on research benchmarks. Outputs are experimental
        and must NEVER be used for clinical diagnosis or acute emergency triage.
      </WarningBanner>

      <div className="flex flex-wrap items-center justify-between gap-4 rounded-md border border-borderSubtle bg-surface p-5 shadow-sm">
        <div className="max-w-2xl">
          <h2 className="text-lg font-bold text-navy">
            ShiftGuard Clinical AI Reliability &amp; Research Platform
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-slateMuted">
            Unified workbench integrating frozen Phase 4 models, Phase 5 calibration/OOD/abstention
            policies, Phase 6 SHAP explainability, and Phase 7 citation-verified biomedical evidence
            retrieval.
          </p>
        </div>
        <Link
          to="/assess"
          className="inline-flex items-center gap-2 rounded-md bg-tealAccent px-4 py-2 text-xs font-semibold text-white hover:bg-tealAccent/90"
        >
          Start Clinical Assessment <ArrowRight className="h-3.5 w-3.5" />
        </Link>
      </div>

      {statusQ.isLoading ? (
        <LoadingSkeleton rows={2} />
      ) : statusQ.isError || !statusQ.data ? (
        <ErrorState
          message={statusQ.error?.message ?? "Backend status payload unavailable."}
          onRetry={() => statusQ.refetch()}
        />
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            label="Loaded Models"
            value={statusQ.data.loaded_models_count}
            subtitle={`${tasksQ.data?.length ?? 0} total registered tasks`}
            accent="teal"
          />
          <MetricCard
            label="Active Benchmark Test AUC"
            value={
              testMetrics?.roc_auc !== null && testMetrics?.roc_auc !== undefined
                ? testMetrics.roc_auc.toFixed(3)
                : "Pending"
            }
            subtitle={perfQ.data ? `${perfQ.data.task_id} (${perfQ.data.model_name})` : "Select a model"}
            tooltip="Held-out test ROC-AUC measured on frozen Phase 4 evaluation split."
          />
          <MetricCard
            label="Evidence Index"
            value={
              statusQ.data.retrieval_index_status.ready
                ? `${statusQ.data.retrieval_index_status.document_count ?? 0} docs`
                : "Not built"
            }
            subtitle={`${statusQ.data.retrieval_index_status.chunk_count ?? 0} chunks (${
              statusQ.data.retrieval_index_status.semantic_backend ?? "unavailable"
            })`}
            accent={statusQ.data.retrieval_index_status.ready ? "teal" : "amber"}
          />
          <MetricCard
            label="RAG Citation Validity"
            value={
              ragSummary
                ? `${Math.round(ragSummary.citation_validity_rate * 100)}%`
                : "Not evaluated"
            }
            subtitle={
              ragSummary
                ? `Support: ${Math.round(ragSummary.citation_support_rate * 100)}% (n=${ragSummary.n_eval_questions})`
                : "Run Phase 7 eval"
            }
          />
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <section className="rounded-md border border-borderSubtle bg-surface p-5 shadow-sm lg:col-span-2">
          <div className="flex items-center justify-between border-b border-borderSubtle pb-3">
            <h3 className="text-sm font-semibold text-navy">Registered Prediction Tasks</h3>
            <Link to="/performance" className="text-xs font-medium text-tealAccent hover:underline">
              Inspect Evaluation Metrics
            </Link>
          </div>
          {tasksQ.isLoading ? (
            <div className="mt-4">
              <LoadingSkeleton rows={4} />
            </div>
          ) : tasksQ.isError ? (
            <div className="mt-4">
              <ErrorState message={tasksQ.error.message} />
            </div>
          ) : (
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-borderSubtle bg-canvas text-[11px] uppercase text-slateMuted">
                  <tr>
                    <th className="px-3 py-2">Task ID</th>
                    <th className="px-3 py-2">Modality</th>
                    <th className="px-3 py-2">Model</th>
                    <th className="px-3 py-2">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-borderSubtle">
                  {(tasksQ.data ?? []).map((t) => (
                    <tr key={t.task_id}>
                      <td className="px-3 py-2.5 font-mono font-medium text-navy">{t.task_id}</td>
                      <td className="px-3 py-2.5 text-slateMuted">{t.input_modality}</td>
                      <td className="px-3 py-2.5 font-mono text-navy">
                        {t.selected_model ?? "None"}
                      </td>
                      <td className="px-3 py-2.5">
                        <StatusBadge status={t.status} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="rounded-md border border-borderSubtle bg-surface p-5 shadow-sm">
          <div className="flex items-center justify-between border-b border-borderSubtle pb-3">
            <h3 className="text-sm font-semibold text-navy">In-Memory Session History</h3>
            {sessions.length > 0 && (
              <button
                type="button"
                onClick={clearSessions}
                className="text-xs font-medium text-criticalRed hover:underline"
              >
                Clear
              </button>
            )}
          </div>
          <div className="mt-3">
            {sessions.length === 0 ? (
              <EmptyState
                title="No assessments in this browser session"
                description="Clinical inputs are kept strictly in memory and are never persisted automatically."
              />
            ) : (
              <ul className="space-y-2 text-xs">
                {sessions.map((s) => (
                  <li
                    key={s.id}
                    className="flex items-center justify-between rounded border border-borderSubtle bg-canvas px-3 py-2"
                  >
                    <div>
                      <div className="font-mono font-medium text-navy">{s.taskId}</div>
                      <div className="text-[11px] text-slateMuted">{s.id}</div>
                    </div>
                    <StatusBadge status={s.prediction.prediction_status} />
                  </li>
                ))}
              </ul>
            )}
          </div>
          {modelsQ.data && modelsQ.data.length > 0 && (
            <div className="mt-4 border-t border-borderSubtle pt-3 text-[11px] text-slateMuted">
              Loaded versions:{" "}
              {modelsQ.data.map((m) => `${m.task_id} (${m.model_version})`).join(", ")}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
