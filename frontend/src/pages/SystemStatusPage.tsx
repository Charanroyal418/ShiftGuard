import { useQuery } from "@tanstack/react-query";
import { shiftGuardApi } from "../api/client";
import { ErrorState } from "../components/ErrorState";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { StatusBadge } from "../components/StatusBadge";
import { getModelFriendlyName, getTaskFriendlyTitle } from "../utils/plainEnglish";

export function SystemStatusPage() {
  const healthQ = useQuery({ queryKey: ["health"], queryFn: shiftGuardApi.getHealth });
  const statusQ = useQuery({ queryKey: ["system-status"], queryFn: shiftGuardApi.getSystemStatus });
  const modelsQ = useQuery({ queryKey: ["models"], queryFn: shiftGuardApi.getModels });

  if (statusQ.isLoading || healthQ.isLoading) {
    return <LoadingSkeleton rows={6} />;
  }

  if (statusQ.isError || healthQ.isError || !statusQ.data || !healthQ.data) {
    const activeErr = statusQ.error ?? healthQ.error;
    return (
      <ErrorState
        title="Backend Service Unreachable"
        message={activeErr instanceof Error ? activeErr.message : "Unable to reach ShiftGuard API."}
        error={activeErr}
        onRetry={() => {
          healthQ.refetch();
          statusQ.refetch();
        }}
      />
    );
  }

  const st = statusQ.data;
  const h = healthQ.data;
  const models = modelsQ.data ?? [];

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-lg font-semibold text-navy">System Health</h2>
            <p className="mt-1 text-xs text-slateMuted">
              Live status of the ShiftGuard local service, trained assessment models, and research
              library.
            </p>
          </div>
          <StatusBadge
            status={h.status === "ok" ? "ok" : "warning"}
            label={h.status === "ok" ? "All Core Services Ready" : h.status}
          />
        </div>

        <div className="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-lg border border-borderSubtle bg-canvas/60 p-4">
            <div className="text-xs font-medium text-slateMuted">Service Connection</div>
            <div className="mt-1 font-display text-base font-semibold text-tealAccent">
              {h.status === "ok" ? "Connected" : h.status}
            </div>
            <p className="mt-1 text-xs text-slateMuted">Local server running smoothly</p>
          </div>
          <div className="rounded-lg border border-borderSubtle bg-canvas/60 p-4">
            <div className="text-xs font-medium text-slateMuted">Available Assessments</div>
            <div className="mt-1 font-display text-base font-semibold tabular-nums text-navy">
              {st.loaded_models_count} ready
            </div>
            <p className="mt-1 text-xs text-slateMuted">Pre-trained models loaded</p>
          </div>
          <div className="rounded-lg border border-borderSubtle bg-canvas/60 p-4">
            <div className="text-xs font-medium text-slateMuted">Medical Reference Library</div>
            <div className="mt-1 font-display text-base font-semibold tabular-nums text-navy">
              {st.retrieval_index_status.document_count ?? 0} articles
            </div>
            <p className="mt-1 text-xs text-slateMuted">
              {st.retrieval_index_status.ready ? "Indexed and searchable" : "Index loading"}
            </p>
          </div>
          <div className="rounded-lg border border-borderSubtle bg-canvas/60 p-4">
            <div className="text-xs font-medium text-slateMuted">Privacy &amp; Search Mode</div>
            <div className="mt-1 font-display text-base font-semibold text-navy">
              Local Source Quotes
            </div>
            <p className="mt-1 text-xs text-slateMuted">
              {st.generation_service_status.patient_data_never_sent_externally !== false
                ? "Inputs stay local, never sent externally"
                : "Research mode"}
            </p>
          </div>
        </div>
      </section>

      <details className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
        <summary className="cursor-pointer text-xs font-semibold text-navy">
          Technical Details (Loaded Models, Versions &amp; Internal Modules)
        </summary>
        <div className="mt-5 space-y-6 border-t border-borderSubtle pt-5">
          <div>
            <h3 className="text-sm font-semibold text-navy">Loaded Assessment Models</h3>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-borderSubtle text-[11px] font-semibold uppercase tracking-wider text-slateMuted">
                    <th className="py-2 pr-4">Assessment</th>
                    <th className="py-2 pr-4">Model</th>
                    <th className="py-2 pr-4">Version</th>
                    <th className="py-2 pr-4">Inputs</th>
                    <th className="py-2">Safety &amp; Explanations</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-borderSubtle/60">
                  {models.map((m) => (
                    <tr key={m.task_id}>
                      <td className="py-2.5 pr-4 font-medium text-navy">
                        {getTaskFriendlyTitle(m.task_id)}
                      </td>
                      <td className="py-2.5 pr-4 text-slateMuted">
                        {getModelFriendlyName(m.model_name)}
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-[11px] text-slateMuted">
                        {m.model_version}
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-[11px] text-slateMuted">
                        {m.raw_input_feature_count} raw → {m.transformed_feature_count} encoded
                      </td>
                      <td className="py-2.5">
                        <StatusBadge
                          status={m.reliability_ready && m.explainability_ready ? "ready" : "warning"}
                          label={
                            m.reliability_ready && m.explainability_ready ? "Ready" : "Partial"
                          }
                        />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div>
            <h3 className="text-sm font-semibold text-navy">Pipeline Components</h3>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-borderSubtle text-[11px] font-semibold uppercase tracking-wider text-slateMuted">
                    <th className="py-2 pr-3">Phase</th>
                    <th className="py-2 pr-4">Component</th>
                    <th className="py-2 pr-4">Status</th>
                    <th className="py-2">Notes</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-borderSubtle/60">
                  {st.modules.map((m) => (
                    <tr key={`${m.phase}-${m.name}`}>
                      <td className="py-2 pr-3 font-mono text-slateMuted">{m.phase}</td>
                      <td className="py-2 pr-4 font-mono text-navy">{m.name}</td>
                      <td className="py-2 pr-4">
                        <StatusBadge
                          status={
                            m.status === "ready" || m.status === "literature_research_only"
                              ? "ready"
                              : "caution"
                          }
                          label={m.status === "ready" ? "Active" : "Literature Mode"}
                        />
                      </td>
                      <td className="py-2 text-slateMuted">{m.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-lg border border-borderSubtle bg-canvas/50 p-3.5 font-mono text-[11px] text-slateMuted">
            API {st.version} · Index {st.retrieval_index_status.index_version ?? "N/A"} · Semantic{" "}
            {st.retrieval_index_status.semantic_backend ?? "bm25"} · Chunks{" "}
            {st.retrieval_index_status.chunk_count ?? 0}
          </div>
        </div>
      </details>
    </div>
  );
}
