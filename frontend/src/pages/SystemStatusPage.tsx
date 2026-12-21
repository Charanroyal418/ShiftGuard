import { useQuery } from "@tanstack/react-query";
import { shiftGuardApi } from "../api/client";
import { ErrorState } from "../components/ErrorState";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { MetricCard } from "../components/MetricCard";
import { StatusBadge } from "../components/StatusBadge";

export function SystemStatusPage() {
  const healthQ = useQuery({ queryKey: ["health"], queryFn: shiftGuardApi.getHealth });
  const statusQ = useQuery({ queryKey: ["system-status"], queryFn: shiftGuardApi.getSystemStatus });
  const modelsQ = useQuery({ queryKey: ["models"], queryFn: shiftGuardApi.getModels });

  if (statusQ.isLoading || healthQ.isLoading) {
    return <LoadingSkeleton rows={6} />;
  }

  if (statusQ.isError || healthQ.isError) {
    return (
      <ErrorState
        title="Backend Service Unreachable"
        message={
          statusQ.error?.message ??
          healthQ.error?.message ??
          "Could not connect to ShiftGuard API."
        }
        onRetry={() => {
          healthQ.refetch();
          statusQ.refetch();
        }}
      />
    );
  }

  const st = statusQ.data;
  const health = healthQ.data;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="API Connection"
          value={health?.status === "ok" ? "Connected" : "Degraded"}
          subtitle={`v${st?.version} (${health?.environment})`}
          accent="teal"
        />
        <MetricCard
          label="Loaded Models"
          value={st?.loaded_models_count ?? 0}
          subtitle={`${health?.components.xai_ready_tasks ?? 0} XAI adapters ready`}
        />
        <MetricCard
          label="Retrieval Index"
          value={st?.retrieval_index_status.ready ? "Ready" : "Not Built"}
          subtitle={`${st?.retrieval_index_status.document_count ?? 0} docs · ${
            st?.retrieval_index_status.chunk_count ?? 0
          } chunks`}
          accent={st?.retrieval_index_status.ready ? "teal" : "amber"}
        />
        <MetricCard
          label="Generation Mode"
          value={st?.generation_service_status.external_llm_enabled ? "External LLM" : "Extractive Only"}
          subtitle={`Provider: ${st?.generation_service_status.provider ?? "none"}`}
        />
      </div>

      <section className="rounded-md border border-borderSubtle bg-surface p-5 shadow-sm">
        <h3 className="text-sm font-semibold text-navy">Pipeline Module Readiness</h3>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-borderSubtle bg-canvas text-[11px] uppercase text-slateMuted">
              <tr>
                <th className="px-3 py-2">Phase</th>
                <th className="px-3 py-2">Module</th>
                <th className="px-3 py-2">Status</th>
                <th className="px-3 py-2">Details</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-borderSubtle">
              {(st?.modules ?? []).map((m) => (
                <tr key={m.name}>
                  <td className="px-3 py-2.5 font-mono text-navy">{m.phase}</td>
                  <td className="px-3 py-2.5 font-medium text-navy">{m.name}</td>
                  <td className="px-3 py-2.5">
                    <StatusBadge status={m.status} />
                  </td>
                  <td className="px-3 py-2.5 text-slateMuted">{m.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="rounded-md border border-borderSubtle bg-surface p-5 shadow-sm">
        <h3 className="text-sm font-semibold text-navy">Loaded Model Artifacts &amp; Versions</h3>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-borderSubtle bg-canvas text-[11px] uppercase text-slateMuted">
              <tr>
                <th className="px-3 py-2">Task ID</th>
                <th className="px-3 py-2">Algorithm</th>
                <th className="px-3 py-2">Version</th>
                <th className="px-3 py-2">Features</th>
                <th className="px-3 py-2">Reliability</th>
                <th className="px-3 py-2">SHAP XAI</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-borderSubtle">
              {(modelsQ.data ?? []).map((m) => (
                <tr key={m.task_id}>
                  <td className="px-3 py-2.5 font-mono font-medium text-navy">{m.task_id}</td>
                  <td className="px-3 py-2.5 font-mono text-navy">{m.model_name}</td>
                  <td className="px-3 py-2.5 font-mono text-slateMuted">{m.model_version}</td>
                  <td className="px-3 py-2.5 font-mono text-slateMuted">
                    {m.raw_input_feature_count} raw → {m.transformed_feature_count} encoded
                  </td>
                  <td className="px-3 py-2.5">
                    <StatusBadge status={m.reliability_ready ? "ready" : "unavailable"} />
                  </td>
                  <td className="px-3 py-2.5">
                    <StatusBadge status={m.explainability_ready ? "ready" : "unavailable"} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
