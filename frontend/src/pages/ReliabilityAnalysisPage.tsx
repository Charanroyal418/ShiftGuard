import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { shiftGuardApi } from "../api/client";
import { useResearchSession } from "../context/SessionContext";
import { EmptyState } from "../components/EmptyState";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { ReliabilityPanel } from "../components/ReliabilityPanel";

export function ReliabilityAnalysisPage() {
  const { activeSession, selectedTaskId } = useResearchSession();
  const taskId = activeSession?.taskId ?? selectedTaskId;

  const perfQ = useQuery({
    queryKey: ["performance", taskId],
    queryFn: () => shiftGuardApi.getModelPerformance(taskId),
    enabled: Boolean(taskId),
  });

  const ablation = perfQ.data?.reliability_summary?.policy_ablation_test;
  const ablationData = ablation
    ? Object.entries(ablation).map(([stage, vals]) => ({
        stage: stage.replace("stage_", "S").replace(/_/g, " "),
        coverage: Number(((vals.coverage ?? 0) * 100).toFixed(1)),
        balancedAcc: Number(((vals.balanced_accuracy ?? 0) * 100).toFixed(1)),
      }))
    : [];

  return (
    <div className="space-y-6">
      {activeSession?.reliability ? (
        <ReliabilityPanel data={activeSession.reliability} />
      ) : (
        <EmptyState
          title="No active clinical assessment selected"
          description="Submit an assessment on the Clinical Assessment page to inspect live predictive entropy, Mahalanobis OOD distance, conformal prediction sets, and abstention checks for that record."
          action={
            <Link
              to="/assess"
              className="rounded-md bg-tealAccent px-4 py-2 text-xs font-semibold text-white hover:bg-tealAccent/90"
            >
              Go to Clinical Assessment
            </Link>
          }
        />
      )}

      {perfQ.isLoading ? (
        <LoadingSkeleton rows={4} />
      ) : ablationData.length > 0 ? (
        <section className="rounded-md border border-borderSubtle bg-surface p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-navy">
            Validation-Tuned Selective Prediction Policy Stages ({taskId})
          </h3>
          <p className="mt-1 text-xs text-slateMuted">
            Empirical Phase 5 policy ablation showing coverage (%) vs. accepted-subset balanced
            accuracy (%) on the benchmark test partition.
          </p>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={ablationData} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="stage" tick={{ fontSize: 10, fill: "#64748B" }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "#64748B" }} />
                <Tooltip />
                <Bar dataKey="coverage" name="Coverage %" fill="#64748B" radius={[3, 3, 0, 0]} />
                <Bar
                  dataKey="balancedAcc"
                  name="Balanced Acc %"
                  fill="#0F766E"
                  radius={[3, 3, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      ) : null}
    </div>
  );
}
