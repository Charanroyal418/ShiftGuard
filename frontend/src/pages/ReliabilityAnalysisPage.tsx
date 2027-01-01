import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { shiftGuardApi } from "../api/client";
import { useResearchSession } from "../context/SessionContext";
import { EmptyState } from "../components/EmptyState";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { ReliabilityPanel } from "../components/ReliabilityPanel";
import { getTaskFriendlyTitle } from "../utils/plainEnglish";

export function ReliabilityAnalysisPage() {
  const { activeSession, selectedTaskId } = useResearchSession();
  const matchingSession =
    activeSession && activeSession.taskId === selectedTaskId ? activeSession : null;
  const taskId = selectedTaskId || activeSession?.taskId || "heart_disease_cleveland";

  const perfQ = useQuery({
    queryKey: ["performance", taskId],
    queryFn: () => shiftGuardApi.getModelPerformance(taskId),
    enabled: Boolean(taskId),
  });

  const ablation = perfQ.data?.reliability_summary?.policy_ablation_test;
  const ablationData = ablation
    ? Object.entries(ablation).map(([stage, vals]) => ({
        stage: stage.replace("stage_", "Stage ").replace(/_/g, " "),
        coverage: Number(((vals.coverage ?? 0) * 100).toFixed(1)),
        balancedAcc: Number(((vals.balanced_accuracy ?? 0) * 100).toFixed(1)),
      }))
    : [];

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
        <h2 className="font-display text-lg font-semibold text-navy">Result Reliability</h2>
        <p className="mt-1 text-xs leading-relaxed text-slateMuted">
          Every assessment passes four automatic checks — verifying whether enough patient details
          were entered, whether the model is confident, and whether the pattern resembles past
          training records.
        </p>
      </section>

      {matchingSession?.reliability ? (
        <ReliabilityPanel data={matchingSession.reliability} />
      ) : (
        <EmptyState
          title={`No active assessment for ${getTaskFriendlyTitle(taskId)}`}
          description="Complete a Patient Assessment for the currently selected model to inspect its Uncertainty Level, Unusual Input Check, and completeness checks."
          action={
            <Link
              to="/assess"
              className="inline-block rounded-lg bg-tealAccent px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-tealAccent/90"
            >
              Start Patient Assessment
            </Link>
          }
        />
      )}

      {perfQ.isLoading ? (
        <LoadingSkeleton rows={4} />
      ) : ablationData.length > 0 ? (
        <details className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
          <summary className="cursor-pointer text-xs font-semibold text-navy">
            Technical Details: When a Result Cannot Be Given ({getTaskFriendlyTitle(taskId)} Benchmark)
          </summary>
          <p className="mt-2 text-xs text-slateMuted">
            Benchmark test showing how withholding uncertain or unusual records improves accuracy on
            the remaining accepted cases.
          </p>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={ablationData} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E7E5E4" />
                <XAxis dataKey="stage" tick={{ fontSize: 10, fill: "#52525B" }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "#52525B" }} />
                <Tooltip />
                <Bar dataKey="coverage" name="Accepted Cases %" fill="#A1A1AA" radius={[4, 4, 0, 0]} />
                <Bar
                  dataKey="balancedAcc"
                  name="Accuracy on Accepted %"
                  fill="#0D6E6E"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </details>
      ) : null}
    </div>
  );
}
