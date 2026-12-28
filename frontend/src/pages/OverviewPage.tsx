import { Link, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight, BookOpen, BarChart3, ShieldCheck } from "lucide-react";
import { shiftGuardApi } from "../api/client";
import { useResearchSession } from "../context/SessionContext";
import { EmptyState } from "../components/EmptyState";
import { ErrorState } from "../components/ErrorState";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { StatusBadge } from "../components/StatusBadge";
import { getModelFriendlyName, getTaskFriendlySummary, getTaskFriendlyTitle } from "../utils/plainEnglish";

export function OverviewPage() {
  const navigate = useNavigate();
  const { selectedTaskId, setSelectedTaskId, sessions, clearSessions } = useResearchSession();

  const statusQ = useQuery({ queryKey: ["system-status"], queryFn: shiftGuardApi.getSystemStatus });
  const tasksQ = useQuery({ queryKey: ["tasks"], queryFn: shiftGuardApi.getTasks });
  const perfQ = useQuery({
    queryKey: ["performance", selectedTaskId],
    queryFn: () => shiftGuardApi.getModelPerformance(selectedTaskId),
    enabled: Boolean(selectedTaskId),
  });

  const activeTasks = (tasksQ.data ?? []).filter(
    (t) =>
      t.model_loaded &&
      t.status !== "blocked_clinical_data_required" &&
      t.status !== "deferred",
  );

  const testMetrics = perfQ.data?.test_metrics_at_selected_threshold;

  const handleStartTask = (taskId: string) => {
    setSelectedTaskId(taskId);
    navigate("/assess");
  };

  return (
    <div className="space-y-6">
      {/* Welcoming Hero */}
      <section className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card sm:p-7">
        <div className="flex flex-wrap items-center justify-between gap-5">
          <div className="max-w-xl">
            <h2 className="font-display text-xl font-semibold tracking-tight text-navy">
              Heart Risk &amp; Reliability Assessment
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-slateMuted">
              Enter everyday clinical measurements to review estimated cardiovascular risk alongside
              built-in safety checks. When information is incomplete or unusual, ShiftGuard explains
              why a result cannot be given.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <Link
              to="/assess"
              className="inline-flex items-center gap-2 rounded-lg bg-tealAccent px-5 py-2.5 text-xs font-semibold text-white transition-colors hover:bg-tealAccent/90"
            >
              Start Assessment <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              to="/evidence"
              className="inline-flex items-center gap-1.5 rounded-lg border border-borderSubtle bg-surface px-4 py-2.5 text-xs font-medium text-navy transition-colors hover:bg-zinc-50"
            >
              Medical Research
            </Link>
          </div>
        </div>
      </section>

      {/* Clean Summary Strip */}
      {statusQ.isLoading ? (
        <LoadingSkeleton rows={2} />
      ) : statusQ.isError || !statusQ.data ? (
        <ErrorState
          message={statusQ.error?.message ?? "Service status is currently unavailable."}
          onRetry={() => statusQ.refetch()}
        />
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
            <div className="text-xs font-medium text-slateMuted">Available Assessments</div>
            <div className="mt-1.5 font-display text-2xl font-semibold tabular-nums text-navy">
              {statusQ.data.loaded_models_count}
            </div>
            <p className="mt-1 text-xs text-slateMuted">
              Validated heart disease, ECG, and ultrasound research checks
            </p>
          </div>
          <div className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
            <div className="text-xs font-medium text-slateMuted">Featured Accuracy</div>
            <div className="mt-1.5 font-display text-2xl font-semibold tabular-nums text-tealAccent">
              {testMetrics?.accuracy !== undefined && testMetrics?.accuracy !== null
                ? `${Math.round(testMetrics.accuracy * 100)}%`
                : "Ready"}
            </div>
            <p className="mt-1 text-xs text-slateMuted">
              {getTaskFriendlyTitle(selectedTaskId)}
            </p>
          </div>
          <div className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
            <div className="text-xs font-medium text-slateMuted">Reference Library</div>
            <div className="mt-1.5 font-display text-2xl font-semibold tabular-nums text-navy">
              {statusQ.data.retrieval_index_status.document_count ?? 0} articles
            </div>
            <p className="mt-1 text-xs text-slateMuted">
              Peer-reviewed medical papers for research context
            </p>
          </div>
        </div>
      )}

      {/* Main Content Split: Assessments + Recent Activity */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <section className="rounded-xl border border-borderSubtle bg-surface shadow-card lg:col-span-2">
          <div className="flex items-center justify-between border-b border-borderSubtle px-6 py-4">
            <div>
              <h3 className="text-sm font-semibold text-navy">Available Assessments</h3>
              <p className="mt-0.5 text-xs text-slateMuted">
                Choose any supported assessment to enter patient information.
              </p>
            </div>
            <Link to="/performance" className="text-xs font-medium text-tealAccent hover:underline">
              Model performance →
            </Link>
          </div>

          {tasksQ.isLoading ? (
            <div className="p-6">
              <LoadingSkeleton rows={4} />
            </div>
          ) : tasksQ.isError ? (
            <div className="p-6">
              <ErrorState message={tasksQ.error.message} />
            </div>
          ) : (
            <div className="divide-y divide-borderSubtle">
              {activeTasks.map((t) => (
                <div
                  key={t.task_id}
                  className="flex flex-wrap items-center justify-between gap-4 px-6 py-4 transition-colors hover:bg-canvas/60"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-medium text-navy">
                        {getTaskFriendlyTitle(t.task_id)}
                      </span>
                      <StatusBadge
                        status={t.status === "exploratory_low_sample" ? "exploratory" : "ready"}
                        label={t.status === "exploratory_low_sample" ? "Exploratory" : "Ready"}
                      />
                    </div>
                    <p className="mt-1 text-xs text-slateMuted">{getTaskFriendlySummary(t.task_id)}</p>
                  </div>

                  <button
                    type="button"
                    onClick={() => handleStartTask(t.task_id)}
                    className="shrink-0 rounded-lg border border-borderSubtle bg-surface px-3.5 py-1.5 text-xs font-medium text-tealAccent transition-colors hover:border-tealAccent/40 hover:bg-softTeal"
                  >
                    Start →
                  </button>
                </div>
              ))}
            </div>
          )}
        </section>

        <div className="space-y-6">
          <section className="rounded-xl border border-borderSubtle bg-surface shadow-card">
            <div className="flex items-center justify-between border-b border-borderSubtle px-5 py-4">
              <h3 className="text-sm font-semibold text-navy">Recent Activity</h3>
              {sessions.length > 0 && (
                <button
                  type="button"
                  onClick={clearSessions}
                  className="text-xs font-medium text-slateMuted hover:text-navy"
                >
                  Clear
                </button>
              )}
            </div>
            <div className="p-5">
              {sessions.length === 0 ? (
                <EmptyState
                  title="No assessments yet"
                  description="Your recent checks appear here during this session and are never saved permanently."
                />
              ) : (
                <ul className="space-y-2.5 text-xs">
                  {sessions.slice(0, 5).map((s) => (
                    <li
                      key={s.id}
                      className="flex items-center justify-between gap-2 rounded-lg border border-borderSubtle bg-canvas/70 px-3.5 py-2.5"
                    >
                      <div className="min-w-0">
                        <div className="truncate font-medium text-navy">
                          {getTaskFriendlyTitle(s.taskId)}
                        </div>
                        <div className="mt-0.5 text-[11px] text-slateMuted">
                          {getModelFriendlyName(s.modelName ?? s.prediction.model_name)}
                        </div>
                      </div>
                      <StatusBadge
                        status={s.prediction.prediction_status}
                        label={
                          s.prediction.prediction_status === "ACCEPTED"
                            ? "Result available"
                            : "Withheld"
                        }
                      />
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </section>

          <section className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
            <h3 className="text-sm font-semibold text-navy">Quick Navigation</h3>
            <div className="mt-3 space-y-2 text-xs">
              <Link
                to="/differential"
                className="flex items-center justify-between rounded-lg border border-borderSubtle px-3.5 py-2.5 text-navy transition-colors hover:bg-canvas"
              >
                <span className="flex items-center gap-2 font-medium">
                  <BookOpen className="h-3.5 w-3.5 text-tealAccent" />
                  Compare Heart Attack vs. Panic
                </span>
                <span className="text-slateMuted">→</span>
              </Link>
              <Link
                to="/reliability"
                className="flex items-center justify-between rounded-lg border border-borderSubtle px-3.5 py-2.5 text-navy transition-colors hover:bg-canvas"
              >
                <span className="flex items-center gap-2 font-medium">
                  <ShieldCheck className="h-3.5 w-3.5 text-tealAccent" />
                  Result Reliability Checks
                </span>
                <span className="text-slateMuted">→</span>
              </Link>
              <Link
                to="/performance"
                className="flex items-center justify-between rounded-lg border border-borderSubtle px-3.5 py-2.5 text-navy transition-colors hover:bg-canvas"
              >
                <span className="flex items-center gap-2 font-medium">
                  <BarChart3 className="h-3.5 w-3.5 text-tealAccent" />
                  How Well the Models Perform
                </span>
                <span className="text-slateMuted">→</span>
              </Link>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
