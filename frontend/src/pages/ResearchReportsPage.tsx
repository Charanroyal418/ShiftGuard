import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Trash2 } from "lucide-react";
import { shiftGuardApi } from "../api/client";
import { EmptyState } from "../components/EmptyState";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { ReportView } from "../components/ReportView";
import { useResearchSession } from "../context/SessionContext";
import { getTaskFriendlyTitle } from "../utils/plainEnglish";

export function ResearchReportsPage() {
  const { sessions, activeSession, selectSession, clearSessions } = useResearchSession();
  const ragEvalQ = useQuery({
    queryKey: ["rag-eval"],
    queryFn: shiftGuardApi.getRagEvaluation,
  });

  const ragEval = ragEvalQ.data?.rag_answer_evaluation;

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-lg font-semibold text-navy">Assessment Reports</h2>
            <p className="mt-1 text-xs leading-relaxed text-slateMuted">
              Download or print structured PDF summaries from this session. Information stays in
              your browser until you download it.
            </p>
          </div>
          {sessions.length > 0 && (
            <div className="flex flex-wrap items-center gap-2.5">
              <select
                id="report-session-select"
                name="report-session-select"
                value={activeSession?.id ?? ""}
                onChange={(e) => selectSession(e.target.value)}
                className="rounded-lg border border-borderSubtle bg-surface px-3 py-2 text-xs text-navy"
              >
                {sessions.map((s) => (
                  <option key={s.id} value={s.id}>
                    {getTaskFriendlyTitle(s.taskId)} ·{" "}
                    {s.prediction.prediction_status === "ACCEPTED"
                      ? s.prediction.predicted_label ?? "Issued"
                      : "Withheld"}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={clearSessions}
                className="inline-flex items-center gap-1.5 rounded-lg border border-borderSubtle bg-surface px-3 py-2 text-xs font-medium text-navy hover:bg-zinc-50"
              >
                <Trash2 className="h-3.5 w-3.5" />
                <span>Clear History</span>
              </button>
            </div>
          )}
        </div>
      </section>

      {activeSession ? (
        <ReportView session={activeSession} />
      ) : (
        <EmptyState
          title="No assessment reports yet"
          description="Complete an assessment first to review, print, or export a PDF report."
          action={
            <Link
              to="/assess"
              className="rounded-lg bg-tealAccent px-4 py-2 text-xs font-medium text-white hover:bg-tealHover"
            >
              Start Assessment
            </Link>
          }
        />
      )}

      <details className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
        <summary className="cursor-pointer text-xs font-semibold text-navy">
          Technical Details (Evidence Citation &amp; Retrieval Quality Summary)
        </summary>
        <div className="mt-4 border-t border-borderSubtle pt-4">
          {ragEvalQ.isLoading ? (
            <LoadingSkeleton rows={2} />
          ) : ragEval ? (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-4">
              <div className="rounded-lg border border-borderSubtle bg-canvas/60 p-3.5">
                <div className="text-xs text-slateMuted">Citation Validity</div>
                <div className="mt-1 font-display text-lg font-semibold tabular-nums text-tealAccent">
                  {(ragEval.citation_validity_rate * 100).toFixed(0)}%
                </div>
              </div>
              <div className="rounded-lg border border-borderSubtle bg-canvas/60 p-3.5">
                <div className="text-xs text-slateMuted">Evidence Support</div>
                <div className="mt-1 font-display text-lg font-semibold tabular-nums text-navy">
                  {(ragEval.citation_support_rate * 100).toFixed(0)}%
                </div>
              </div>
              <div className="rounded-lg border border-borderSubtle bg-canvas/60 p-3.5">
                <div className="text-xs text-slateMuted">Unsupported Claims</div>
                <div className="mt-1 font-display text-lg font-semibold tabular-nums text-navy">
                  {(ragEval.unsupported_claim_rate * 100).toFixed(0)}%
                </div>
              </div>
              <div className="rounded-lg border border-borderSubtle bg-canvas/60 p-3.5">
                <div className="text-xs text-slateMuted">Out-of-Scope Safety</div>
                <div className="mt-1 font-display text-lg font-semibold tabular-nums text-navy">
                  {(ragEval.appropriate_abstention_accuracy * 100).toFixed(0)}%
                </div>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slateMuted">Retrieval evaluation summary unavailable.</p>
          )}
        </div>
      </details>
    </div>
  );
}
