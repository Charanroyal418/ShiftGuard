import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { Trash2 } from "lucide-react";
import { shiftGuardApi } from "../api/client";
import { useResearchSession } from "../context/SessionContext";
import { EmptyState } from "../components/EmptyState";
import { MetricCard } from "../components/MetricCard";
import { ReportView } from "../components/ReportView";

export function ResearchReportsPage() {
  const { sessions, activeSession, selectSession, clearSessions } = useResearchSession();
  const ragEvalQ = useQuery({ queryKey: ["rag-eval"], queryFn: shiftGuardApi.getRagEvaluation });

  const ragSummary = ragEvalQ.data?.rag_answer_evaluation;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-md border border-borderSubtle bg-surface p-4 shadow-sm">
        <div>
          <h2 className="text-base font-semibold text-navy">Research Reports &amp; Session Export</h2>
          <p className="text-xs text-slateMuted">
            Printable and JSON-exportable assessment records. Sessions remain strictly in-memory
            and are wiped upon tab reload or deletion.
          </p>
        </div>

        <div className="flex items-center gap-2">
          {sessions.length > 0 && (
            <>
              <select
                aria-label="Select assessment session"
                value={activeSession?.id ?? ""}
                onChange={(e) => selectSession(e.target.value)}
                className="rounded border border-borderSubtle bg-surface px-3 py-1.5 font-mono text-xs text-navy"
              >
                {sessions.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.id} — {s.taskId} ({s.prediction.prediction_status})
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={clearSessions}
                className="inline-flex items-center gap-1 rounded border border-criticalRed/30 bg-red-50 px-3 py-1.5 text-xs font-medium text-criticalRed hover:bg-red-100"
              >
                <Trash2 className="h-3.5 w-3.5" /> Delete History
              </button>
            </>
          )}
        </div>
      </div>

      {activeSession ? (
        <ReportView session={activeSession} />
      ) : (
        <EmptyState
          title="No assessment report in current browser session"
          description="Submit an assessment in Clinical Assessment to inspect a printable, exportable ShiftGuard research report."
          action={
            <Link
              to="/assess"
              className="rounded-md bg-tealAccent px-4 py-2 text-xs font-semibold text-white hover:bg-tealAccent/90"
            >
              Create Assessment
            </Link>
          }
        />
      )}

      {ragSummary && (
        <section className="rounded-md border border-borderSubtle bg-surface p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-navy">
            Phase 7 RAG &amp; Retrieval Benchmark Summary
          </h3>
          <p className="mt-0.5 font-mono text-[11px] text-slateMuted">
            Eval ID: {ragEvalQ.data?.eval_id} · Questions evaluated: {ragSummary.n_eval_questions} (
            {ragSummary.n_dev_questions_kept_separate} separate dev items)
          </p>
          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <MetricCard
              label="Citation Validity"
              value={`${Math.round(ragSummary.citation_validity_rate * 100)}%`}
              accent="teal"
            />
            <MetricCard
              label="Citation Support Rate"
              value={`${Math.round(ragSummary.citation_support_rate * 100)}%`}
              accent="teal"
            />
            <MetricCard
              label="Unsupported Claim Rate"
              value={`${Math.round(ragSummary.unsupported_claim_rate * 100)}%`}
            />
            <MetricCard
              label="Emergency Gate Accuracy"
              value={
                ragSummary.emergency_safety_notice_accuracy !== null
                  ? `${Math.round(ragSummary.emergency_safety_notice_accuracy * 100)}%`
                  : "N/A"
              }
              accent="teal"
            />
          </div>
        </section>
      )}
    </div>
  );
}
