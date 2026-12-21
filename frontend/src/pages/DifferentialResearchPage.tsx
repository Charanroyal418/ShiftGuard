import { useQuery } from "@tanstack/react-query";
import { shiftGuardApi } from "../api/client";
import { EvidenceCard } from "../components/EvidenceCard";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { StatusBadge } from "../components/StatusBadge";
import { WarningBanner } from "../components/WarningBanner";

export function DifferentialResearchPage() {
  const tasksQ = useQuery({ queryKey: ["tasks"], queryFn: shiftGuardApi.getTasks });
  const diffTask = (tasksQ.data ?? []).find((t) => t.task_id === "acute_mi_vs_panic_attack");

  const litQ = useQuery({
    queryKey: ["differential-literature"],
    queryFn: () =>
      shiftGuardApi.searchEvidence({
        query: "acute chest pain panic attack myocardial infarction troponin differential",
        top_k: 4,
        method: "hybrid",
      }),
  });

  return (
    <div className="space-y-6">
      <WarningBanner
        variant="critical"
        title="Urgent Emergency Care Notice — Cannot Rule Out Heart Attack"
      >
        Heart attack and panic attack symptoms can overlap. This research prototype cannot rule out
        a heart attack. If you have new or concerning chest pain, shortness of breath, or other
        possible heart attack symptoms, seek emergency medical care immediately. Do not wait for a
        model result.
      </WarningBanner>

      <section className="rounded-md border border-borderSubtle bg-surface p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-borderSubtle pb-3">
          <div>
            <h2 className="text-base font-semibold text-navy">
              Acute Myocardial Infarction vs. Panic Attack Differential Module
            </h2>
            <p className="mt-0.5 text-xs text-slateMuted">
              Evaluates strict clinical label availability prior to exposing any acute chest pain
              differential classifier.
            </p>
          </div>
          <StatusBadge
            status={diffTask?.status ?? "blocked_clinical_data_required"}
            label="Not available – insufficient validated training data"
          />
        </div>

        {tasksQ.isLoading ? (
          <div className="mt-4">
            <LoadingSkeleton rows={3} />
          </div>
        ) : (
          <div className="mt-4 space-y-4 text-xs">
            <div className="rounded border border-criticalRed/30 bg-red-50/50 p-4">
              <div className="font-semibold text-criticalRed">
                Status: {diffTask?.status ?? "blocked_clinical_data_required"} (UNSUPPORTED_TASK)
              </div>
              <p className="mt-1 leading-relaxed text-navy">
                {diffTask?.blocker_details ??
                  "No accessible clinically adjudicated dataset pairs acute myocardial infarction and panic disorder outcomes."}
              </p>
            </div>

            <div>
              <h3 className="font-semibold text-navy">Documented Missing Clinical Requirements</h3>
              <ul className="mt-2 list-disc space-y-1 pl-5 text-slateMuted">
                {(diffTask?.limitations ?? []).map((lim) => (
                  <li key={lim}>{lim}</li>
                ))}
                <li>
                  ShiftGuard refuses to relabel non-CAD chronic patients as panic attacks or substitute
                  chronic coronary artery disease models for acute coronary syndrome triage.
                </li>
              </ul>
            </div>
          </div>
        )}
      </section>

      <section className="space-y-3">
        <h3 className="text-sm font-semibold text-navy">
          Indexed Open-Access Literature on Chest Pain &amp; Panic Overlap (Research Context Only)
        </h3>
        {litQ.isLoading ? (
          <LoadingSkeleton rows={3} />
        ) : litQ.data && litQ.data.passages.length > 0 ? (
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {litQ.data.passages.map((p) => (
              <EvidenceCard key={p.chunk_id} passage={p} />
            ))}
          </div>
        ) : (
          <div className="rounded border border-borderSubtle bg-surface p-4 text-xs text-slateMuted">
            No indexed differential passages loaded. Run Phase 7 evidence indexing to inspect peer-reviewed abstracts.
          </div>
        )}
      </section>
    </div>
  );
}
