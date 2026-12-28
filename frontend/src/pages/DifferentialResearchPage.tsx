import { useState, type FormEvent } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Search } from "lucide-react";
import { shiftGuardApi } from "../api/client";
import { EmptyState } from "../components/EmptyState";
import { ErrorState } from "../components/ErrorState";
import { EvidenceCard } from "../components/EvidenceCard";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { StatusBadge } from "../components/StatusBadge";
import { dedupeEvidenceByDocument } from "../utils/plainEnglish";

const DIFFERENTIAL_TOPICS = [
  {
    label: "Chest Pain & Panic Overlap",
    query: "acute chest pain panic attack myocardial infarction troponin differential",
  },
  {
    label: "Emergency Rule-Out Tests",
    query: "cardiac troponin acute myocardial infarction serial rule out chest pain",
  },
  {
    label: "ECG Differences",
    query: "electrocardiogram ST segment T wave QRS-T angle ischemia",
  },
] as const;

const CLINICAL_DIFFERENTIAL_REFERENCE = [
  {
    aspect: "What happens in the body",
    heartAttack: "Blocked blood flow to heart muscle requiring immediate hospital care.",
    panicAttack: "Sudden surge of adrenaline and anxiety without blocked heart arteries.",
  },
  {
    aspect: "Shared symptoms",
    heartAttack: "Chest tightness or pressure, shortness of breath, sweating, rapid heartbeat.",
    panicAttack: "Chest discomfort, racing heart, shortness of breath, dizziness, intense fear.",
  },
  {
    aspect: "How doctors tell them apart",
    heartAttack: "Immediate 12-lead ECG and timed troponin blood tests in an emergency clinic.",
    panicAttack: "Evaluated only after urgent heart and lung causes have been ruled out.",
  },
] as const;

export function DifferentialResearchPage() {
  const [queryText, setQueryText] = useState<string>(DIFFERENTIAL_TOPICS[0].query);

  const litQ = useQuery({
    queryKey: ["differential-literature", DIFFERENTIAL_TOPICS[0].query, "hybrid"],
    queryFn: () =>
      shiftGuardApi.searchEvidence({
        query: DIFFERENTIAL_TOPICS[0].query,
        top_k: 6,
        method: "hybrid",
      }),
  });

  const ragMutation = useMutation({
    mutationFn: (q: string) =>
      shiftGuardApi.queryRag({
        query: q,
        top_k: 4,
        method: "hybrid",
        retrieval_only: true,
      }),
  });

  const searchMutation = useMutation({
    mutationFn: (q: string) =>
      shiftGuardApi.searchEvidence({
        query: q,
        top_k: 8,
        method: "hybrid",
      }),
  });

  const runSearch = (q: string) => {
    if (!q.trim()) return;
    ragMutation.mutate(q);
    searchMutation.mutate(q);
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    runSearch(queryText);
  };

  const isSearching = ragMutation.isPending || searchMutation.isPending;
  const activePassages = dedupeEvidenceByDocument(
    searchMutation.data?.passages ?? litQ.data?.passages ?? [],
  );

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-borderSubtle pb-4">
          <div>
            <h2 className="font-display text-lg font-semibold text-navy">
              Compare Medical Conditions: Heart Attack vs. Panic Attack
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-slateMuted">
              Heart attack and panic attack symptoms often overlap. ShiftGuard provides a verified
              medical literature comparison here instead of predicting emergency chest pain without
              hospital blood-test data. Seek urgent medical care for sudden chest pain.
            </p>
          </div>
          <StatusBadge status="ready" label="Literature Guide" />
        </div>

        <div className="mt-5 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-borderSubtle bg-canvas text-[11px] font-medium text-slateMuted">
              <tr>
                <th className="px-4 py-2.5">Comparison Point</th>
                <th className="px-4 py-2.5">Heart Attack</th>
                <th className="px-4 py-2.5">Panic Attack</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-borderSubtle">
              {CLINICAL_DIFFERENTIAL_REFERENCE.map((row) => (
                <tr key={row.aspect}>
                  <td className="px-4 py-3 font-medium text-navy">{row.aspect}</td>
                  <td className="px-4 py-3 text-slateMuted">{row.heartAttack}</td>
                  <td className="px-4 py-3 text-slateMuted">{row.panicAttack}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
        <h3 className="text-sm font-semibold text-navy">Explore Related Medical Studies</h3>
        <p className="mt-0.5 text-xs text-slateMuted">
          Choose a topic or search our indexed medical papers directly.
        </p>

        <div className="mt-3 flex flex-wrap gap-2">
          {DIFFERENTIAL_TOPICS.map((topic) => (
            <button
              key={topic.label}
              type="button"
              onClick={() => {
                setQueryText(topic.query);
                runSearch(topic.query);
              }}
              className={`rounded-lg border px-3 py-1 text-xs font-medium transition-colors ${
                queryText === topic.query
                  ? "border-tealAccent/30 bg-softTeal text-tealAccent"
                  : "border-borderSubtle bg-canvas text-navy hover:bg-zinc-100"
              }`}
            >
              {topic.label}
            </button>
          ))}
        </div>

        <form onSubmit={handleSubmit} className="mt-3 flex flex-col gap-2.5 sm:flex-row">
          <input
            id="differential-query-input"
            name="differential-query-input"
            aria-label="Compare conditions research search"
            type="text"
            value={queryText}
            onChange={(e) => setQueryText(e.target.value)}
            placeholder="Search chest pain, troponin, ECG, or panic symptoms..."
            className="flex-1 rounded-lg border border-borderSubtle bg-surface px-3.5 py-2 text-xs text-navy focus:border-tealAccent"
          />
          <button
            type="submit"
            disabled={isSearching || queryText.trim().length < 2}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-tealAccent px-5 py-2 text-xs font-semibold text-white transition-colors hover:bg-tealAccent/90 disabled:opacity-60"
          >
            <Search className="h-3.5 w-3.5" />
            {isSearching ? "Searching..." : "Search Studies"}
          </button>
        </form>
      </section>

      {isSearching && <LoadingSkeleton rows={4} />}
      {(ragMutation.error || searchMutation.error) && (
        <ErrorState
          message={
            ragMutation.error?.message ??
            searchMutation.error?.message ??
            "Research search failed."
          }
        />
      )}

      {ragMutation.data && (
        <section className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
          <h3 className="text-sm font-semibold text-navy">Key Excerpts from Matched Studies</h3>
          <p className="mt-2 whitespace-pre-line text-xs leading-relaxed text-navy/90">
            {ragMutation.data.answer}
          </p>
        </section>
      )}

      <section className="space-y-3">
        <h3 className="text-sm font-semibold text-navy">
          Supporting Medical Articles ({activePassages.length})
        </h3>
        {litQ.isLoading && !searchMutation.data ? (
          <LoadingSkeleton rows={3} />
        ) : activePassages.length > 0 ? (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {activePassages.map((p) => (
              <EvidenceCard key={p.chunk_id} passage={p} />
            ))}
          </div>
        ) : (
          <EmptyState
            title="No matching articles found"
            description="Try one of the topic shortcuts above."
          />
        )}
      </section>
    </div>
  );
}
