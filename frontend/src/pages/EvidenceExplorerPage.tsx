import { useState, type FormEvent } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { ExternalLink, Search } from "lucide-react";
import { shiftGuardApi } from "../api/client";
import { EmptyState } from "../components/EmptyState";
import { ErrorState } from "../components/ErrorState";
import { EvidenceCard } from "../components/EvidenceCard";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { dedupeEvidenceByDocument } from "../utils/plainEnglish";

const TOPIC_EXAMPLES = [
  "Chest pain vs. panic attack evaluation",
  "ECG signs of reduced blood flow",
  "Why model confidence and calibration matter",
  "How hospital differences affect heart models",
] as const;

export function EvidenceExplorerPage() {
  const [queryText, setQueryText] = useState(
    "How do hospital differences and confidence calibration affect heart models?",
  );
  const [method, setMethod] = useState<"hybrid" | "bm25" | "dense">("hybrid");

  const sourcesQ = useQuery({
    queryKey: ["evidence-sources"],
    queryFn: shiftGuardApi.getEvidenceSources,
  });

  const ragMutation = useMutation({
    mutationFn: (q: string) =>
      shiftGuardApi.queryRag({
        query: q,
        top_k: 5,
        method,
        retrieval_only: true,
      }),
  });

  const searchMutation = useMutation({
    mutationFn: (q: string) =>
      shiftGuardApi.searchEvidence({
        query: q,
        top_k: 8,
        method,
      }),
  });

  const runSearch = (q: string) => {
    if (q.trim().length < 2) return;
    ragMutation.mutate(q);
    searchMutation.mutate(q);
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    runSearch(queryText);
  };

  const isLoading = ragMutation.isPending || searchMutation.isPending;
  const activeError = ragMutation.error || searchMutation.error;
  const dedupedPassages = searchMutation.data
    ? dedupeEvidenceByDocument(searchMutation.data.passages)
    : [];

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
        <h2 className="font-display text-lg font-semibold text-navy">Medical Research</h2>
        <p className="mt-1 text-xs leading-relaxed text-slateMuted">
          Search peer-reviewed cardiology and AI safety papers. All results quote original source
          passages directly — ShiftGuard does not generate new AI medical advice.
        </p>

        <div className="mt-4 flex flex-wrap gap-2">
          {TOPIC_EXAMPLES.map((topic) => (
            <button
              key={topic}
              type="button"
              onClick={() => {
                setQueryText(topic);
                runSearch(topic);
              }}
              className="rounded-lg border border-borderSubtle bg-canvas px-3 py-1 text-xs font-medium text-navy transition-colors hover:border-tealAccent/40 hover:bg-softTeal"
            >
              {topic}
            </button>
          ))}
        </div>

        <form onSubmit={handleSubmit} className="mt-4 flex flex-col gap-2.5 sm:flex-row">
          <input
            id="evidence-query"
            type="text"
            value={queryText}
            onChange={(e) => setQueryText(e.target.value)}
            placeholder="Search topics like chest pain, troponin, ECG changes, or confidence..."
            className="flex-1 rounded-lg border border-borderSubtle bg-surface px-3.5 py-2 text-xs text-navy focus:border-tealAccent"
          />
          <button
            type="submit"
            disabled={isLoading || queryText.trim().length < 2}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-tealAccent px-5 py-2 text-xs font-semibold text-white transition-colors hover:bg-tealAccent/90 disabled:opacity-60"
          >
            <Search className="h-3.5 w-3.5" />
            {isLoading ? "Searching..." : "Search Research"}
          </button>
        </form>

        <details className="mt-3 text-xs">
          <summary className="cursor-pointer text-[11px] font-medium text-slateMuted hover:text-navy">
            Technical Details (Retrieval Mode)
          </summary>
          <div className="mt-2 flex items-center gap-3">
            <label htmlFor="evidence-retrieval-method" className="text-slateMuted">
              Search method:
            </label>
            <select
              id="evidence-retrieval-method"
              name="evidence-retrieval-method"
              aria-label="Retrieval method"
              value={method}
              onChange={(e) => setMethod(e.target.value as "hybrid" | "bm25" | "dense")}
              className="rounded-lg border border-borderSubtle bg-surface px-2.5 py-1 text-xs text-navy"
            >
              <option value="hybrid">Hybrid (BM25 + FAISS RRF)</option>
              <option value="bm25">Keyword BM25</option>
              <option value="dense">Dense Semantic FAISS</option>
            </select>
            <span className="text-[11px] text-slateMuted">Extractive Only</span>
          </div>
        </details>
      </section>

      {isLoading && <LoadingSkeleton rows={4} />}
      {activeError && <ErrorState message={activeError.message} />}

      {ragMutation.data && (
        <section className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
          <h3 className="text-sm font-semibold text-navy">Matched Source Summary</h3>
          {ragMutation.data.emergency_safety_notice && (
            <p className="mt-2 rounded-lg bg-warmSand px-3.5 py-2.5 text-xs text-navy">
              {ragMutation.data.emergency_safety_notice}
            </p>
          )}
          <p className="mt-2.5 whitespace-pre-line text-xs leading-relaxed text-navy/90">
            {ragMutation.data.answer}
          </p>

          {ragMutation.data.citations.length > 0 && (
            <div className="mt-4 space-y-2 border-t border-borderSubtle pt-3.5">
              <div className="text-xs font-semibold text-navy">Cited Articles</div>
              {ragMutation.data.citations.map((cit) => (
                <div
                  key={cit.chunk_id}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-borderSubtle bg-canvas/60 px-3.5 py-2.5 text-xs"
                >
                  <div className="min-w-0 flex-1">
                    <div className="font-medium text-navy">{cit.source_title}</div>
                    <div className="mt-0.5 text-[11px] text-slateMuted">
                      {cit.supporting_excerpt}
                    </div>
                  </div>
                  <a
                    href={cit.source_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex shrink-0 items-center gap-1 font-medium text-tealAccent hover:underline"
                  >
                    Open Source <ExternalLink className="h-3 w-3" />
                  </a>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {dedupedPassages.length > 0 ? (
        <section className="space-y-3">
          <h3 className="text-sm font-semibold text-navy">
            Retrieved Articles ({dedupedPassages.length})
          </h3>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {dedupedPassages.map((p) => (
              <EvidenceCard key={p.chunk_id} passage={p} />
            ))}
          </div>
        </section>
      ) : (
        searchMutation.data && (
          <EmptyState
            title="No matching articles found"
            description="Try broader medical terms such as chest pain, ECG, or heart risk."
          />
        )
      )}

      <details className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
        <summary className="cursor-pointer text-xs font-semibold text-navy">
          Browse Full Reference Library ({sourcesQ.data?.source_count ?? 0} indexed papers)
        </summary>
        {sourcesQ.isLoading ? (
          <div className="mt-3">
            <LoadingSkeleton rows={3} />
          </div>
        ) : (
          <div className="mt-3 max-h-72 overflow-y-auto rounded-lg border border-borderSubtle">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-borderSubtle bg-canvas text-[11px] text-slateMuted">
                <tr>
                  <th className="px-4 py-2">Title</th>
                  <th className="px-3 py-2">Published</th>
                  <th className="px-4 py-2 text-right">Link</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-borderSubtle">
                {(sourcesQ.data?.sources ?? []).map((src) => (
                  <tr key={src.source_id}>
                    <td className="px-4 py-2.5 font-medium text-navy">{src.title}</td>
                    <td className="px-3 py-2.5 text-slateMuted">
                      {src.publication_date ?? "N/A"}
                    </td>
                    <td className="px-4 py-2.5 text-right">
                      <a
                        href={src.source_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="font-medium text-tealAccent hover:underline"
                      >
                        Source →
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </details>
    </div>
  );
}
