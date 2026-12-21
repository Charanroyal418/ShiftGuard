import { useState, type FormEvent } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Search } from "lucide-react";
import { shiftGuardApi } from "../api/client";
import { CitationLink } from "../components/CitationLink";
import { EmptyState } from "../components/EmptyState";
import { ErrorState } from "../components/ErrorState";
import { EvidenceCard } from "../components/EvidenceCard";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { StatusBadge } from "../components/StatusBadge";
import { WarningBanner } from "../components/WarningBanner";

export function EvidenceExplorerPage() {
  const [queryText, setQueryText] = useState(
    "How do dataset distribution shift and probability calibration affect clinical ML reliability?",
  );
  const [method, setMethod] = useState<"hybrid" | "bm25" | "dense">("hybrid");
  const [searchMode, setSearchMode] = useState<"rag" | "passages">("rag");

  const sourcesQ = useQuery({
    queryKey: ["evidence-sources"],
    queryFn: shiftGuardApi.getEvidenceSources,
  });

  const ragMutation = useMutation({
    mutationFn: () =>
      shiftGuardApi.queryRag({
        query: queryText,
        top_k: 5,
        method,
        retrieval_only: true,
      }),
  });

  const searchMutation = useMutation({
    mutationFn: () =>
      shiftGuardApi.searchEvidence({
        query: queryText,
        top_k: 5,
        method,
      }),
  });

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!queryText.trim()) return;
    if (searchMode === "rag") {
      ragMutation.mutate();
    } else {
      searchMutation.mutate();
    }
  };

  const isLoading = ragMutation.isPending || searchMutation.isPending;
  const activeError = ragMutation.error || searchMutation.error;

  return (
    <div className="space-y-6">
      <WarningBanner variant="info" title="Evidence Literature Assistant — Untrusted External Literature">
        Retrieved biomedical documents are indexed for academic research exploration only. Retrieved
        literature cannot validate individual predictions or diagnose patients.
      </WarningBanner>

      <form
        onSubmit={handleSubmit}
        className="space-y-3 rounded-md border border-borderSubtle bg-surface p-5 shadow-sm"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <label htmlFor="evidence-query" className="text-sm font-semibold text-navy">
            Research Question or Evidence Search
          </label>
          <div className="flex flex-wrap gap-2 text-xs">
            <select
              aria-label="Query mode"
              value={searchMode}
              onChange={(e) => setSearchMode(e.target.value as "rag" | "passages")}
              className="rounded border border-borderSubtle bg-surface px-2.5 py-1 text-navy"
            >
              <option value="rag">Cited Literature Synthesis (RAG)</option>
              <option value="passages">Raw Passage Retrieval Only</option>
            </select>
            <select
              aria-label="Retrieval method"
              value={method}
              onChange={(e) => setMethod(e.target.value as "hybrid" | "bm25" | "dense")}
              className="rounded border border-borderSubtle bg-surface px-2.5 py-1 text-navy"
            >
              <option value="hybrid">Hybrid (BM25 + FAISS RRF)</option>
              <option value="bm25">Keyword BM25</option>
              <option value="dense">Dense Semantic FAISS</option>
            </select>
          </div>
        </div>

        <div className="flex flex-col gap-2 sm:flex-row">
          <input
            id="evidence-query"
            type="text"
            value={queryText}
            onChange={(e) => setQueryText(e.target.value)}
            placeholder="Ask about coronary risk factors, ST-T ischemia, calibration, or panic vs. MI overlap..."
            className="flex-1 rounded border border-borderSubtle bg-surface px-3 py-2 text-xs text-navy"
          />
          <button
            type="submit"
            disabled={isLoading || queryText.trim().length < 2}
            className="inline-flex items-center justify-center gap-1.5 rounded-md bg-tealAccent px-4 py-2 text-xs font-semibold text-white hover:bg-tealAccent/90 disabled:opacity-60"
          >
            <Search className="h-3.5 w-3.5" />
            {isLoading ? "Searching..." : "Query Evidence"}
          </button>
        </div>
      </form>

      {isLoading && <LoadingSkeleton rows={5} />}
      {activeError && <ErrorState message={activeError.message} />}

      {searchMode === "rag" && ragMutation.data && (
        <div className="space-y-4">
          {ragMutation.data.emergency_safety_notice && (
            <WarningBanner variant="critical" title="Urgent Clinical Safety Notice">
              {ragMutation.data.emergency_safety_notice}
            </WarningBanner>
          )}

          <div className="rounded-md border border-borderSubtle bg-surface p-5 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-borderSubtle pb-3">
              <div className="flex items-center gap-2">
                <h3 className="text-sm font-semibold text-navy">Evidence-Grounded Summary</h3>
                <StatusBadge status={ragMutation.data.status} />
                <StatusBadge
                  status={
                    ragMutation.data.evidence_sufficiency.includes("sufficient") &&
                    !ragMutation.data.evidence_sufficiency.includes("insufficient")
                      ? "ready"
                      : "warning"
                  }
                  label={ragMutation.data.evidence_sufficiency}
                />
              </div>
              <span className="font-mono text-[11px] text-slateMuted">
                {ragMutation.data.retrieval_method}
              </span>
            </div>

            <p className="mt-3 whitespace-pre-line text-xs leading-relaxed text-navy">
              {ragMutation.data.answer}
            </p>

            {ragMutation.data.citations.length > 0 ? (
              <div className="mt-4 space-y-2 border-t border-borderSubtle pt-3">
                <h4 className="text-xs font-semibold uppercase tracking-wide text-slateMuted">
                  Verified Citations ({ragMutation.data.citations.length})
                </h4>
                {ragMutation.data.citations.map((cit) => (
                  <div
                    key={cit.chunk_id}
                    className="rounded border border-borderSubtle bg-canvas p-3"
                  >
                    <CitationLink
                      citationId={cit.citation_id}
                      title={cit.source_title}
                      url={cit.source_url}
                      publicationDate={cit.publication_date}
                    />
                    <p className="mt-1.5 text-[11px] text-slateMuted">
                      Excerpt ({cit.relevant_section ?? "Section"}): {cit.supporting_excerpt}
                    </p>
                  </div>
                ))}
              </div>
            ) : (
              <div className="mt-4">
                <EmptyState
                  title="No citations verified for this query"
                  description="Evidence sufficiency gate withheld citations because indexed passages did not meet relevance thresholds."
                />
              </div>
            )}
          </div>
        </div>
      )}

      {searchMode === "passages" && searchMutation.data && (
        <div className="space-y-3">
          <div className="flex items-center justify-between text-xs text-slateMuted">
            <span>
              Retrieved {searchMutation.data.passages.length} passage(s) via{" "}
              <span className="font-mono">{searchMutation.data.retrieval_method_used}</span> (
              {searchMutation.data.latency_ms} ms)
            </span>
            <span>{searchMutation.data.retrieval_score_note}</span>
          </div>
          {searchMutation.data.passages.length === 0 ? (
            <EmptyState
              title="No matching indexed passages found"
              description="Try broader cardiovascular risk, electrocardiogram, or clinical ML uncertainty terms."
            />
          ) : (
            searchMutation.data.passages.map((p) => <EvidenceCard key={p.chunk_id} passage={p} />)
          )}
        </div>
      )}

      <section className="rounded-md border border-borderSubtle bg-surface p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-borderSubtle pb-3">
          <h3 className="text-sm font-semibold text-navy">Indexed Open-Access Corpus Provenance</h3>
          <span className="font-mono text-xs text-slateMuted">
            {sourcesQ.data?.source_count ?? 0} manifest sources
          </span>
        </div>
        {sourcesQ.isLoading ? (
          <div className="mt-3">
            <LoadingSkeleton rows={3} />
          </div>
        ) : (
          <div className="mt-3 max-h-64 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-borderSubtle bg-canvas text-[11px] uppercase text-slateMuted">
                <tr>
                  <th className="px-3 py-2">Source ID</th>
                  <th className="px-3 py-2">Title</th>
                  <th className="px-3 py-2">Date</th>
                  <th className="px-3 py-2">License</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-borderSubtle">
                {(sourcesQ.data?.sources ?? []).map((src) => (
                  <tr key={src.source_id}>
                    <td className="px-3 py-2 font-mono text-navy">{src.source_id}</td>
                    <td className="px-3 py-2 text-navy">{src.title}</td>
                    <td className="px-3 py-2 font-mono text-slateMuted">
                      {src.publication_date ?? "N/A"}
                    </td>
                    <td className="px-3 py-2 text-slateMuted">
                      {src.license_or_reuse_conditions ?? "Metadata"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
