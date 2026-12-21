import type { EvidencePassage } from "../types/api";
import { CitationLink } from "./CitationLink";

/**
 * Renders retrieved open-access evidence as sanitized plain text only (never executes raw HTML/scripts).
 */
export function EvidenceCard({ passage }: { passage: EvidencePassage }) {
  return (
    <article className="rounded-md border border-borderSubtle bg-surface p-4 shadow-sm">
      <CitationLink
        title={passage.source_title}
        url={passage.source_url}
        publicationDate={passage.publication_date}
      />
      <div className="mt-1.5 flex flex-wrap gap-3 font-mono text-[11px] text-slateMuted">
        <span>doc: {passage.document_id}</span>
        <span>section: {passage.relevant_section}</span>
        <span>method: {passage.retrieval_method}</span>
        <span>score: {passage.retrieval_score.toFixed(4)}</span>
      </div>
      <p className="mt-2.5 text-xs leading-relaxed text-navy/90">{passage.retrieved_passage}</p>
      {passage.source_limitations && (
        <p className="mt-2 border-t border-borderSubtle pt-2 text-[11px] text-slateMuted">
          <span className="font-semibold">Limitation:</span> {passage.source_limitations}
        </p>
      )}
    </article>
  );
}
