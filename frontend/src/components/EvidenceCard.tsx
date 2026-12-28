import { ExternalLink } from "lucide-react";
import type { EvidencePassage } from "../types/api";

function summarizePassage(text: string, maxLen = 280): string {
  const clean = text.replace(/\s+/g, " ").trim();
  if (clean.length <= maxLen) return clean;
  return `${clean.slice(0, maxLen).trimEnd()}...`;
}

/**
 * Renders retrieved open-access research excerpts as plain text with links to original papers.
 */
export function EvidenceCard({ passage }: { passage: EvidencePassage }) {
  return (
    <article className="flex flex-col justify-between rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
      <div>
        <div className="flex items-start justify-between gap-3">
          <h4 className="text-sm font-semibold leading-snug text-navy">{passage.source_title}</h4>
          <a
            href={passage.source_url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex shrink-0 items-center gap-1 text-xs font-medium text-tealAccent hover:underline"
          >
            Read Paper <ExternalLink className="h-3 w-3" />
          </a>
        </div>
        <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-slateMuted">
          <span>{passage.publisher_or_journal ?? "Europe PMC"}</span>
          {passage.publication_date && <span>· Published {passage.publication_date}</span>}
          {passage.relevant_section && <span>· {passage.relevant_section}</span>}
        </div>
        <p className="mt-3 text-xs leading-relaxed text-navy/85">
          “{summarizePassage(passage.retrieved_passage)}”
        </p>
      </div>
    </article>
  );
}
