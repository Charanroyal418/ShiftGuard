import { ExternalLink } from "lucide-react";

interface CitationLinkProps {
  citationId?: string;
  title: string;
  url: string;
  publicationDate?: string | null;
}

function isSafeHttpUrl(url: string): boolean {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:";
  } catch {
    return false;
  }
}

export function CitationLink({ citationId, title, url, publicationDate }: CitationLinkProps) {
  const safe = isSafeHttpUrl(url);
  return (
    <div className="flex items-start justify-between gap-2 text-xs">
      <div>
        {citationId && (
          <span className="mr-1.5 rounded bg-softTeal px-1.5 py-0.5 font-mono text-[11px] font-semibold text-tealAccent">
            [{citationId}]
          </span>
        )}
        <span className="font-medium text-navy">{title}</span>
        {publicationDate && (
          <span className="ml-2 font-mono text-[11px] text-slateMuted">({publicationDate})</span>
        )}
      </div>
      {safe && (
        <a
          href={url}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex shrink-0 items-center gap-1 text-[11px] font-medium text-tealAccent hover:underline"
        >
          Source <ExternalLink className="h-3 w-3" />
        </a>
      )}
    </div>
  );
}
