import { useState, type FormEvent } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { ExternalLink, Search } from "lucide-react";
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

  const overviewQ = useQuery({
    queryKey: ["ami-panic-overview"],
    queryFn: shiftGuardApi.getAmiPanicOverview,
  });

  const featuresQ = useQuery({
    queryKey: ["ami-panic-features"],
    queryFn: shiftGuardApi.getAmiPanicFeatures,
  });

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
  const overview = overviewQ.data;
  const features = featuresQ.data?.features ?? [];

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-borderSubtle pb-4">
          <div>
            <h2 className="font-display text-lg font-semibold text-navy">
              Compare Medical Conditions: Heart Attack vs. Panic Attack
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-slateMuted">
              Heart attack and panic attack symptoms often overlap. ShiftGuard provides verified
              medical literature and dataset feasibility analysis here instead of predicting emergency
              chest pain without hospital blood-test data. Seek urgent medical care for sudden chest
              pain.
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

      {overview && (
        <section className="rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
          <div className="flex flex-wrap items-start justify-between gap-3 border-b border-borderSubtle pb-4">
            <div>
              <h3 className="text-sm font-semibold text-navy">
                Research Datasets, Compatibility &amp; Clinical Features
              </h3>
              <p className="mt-0.5 text-xs text-slateMuted">
                {overview.compatibility.eligibility_verdict}
              </p>
            </div>
            <StatusBadge
              status={overview.compatibility.modeling_eligible ? "ready" : "caution"}
              label={
                overview.compatibility.modeling_eligible
                  ? "ED Model Audited"
                  : "Research & Audit Mode"
              }
            />
          </div>

          <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
            {overview.catalog.map((ds) => {
              const audited = overview.audited_datasets?.[ds.dataset_id];
              const isPresent = Boolean(audited?.present);
              return (
                <div
                  key={ds.dataset_id}
                  className="rounded-lg border border-borderSubtle bg-canvas/50 p-4 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-navy">{ds.name}</span>
                    <StatusBadge
                      status={
                        isPresent
                          ? "ready"
                          : ds.automated_download_allowed
                          ? "pending"
                          : "caution"
                      }
                      label={
                        isPresent
                          ? "Downloaded & Audited"
                          : ds.automated_download_allowed
                          ? "Open Access"
                          : "Credentialed DUA"
                      }
                    />
                  </div>
                  <p className="mt-1.5 text-[11px] text-slateMuted">
                    {ds.source_platform} · {ds.license_name}
                  </p>
                  <p className="mt-2 leading-relaxed text-navy/90">{ds.expected_cohort_summary}</p>
                  <p className="mt-1.5 text-[11px] text-slateMuted">
                    <span className="font-medium text-navy">AMI labels:</span> {ds.ami_label_support}
                  </p>
                  <p className="mt-1 text-[11px] text-slateMuted">
                    <span className="font-medium text-navy">Panic labels:</span>{" "}
                    {ds.panic_label_support}
                  </p>
                  {isPresent && audited && (
                    <div className="mt-2.5 rounded-md border border-borderSubtle bg-surface px-3 py-2 font-mono text-[11px] text-navy">
                      {audited.total_ed_stays !== undefined && (
                        <span>
                          Stays: {String(audited.total_ed_stays)} · AMI:{" "}
                          {String(audited.confirmed_ami_stays ?? 0)} · Strict Panic:{" "}
                          {String(audited.strict_panic_disorder_stays ?? 0)}
                        </span>
                      )}
                      {audited.total_person_day_records !== undefined && (
                        <span>
                          Person-days: {String(audited.total_person_day_records)} · DBP events:{" "}
                          {String(audited.positive_dbp_events ?? "N/A")}
                        </span>
                      )}
                      {audited.total_records !== undefined && (
                        <span>
                          Records: {String(audited.total_records)} · Positive MI:{" "}
                          {String(audited.positive_mi_biomarker_records ?? "N/A")}
                        </span>
                      )}
                    </div>
                  )}
                  <div className="mt-2.5 flex items-center justify-between text-[11px]">
                    <span className="text-slateMuted">{ds.clinical_setting}</span>
                    <a
                      href={ds.official_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex shrink-0 items-center gap-1 font-medium text-tealAccent hover:underline"
                    >
                      Source <ExternalLink className="h-3 w-3" />
                    </a>
                  </div>
                </div>
              );
            })}
          </div>

          {overview.model_evaluation && (
            <div className="mt-5 rounded-lg border border-borderSubtle bg-canvas/50 p-4">
              <div className="text-xs font-semibold text-navy">
                Single-Cohort ED Model Evaluation ({overview.model_evaluation.dataset_id})
              </div>
              <p className="mt-1 text-[11px] text-slateMuted">
                Selected: {overview.model_evaluation.selected_model}. Trained strictly for
                retrospective research comparison; never rules out acute MI.
              </p>
            </div>
          )}

          <details className="mt-4 rounded-lg border border-borderSubtle bg-canvas/40 p-4 text-xs">
            <summary className="cursor-pointer font-semibold text-navy">
              Clinical Feature Availability &amp; Why Cross-Cohort Pooling Is Blocked
            </summary>
            <div className="mt-3 space-y-4 border-t border-borderSubtle pt-3">
              <ul className="list-disc space-y-1 pl-4 text-xs text-slateMuted">
                {overview.compatibility.cross_dataset_incompatibility_reasons.map((reason) => (
                  <li key={reason}>{reason}</li>
                ))}
              </ul>
              {features.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-borderSubtle bg-surface text-[11px] text-slateMuted">
                      <tr>
                        <th className="px-3 py-2">Clinical Feature</th>
                        <th className="px-3 py-2">MIMIC-IV-ED</th>
                        <th className="px-3 py-2">Impending Panic (Zenodo)</th>
                        <th className="px-3 py-2">Interpretation Note</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-borderSubtle">
                      {features.map((f) => (
                        <tr key={f.feature_name}>
                          <td className="px-3 py-2 font-medium text-navy">{f.display_name}</td>
                          <td className="px-3 py-2 text-slateMuted">{f.mimic_iv_ed}</td>
                          <td className="px-3 py-2 text-slateMuted">{f.impending_panic_zenodo}</td>
                          <td className="px-3 py-2 text-slateMuted">{f.comparability_note}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </details>
        </section>
      )}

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
