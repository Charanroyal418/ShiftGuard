import { useCallback, useEffect, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { ApiClientError, shiftGuardApi } from "../api/client";
import { AssessmentForm } from "../components/AssessmentForm";
import { ErrorState } from "../components/ErrorState";
import { EvidenceCard } from "../components/EvidenceCard";
import { FeatureContributionChart } from "../components/FeatureContributionChart";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { PredictionResult } from "../components/PredictionResult";
import { StatusBadge } from "../components/StatusBadge";
import { useResearchSession } from "../context/SessionContext";
import {
  dedupeEvidenceByDocument,
  getTaskFriendlySummary,
  getTaskFriendlyTitle,
} from "../utils/plainEnglish";

const WORKFLOW_STEPS = [
  { num: 1, label: "Choose Assessment" },
  { num: 2, label: "Enter Information" },
  { num: 3, label: "Review Information" },
  { num: 4, label: "View Result" },
] as const;

export function ClinicalAssessmentPage() {
  const { selectedTaskId, setSelectedTaskId, addSession, sessions } = useResearchSession();
  const [step, setStep] = useState<1 | 2 | 3 | 4>(2);
  const [draftValues, setDraftValues] = useState<Record<string, unknown> | null>(null);
  const [activeResultId, setActiveResultId] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [pdfError, setPdfError] = useState<string | null>(null);

  const tasksQ = useQuery({ queryKey: ["tasks"], queryFn: shiftGuardApi.getTasks });

  const supportedTasks = (tasksQ.data ?? []).filter(
    (t) =>
      t.model_loaded &&
      t.status !== "blocked_clinical_data_required" &&
      t.status !== "deferred",
  );

  useEffect(() => {
    if (
      supportedTasks.length > 0 &&
      !supportedTasks.some((t) => t.task_id === selectedTaskId)
    ) {
      setSelectedTaskId(supportedTasks[0].task_id);
      setDraftValues(null);
      setActiveResultId(null);
      setStep(1);
    }
  }, [supportedTasks, selectedTaskId, setSelectedTaskId]);

  const selectedTaskObj = supportedTasks.find((t) => t.task_id === selectedTaskId);

  const schemaQ = useQuery({
    queryKey: ["model-schema", selectedTaskId],
    queryFn: () => shiftGuardApi.getModelSchema(selectedTaskId),
    enabled: Boolean(selectedTaskId) && Boolean(selectedTaskObj),
  });

  const handleFormStepChange = useCallback((formStep: 2 | 3) => {
    setStep((prev) => (prev === 1 || prev === 4 ? prev : formStep));
  }, []);

  const predictMutation = useMutation({
    mutationFn: async (vars: {
      features: Record<string, unknown>;
      includeExplanation: boolean;
      includeEvidence: boolean;
    }) => {
      const pred = await shiftGuardApi.submitPrediction({
        task_id: selectedTaskId,
        model_version: schemaQ.data?.model_version,
        features: vars.features,
        include_explanation: vars.includeExplanation,
        include_evidence: vars.includeEvidence,
        top_k_features: 8,
        evidence_top_k: 4,
      });
      let rel = null;
      try {
        rel = await shiftGuardApi.evaluateReliability({
          task_id: selectedTaskId,
          model_version: schemaQ.data?.model_version,
          features: vars.features,
        });
      } catch {
        rel = null;
      }
      return { pred, rel, features: vars.features };
    },
    onSuccess: ({ pred, rel, features }) => {
      setSubmitError(null);
      setDraftValues(features);
      const labels: Record<string, string> = {};
      const units: Record<string, string> = {};
      for (const f of schemaQ.data?.fields ?? []) {
        labels[f.name] = f.label;
        units[f.name] = f.unit;
      }
      addSession({
        id: pred.request_id,
        timestampIso: pred.prediction_timestamp_utc ?? new Date().toISOString(),
        taskId: selectedTaskId,
        taskName: getTaskFriendlyTitle(selectedTaskId),
        modelName: schemaQ.data?.model_name ?? pred.model_name,
        featureLabels: labels,
        featureUnits: units,
        submittedFeatures: features,
        prediction: pred,
        reliability: rel,
      });
      setActiveResultId(pred.request_id);
      setStep(4);
    },
    onError: (err: unknown) => {
      setSubmitError(
        err instanceof ApiClientError
          ? err.message
          : "Unable to complete the assessment right now. Please check the service connection.",
      );
    },
  });

  // Strict match to activeResultId so a stale result NEVER appears alongside modified inputs
  const currentResultSession =
    step === 4 && activeResultId
      ? sessions.find((s) => s.id === activeResultId && s.taskId === selectedTaskId) ?? null
      : null;

  const pdfMutation = useMutation({
    mutationFn: async () => {
      if (!currentResultSession) throw new Error("No active assessment result available.");
      return shiftGuardApi.downloadAssessmentReportPdf({
        assessment_id: currentResultSession.id,
        timestamp_iso: currentResultSession.timestampIso,
        task_id: currentResultSession.taskId,
        task_name: currentResultSession.taskName,
        model_name:
          currentResultSession.modelName ?? currentResultSession.prediction.model_name,
        model_version: currentResultSession.prediction.model_version,
        submitted_features: currentResultSession.submittedFeatures,
        feature_labels: currentResultSession.featureLabels ?? {},
        feature_units: currentResultSession.featureUnits ?? {},
        prediction: currentResultSession.prediction,
        reliability: currentResultSession.reliability,
      });
    },
    onSuccess: (blob) => {
      setPdfError(null);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `shiftguard-report-${currentResultSession?.id ?? "assessment"}.pdf`;
      a.click();
      URL.revokeObjectURL(url);
    },
    onError: (err: unknown) => {
      setPdfError(err instanceof Error ? err.message : "Failed to generate PDF report.");
    },
  });

  const featureLabels: Record<string, string> = {};
  for (const f of schemaQ.data?.fields ?? []) featureLabels[f.name] = f.label;

  const selectAssessment = (taskId: string) => {
    setSelectedTaskId(taskId);
    setDraftValues(null);
    setActiveResultId(null);
    setSubmitError(null);
    setPdfError(null);
    setStep(2);
  };

  return (
    <div className="space-y-6">
      {/* Clean 4-Step Wizard Bar */}
      <div className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-base font-semibold text-navy">
              {selectedTaskObj ? getTaskFriendlyTitle(selectedTaskObj.task_id) : "Patient Assessment"}
            </h2>
            <p className="mt-0.5 text-xs text-slateMuted">
              {selectedTaskObj
                ? getTaskFriendlySummary(selectedTaskObj.task_id)
                : "Follow the steps below to complete an assessment."}
            </p>
          </div>
          {step !== 1 && (
            <div className="flex w-full min-w-0 items-center gap-2 sm:w-auto">
              <label htmlFor="task-select" className="shrink-0 text-xs font-medium text-navy">
                Assessment:
              </label>
              <select
                id="task-select"
                value={selectedTaskId}
                onChange={(e) => selectAssessment(e.target.value)}
                className="w-full min-w-0 max-w-full truncate rounded-lg border border-borderSubtle bg-surface px-3 py-1.5 text-xs font-medium text-navy sm:w-auto"
              >
                {supportedTasks.map((t) => (
                  <option key={t.task_id} value={t.task_id}>
                    {getTaskFriendlyTitle(t.task_id)}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>

        <nav aria-label="Assessment Steps" className="mt-4 border-t border-borderSubtle pt-3.5">
          <ol className="flex flex-wrap items-center gap-x-6 gap-y-2 text-xs">
            {WORKFLOW_STEPS.map((s) => {
              const isCurrent = s.num === step;
              const isDone = s.num < step;
              return (
                <li
                  key={s.num}
                  className={`flex items-center gap-2 font-medium ${
                    isCurrent
                      ? "text-tealAccent"
                      : isDone
                      ? "text-navy"
                      : "text-zinc-400"
                  }`}
                >
                  <span
                    className={`inline-flex h-5 w-5 items-center justify-center rounded-full text-[11px] font-semibold ${
                      isCurrent
                        ? "bg-tealAccent text-white"
                        : isDone
                        ? "bg-softTeal text-tealAccent"
                        : "bg-zinc-100 text-zinc-400"
                    }`}
                  >
                    {s.num}
                  </span>
                  <span>{s.label}</span>
                </li>
              );
            })}
          </ol>
        </nav>
      </div>

      {/* Step 1 — Choose Assessment */}
      {step === 1 && (
        <section className="space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-navy">Step 1 — Choose Assessment</h3>
            <span className="text-xs text-slateMuted">
              Select the type of heart or ECG assessment you want to run
            </span>
          </div>
          {tasksQ.isLoading ? (
            <LoadingSkeleton rows={4} />
          ) : (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {supportedTasks.map((t) => {
                const selected = t.task_id === selectedTaskId;
                return (
                  <button
                    key={t.task_id}
                    type="button"
                    onClick={() => selectAssessment(t.task_id)}
                    className={`rounded-xl border p-5 text-left shadow-card transition-all ${
                      selected
                        ? "border-tealAccent bg-softTeal/30"
                        : "border-borderSubtle bg-surface hover:border-tealAccent/40"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-semibold text-navy">
                        {getTaskFriendlyTitle(t.task_id)}
                      </span>
                      <StatusBadge
                        status={t.status === "exploratory_low_sample" ? "exploratory" : "ready"}
                        label={t.status === "exploratory_low_sample" ? "Exploratory" : "Ready"}
                      />
                    </div>
                    <p className="mt-1.5 text-xs leading-relaxed text-slateMuted">
                      {getTaskFriendlySummary(t.task_id)}
                    </p>
                    <div className="mt-3 text-xs font-medium text-tealAccent">
                      Select &amp; Enter Information →
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </section>
      )}

      {/* Steps 2 & 3 — Enter Information + Review Information */}
      {(step === 2 || step === 3) && (
        <>
          {schemaQ.isLoading && <LoadingSkeleton rows={6} />}
          {schemaQ.isError && (
            <ErrorState message={schemaQ.error.message} onRetry={() => schemaQ.refetch()} />
          )}
          {schemaQ.data && selectedTaskObj && (
            <AssessmentForm
              schema={schemaQ.data}
              assessmentTitle={getTaskFriendlyTitle(selectedTaskObj.task_id)}
              initialValues={draftValues}
              isSubmitting={predictMutation.isPending}
              onStepChange={handleFormStepChange}
              onBackToChoose={() => {
                setActiveResultId(null);
                setStep(1);
              }}
              onSubmitFeatures={(features, opts) =>
                predictMutation.mutate({ features, ...opts })
              }
            />
          )}
        </>
      )}

      {submitError && <ErrorState title="Unable to Run Assessment" message={submitError} />}
      {pdfError && <ErrorState title="Unable to Download Report" message={pdfError} />}

      {/* Step 4 — View Result (Clean screen, never mixed with stale form counts) */}
      {step === 4 && currentResultSession && (
        <div className="space-y-6">
          <PredictionResult
            result={currentResultSession.prediction}
            reliability={currentResultSession.reliability}
            submittedFeatures={currentResultSession.submittedFeatures}
            featureLabels={featureLabels}
            onDownloadPdf={() => pdfMutation.mutate()}
            onEditInputs={() => {
              setActiveResultId(null);
              setStep(2);
            }}
            onStartNew={() => {
              setDraftValues(null);
              setActiveResultId(null);
              setStep(1);
            }}
            isDownloadingPdf={pdfMutation.isPending}
          />

          {currentResultSession.prediction.explanation &&
            currentResultSession.prediction.explanation.feature_contributions &&
            currentResultSession.prediction.explanation.feature_contributions.length > 0 && (
              <FeatureContributionChart
                title="What Influenced This Result"
                items={currentResultSession.prediction.explanation.feature_contributions}
                scaleLabel={currentResultSession.prediction.explanation.output_scale}
              />
            )}

          <div className="flex flex-wrap gap-3 text-xs">
            <Link
              to="/reliability"
              className="rounded-lg border border-borderSubtle bg-surface px-4 py-2 font-medium text-navy transition-colors hover:bg-zinc-50"
            >
              Inspect Result Reliability →
            </Link>
            <Link
              to="/explainability"
              className="rounded-lg border border-borderSubtle bg-surface px-4 py-2 font-medium text-navy transition-colors hover:bg-zinc-50"
            >
              See Full Feature Breakdown →
            </Link>
          </div>

          {currentResultSession.prediction.evidence &&
            currentResultSession.prediction.evidence.length > 0 && (
              <section className="space-y-3">
                <h3 className="text-sm font-semibold text-navy">Related Medical Research</h3>
                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  {dedupeEvidenceByDocument(currentResultSession.prediction.evidence).map((ev) => (
                    <EvidenceCard key={ev.chunk_id} passage={ev} />
                  ))}
                </div>
              </section>
            )}
        </div>
      )}
    </div>
  );
}
