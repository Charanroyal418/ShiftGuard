import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { ApiClientError, shiftGuardApi } from "../api/client";
import { AssessmentForm } from "../components/AssessmentForm";
import { EmptyState } from "../components/EmptyState";
import { ErrorState } from "../components/ErrorState";
import { EvidenceCard } from "../components/EvidenceCard";
import { FeatureContributionChart } from "../components/FeatureContributionChart";
import { LoadingSkeleton } from "../components/LoadingSkeleton";
import { PredictionResult } from "../components/PredictionResult";
import { StatusBadge } from "../components/StatusBadge";
import { WarningBanner } from "../components/WarningBanner";
import { useResearchSession } from "../context/SessionContext";

export function ClinicalAssessmentPage() {
  const { selectedTaskId, setSelectedTaskId, addSession, activeSession } = useResearchSession();
  const [submitError, setSubmitError] = useState<string | null>(null);

  const tasksQ = useQuery({ queryKey: ["tasks"], queryFn: shiftGuardApi.getTasks });
  const selectedTaskObj = (tasksQ.data ?? []).find((t) => t.task_id === selectedTaskId);
  const isTaskSupported =
    selectedTaskObj?.model_loaded &&
    selectedTaskObj.status !== "blocked_clinical_data_required" &&
    selectedTaskObj.status !== "deferred";

  const schemaQ = useQuery({
    queryKey: ["model-schema", selectedTaskId],
    queryFn: () => shiftGuardApi.getModelSchema(selectedTaskId),
    enabled: Boolean(selectedTaskId) && Boolean(isTaskSupported),
  });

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
        top_k_features: 6,
        evidence_top_k: 3,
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
      addSession({
        id: pred.request_id,
        timestampIso: new Date().toISOString(),
        taskId: selectedTaskId,
        submittedFeatures: features,
        prediction: pred,
        reliability: rel,
      });
    },
    onError: (err: unknown) => {
      setSubmitError(
        err instanceof ApiClientError
          ? err.message
          : "Prediction request failed. Verify backend connectivity.",
      );
    },
  });

  const latestForTask =
    activeSession && activeSession.taskId === selectedTaskId ? activeSession.prediction : null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-md border border-borderSubtle bg-surface p-4 shadow-sm">
        <div>
          <h2 className="text-base font-semibold text-navy">Structured Clinical Assessment</h2>
          <p className="text-xs text-slateMuted">
            Forms are generated dynamically from the selected model&apos;s validated Phase 3 input
            schema. No inputs are persisted or sent to external services.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="task-select" className="text-xs font-medium text-navy">
            Prediction Task:
          </label>
          <select
            id="task-select"
            value={selectedTaskId}
            onChange={(e) => {
              setSelectedTaskId(e.target.value);
              setSubmitError(null);
            }}
            className="rounded border border-borderSubtle bg-surface px-3 py-1.5 text-xs font-medium text-navy"
          >
            {(tasksQ.data ?? []).map((t) => (
              <option key={t.task_id} value={t.task_id}>
                {t.task_id} ({t.status})
              </option>
            ))}
          </select>
        </div>
      </div>

      {selectedTaskObj && !isTaskSupported && (
        <WarningBanner
          variant="critical"
          title={`Task '${selectedTaskObj.task_id}' Not Available (${selectedTaskObj.status})`}
        >
          {selectedTaskObj.blocker_details ??
            "This task has no trained model in the current registry and cannot accept predictions."}
        </WarningBanner>
      )}

      {selectedTaskObj && isTaskSupported && (
        <div className="rounded-md border border-borderSubtle bg-surface px-4 py-3 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold text-navy">{selectedTaskObj.task_name}</span>
            <StatusBadge status={selectedTaskObj.status} />
          </div>
          <p className="mt-1 text-slateMuted">{selectedTaskObj.clinical_objective}</p>
        </div>
      )}

      {schemaQ.isLoading && <LoadingSkeleton rows={6} />}
      {schemaQ.isError && (
        <ErrorState message={schemaQ.error.message} onRetry={() => schemaQ.refetch()} />
      )}

      {schemaQ.data && isTaskSupported && (
        <AssessmentForm
          schema={schemaQ.data}
          isSubmitting={predictMutation.isPending}
          onSubmitFeatures={(features, opts) =>
            predictMutation.mutate({ features, ...opts })
          }
        />
      )}

      {submitError && <ErrorState title="Assessment Submission Error" message={submitError} />}

      {latestForTask ? (
        <div className="space-y-5">
          <PredictionResult result={latestForTask} />
          {latestForTask.explanation &&
            latestForTask.explanation.feature_contributions &&
            latestForTask.explanation.feature_contributions.length > 0 && (
              <FeatureContributionChart
                title="Local Prediction SHAP Contributions"
                items={latestForTask.explanation.feature_contributions}
                scaleLabel={latestForTask.explanation.output_scale}
              />
            )}
          {latestForTask.evidence && latestForTask.evidence.length > 0 && (
            <section className="space-y-3">
              <h3 className="text-sm font-semibold text-navy">
                Decoupled Research Literature Context (Informational Only)
              </h3>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {latestForTask.evidence.map((ev) => (
                  <EvidenceCard key={ev.chunk_id} passage={ev} />
                ))}
              </div>
            </section>
          )}
        </div>
      ) : (
        isTaskSupported && (
          <EmptyState
            title="No assessment submitted yet"
            description="Complete the clinical input schema or load the synthetic example fixture above, then click Submit Assessment."
          />
        )
      )}
    </div>
  );
}
