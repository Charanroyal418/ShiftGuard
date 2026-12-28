import { useEffect, useState } from "react";
import { useForm } from "react-hook-form";
import type { ModelSchemaResponse, SchemaFieldDef } from "../types/api";
import { ClinicalInput } from "./ClinicalInput";
import { MissingDataAnalysis } from "./MissingDataAnalysis";

const FRIENDLY_GROUPS = [
  "Basic Information",
  "Symptoms and Exercise History",
  "Heart Measurements",
  "Blood Test Information",
] as const;

const EXERCISE_HISTORY_KEYS = new Set(["thalach", "oldpeak", "slope", "exang", "cp"]);

function resolveFriendlyGroup(field: SchemaFieldDef): (typeof FRIENDLY_GROUPS)[number] {
  if (field.group === "demographics" || field.group === "medical_history") {
    return "Basic Information";
  }
  if (field.group === "symptoms" || EXERCISE_HISTORY_KEYS.has(field.name)) {
    return "Symptoms and Exercise History";
  }
  if (field.group === "laboratory_measurements") {
    return "Blood Test Information";
  }
  return "Heart Measurements";
}

interface AssessmentFormProps {
  schema: ModelSchemaResponse;
  assessmentTitle: string;
  initialValues?: Record<string, unknown> | null;
  isSubmitting: boolean;
  onStepChange?: (step: 2 | 3) => void;
  onBackToChoose?: () => void;
  onSubmitFeatures: (
    features: Record<string, unknown>,
    options: { includeExplanation: boolean; includeEvidence: boolean },
  ) => void;
}

function buildValuesFromInitial(
  fields: SchemaFieldDef[],
  initial?: Record<string, unknown> | null,
): Record<string, string> {
  const out: Record<string, string> = {};
  for (const f of fields) {
    const val = initial?.[f.name];
    if (val === null || val === undefined) {
      out[f.name] = "";
    } else if (typeof val === "number" && Number.isFinite(val)) {
      out[f.name] = String(Number(val.toFixed(4)));
    } else {
      out[f.name] = String(val);
    }
  }
  return out;
}

export function AssessmentForm({
  schema,
  assessmentTitle,
  initialValues,
  isSubmitting,
  onStepChange,
  onBackToChoose,
  onSubmitFeatures,
}: AssessmentFormProps) {
  const [includeExplanation, setIncludeExplanation] = useState(true);
  const [includeEvidence, setIncludeEvidence] = useState(true);
  const [reviewPayload, setReviewPayload] = useState<Record<string, unknown> | null>(null);

  const {
    register,
    handleSubmit,
    reset,
    watch,
    formState: { errors },
  } = useForm<Record<string, string>>({
    defaultValues: buildValuesFromInitial(schema.fields, initialValues),
    mode: "onBlur",
  });

  useEffect(() => {
    reset(buildValuesFromInitial(schema.fields, initialValues));
    setReviewPayload(null);
    onStepChange?.(2);
  }, [schema.task_id, schema.fields, initialValues, reset, onStepChange]);

  const currentValues = watch();
  const missingFeatures = schema.fields
    .filter((f) => !(currentValues[f.name] ?? "").trim())
    .map((f) => f.name);

  const featureLabels: Record<string, string> = {};
  for (const f of schema.fields) featureLabels[f.name] = f.label;

  const grouped = FRIENDLY_GROUPS.map((title) => ({
    title,
    fields: schema.fields.filter((f) => resolveFriendlyGroup(f) === title),
  })).filter((g) => g.fields.length > 0);

  const handleLoadExample = () => {
    reset(buildValuesFromInitial(schema.fields, schema.synthetic_example_case.features));
    setReviewPayload(null);
    onStepChange?.(2);
  };

  const handleReset = () => {
    reset(buildValuesFromInitial(schema.fields, null));
    setReviewPayload(null);
    onStepChange?.(2);
  };

  const onEnterReview = (formValues: Record<string, string>) => {
    const parsed: Record<string, unknown> = {};
    for (const f of schema.fields) {
      const raw = (formValues[f.name] ?? "").trim();
      if (!raw) {
        parsed[f.name] = null;
      } else if (f.data_type === "categorical") {
        const asNum = Number(raw);
        parsed[f.name] = Number.isNaN(asNum) ? raw : asNum;
      } else {
        parsed[f.name] = Number(raw);
      }
    }
    setReviewPayload(parsed);
    onStepChange?.(3);
  };

  if (reviewPayload) {
    const reviewMissing = schema.fields
      .filter(
        (f) =>
          reviewPayload[f.name] === null ||
          reviewPayload[f.name] === undefined ||
          reviewPayload[f.name] === "",
      )
      .map((f) => f.name);
    const completedCount = schema.field_count - reviewMissing.length;

    return (
      <div className="space-y-5 rounded-xl border border-borderSubtle bg-surface p-6 shadow-card">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-borderSubtle pb-4">
          <div>
            <h3 className="text-base font-semibold text-navy">Step 3 — Review Information</h3>
            <p className="mt-0.5 text-xs text-slateMuted">
              {assessmentTitle} · {completedCount} of {schema.field_count} fields completed
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              setReviewPayload(null);
              onStepChange?.(2);
            }}
            className="rounded-lg border border-borderSubtle bg-surface px-3.5 py-1.5 text-xs font-medium text-navy transition-colors hover:bg-zinc-50"
          >
            Edit Information
          </button>
        </div>

        <MissingDataAnalysis
          totalExpected={schema.field_count}
          missingFeatures={reviewMissing}
          featureLabels={featureLabels}
          maxMissingFraction={schema.max_missing_fraction_allowed}
          showThresholdNotice
        />

        <div className="overflow-x-auto rounded-lg border border-borderSubtle">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-borderSubtle bg-canvas text-[11px] font-medium text-slateMuted">
              <tr>
                <th className="px-4 py-2.5">Measurement</th>
                <th className="px-4 py-2.5">Entered Value</th>
                <th className="px-4 py-2.5 text-right">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-borderSubtle">
              {schema.fields.map((f) => {
                const v = reviewPayload[f.name];
                const isMiss = v === null || v === undefined || v === "";
                const unitLabel =
                  f.unit && f.unit !== "numeric" && f.unit !== "category" ? ` ${f.unit}` : "";
                return (
                  <tr key={f.name} className={isMiss ? "bg-warmSand/40" : ""}>
                    <td className="px-4 py-2.5 font-medium text-navy">{f.label}</td>
                    <td className="px-4 py-2.5 tabular-nums text-navy">
                      {isMiss ? "Not provided" : `${v}${unitLabel}`}
                    </td>
                    <td className="px-4 py-2.5 text-right">
                      <span
                        className={`inline-block rounded-full px-2.5 py-0.5 text-[11px] font-medium ${
                          isMiss
                            ? "bg-warmSand text-warnAmber"
                            : "bg-softTeal text-tealAccent"
                        }`}
                      >
                        {isMiss ? "Missing" : "Entered"}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4 border-t border-borderSubtle pt-4">
          <div className="flex flex-wrap gap-5 text-xs text-navy">
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={includeExplanation}
                onChange={(e) => setIncludeExplanation(e.target.checked)}
                className="rounded border-borderSubtle text-tealAccent"
              />
              Show what influenced the result
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={includeEvidence}
                onChange={(e) => setIncludeEvidence(e.target.checked)}
                className="rounded border-borderSubtle text-tealAccent"
              />
              Include medical research articles
            </label>
          </div>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => {
                setReviewPayload(null);
                onStepChange?.(2);
              }}
              className="rounded-lg border border-borderSubtle bg-surface px-4 py-2 text-xs font-medium text-navy transition-colors hover:bg-zinc-50"
            >
              Back to Edit
            </button>
            <button
              type="button"
              disabled={isSubmitting}
              onClick={() =>
                onSubmitFeatures({ ...reviewPayload }, { includeExplanation, includeEvidence })
              }
              className="rounded-lg bg-tealAccent px-5 py-2 text-xs font-semibold text-white transition-colors hover:bg-tealAccent/90 disabled:opacity-60"
            >
              {isSubmitting ? "Checking Result..." : "Get Assessment Result"}
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <form onSubmit={handleSubmit(onEnterReview)} noValidate className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-borderSubtle bg-surface px-5 py-4 shadow-card">
        <div>
          <h3 className="text-sm font-semibold text-navy">Step 2 — Enter Information</h3>
          <p className="mt-0.5 text-xs text-slateMuted">
            Enter standard measurements from the patient record (not live monitor readings).
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          {onBackToChoose && (
            <button
              type="button"
              onClick={onBackToChoose}
              className="rounded-lg border border-borderSubtle bg-surface px-3 py-1.5 text-xs font-medium text-slateMuted transition-colors hover:bg-zinc-50 hover:text-navy"
            >
              Change Assessment
            </button>
          )}
          <button
            type="button"
            onClick={handleLoadExample}
            className="rounded-lg border border-tealAccent/30 bg-softTeal px-3 py-1.5 text-xs font-medium text-tealAccent transition-colors hover:bg-softTeal/80"
          >
            Load Sample Patient
          </button>
          <button
            type="button"
            onClick={handleReset}
            className="rounded-lg border border-borderSubtle bg-surface px-3 py-1.5 text-xs font-medium text-navy transition-colors hover:bg-zinc-50"
          >
            Clear Fields
          </button>
        </div>
      </div>

      <MissingDataAnalysis
        totalExpected={schema.field_count}
        missingFeatures={missingFeatures}
        featureLabels={featureLabels}
        maxMissingFraction={schema.max_missing_fraction_allowed}
        compact
        showThresholdNotice={false}
      />

      {grouped.map((grp) => (
        <section key={grp.title} className="rounded-xl border border-borderSubtle bg-surface p-5 shadow-card">
          <h4 className="border-b border-borderSubtle pb-2.5 text-xs font-semibold text-navy">
            {grp.title}
          </h4>
          <div className="mt-4 grid grid-cols-1 gap-x-6 gap-y-5 md:grid-cols-2 lg:grid-cols-3">
            {grp.fields.map((field) => (
              <ClinicalInput
                key={field.name}
                field={field}
                register={register}
                errorMessage={errors[field.name]?.message}
              />
            ))}
          </div>
        </section>
      ))}

      <div className="flex flex-wrap items-center justify-end gap-3 rounded-xl border border-borderSubtle bg-surface px-5 py-4 shadow-card">
        <button
          type="submit"
          disabled={isSubmitting}
          className="rounded-lg bg-tealAccent px-5 py-2.5 text-xs font-semibold text-white transition-colors hover:bg-tealAccent/90 disabled:opacity-60"
        >
          Review Information →
        </button>
      </div>
    </form>
  );
}
