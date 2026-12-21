import { useEffect, useState } from "react";
import { useForm } from "react-hook-form";
import type { ModelSchemaResponse, SchemaFieldDef } from "../types/api";
import { ClinicalInput } from "./ClinicalInput";

const GROUP_TITLES: Record<string, string> = {
  demographics: "Demographic Features",
  symptoms: "Symptoms & Exertional History",
  clinical_measurements: "Clinical & Hemodynamic Measurements",
  medical_history: "Medical History",
  laboratory_measurements: "Laboratory Measurements",
  ecg_echo_features: "Cardiac Investigation Features (ECG / ECHO)",
};

const GROUP_ORDER = [
  "demographics",
  "symptoms",
  "clinical_measurements",
  "medical_history",
  "laboratory_measurements",
  "ecg_echo_features",
];

interface AssessmentFormProps {
  schema: ModelSchemaResponse;
  isSubmitting: boolean;
  onSubmitFeatures: (
    features: Record<string, unknown>,
    options: { includeExplanation: boolean; includeEvidence: boolean },
  ) => void;
}

function buildEmptyValues(fields: SchemaFieldDef[]): Record<string, string> {
  const out: Record<string, string> = {};
  for (const f of fields) out[f.name] = "";
  return out;
}

export function AssessmentForm({ schema, isSubmitting, onSubmitFeatures }: AssessmentFormProps) {
  const [includeExplanation, setIncludeExplanation] = useState(true);
  const [includeEvidence, setIncludeEvidence] = useState(true);

  const {
    register,
    handleSubmit,
    reset,
    watch,
    formState: { errors },
  } = useForm<Record<string, string>>({
    defaultValues: buildEmptyValues(schema.fields),
    mode: "onBlur",
  });

  useEffect(() => {
    reset(buildEmptyValues(schema.fields));
  }, [schema.task_id, schema.fields, reset]);

  const currentValues = watch();
  const missingCount = schema.fields.filter((f) => !(currentValues[f.name] ?? "").trim()).length;
  const missingFraction = schema.field_count > 0 ? missingCount / schema.field_count : 0;

  const grouped = GROUP_ORDER.map((g) => ({
    key: g,
    title: GROUP_TITLES[g] ?? g,
    fields: schema.fields.filter((f) => f.group === g),
  })).filter((g) => g.fields.length > 0);

  const otherFields = schema.fields.filter((f) => !GROUP_ORDER.includes(f.group));
  if (otherFields.length > 0) {
    grouped.push({ key: "other", title: "Other Supported Features", fields: otherFields });
  }

  const handleLoadExample = () => {
    const filled: Record<string, string> = {};
    for (const f of schema.fields) {
      const exVal = schema.synthetic_example_case.features[f.name];
      filled[f.name] = exVal === null || exVal === undefined ? "" : String(exVal);
    }
    reset(filled);
  };

  const handleReset = () => {
    reset(buildEmptyValues(schema.fields));
  };

  const onValidSubmit = (formValues: Record<string, string>) => {
    // Convert blank fields explicitly to null — never silently substitute arbitrary 0 values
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
    onSubmitFeatures(parsed, { includeExplanation, includeEvidence });
  };

  return (
    <form onSubmit={handleSubmit(onValidSubmit)} noValidate className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-borderSubtle bg-surface px-4 py-3">
        <div className="text-xs text-slateMuted">
          Schema: <span className="font-mono font-medium text-navy">{schema.field_count} features</span> · Missing now:{" "}
          <span
            className={`font-mono font-medium ${
              missingFraction > schema.max_missing_fraction_allowed ? "text-warnAmber" : "text-navy"
            }`}
          >
            {Math.round(missingFraction * 100)}%
          </span>{" "}
          (backend abstains above {Math.round(schema.max_missing_fraction_allowed * 100)}%)
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={handleLoadExample}
            className="rounded border border-tealAccent/40 bg-softTeal px-3 py-1.5 text-xs font-medium text-tealAccent hover:bg-softTeal/80"
          >
            Load Synthetic Example
          </button>
          <button
            type="button"
            onClick={handleReset}
            className="rounded border border-borderSubtle bg-surface px-3 py-1.5 text-xs font-medium text-navy hover:bg-slate-50"
          >
            Reset Form
          </button>
        </div>
      </div>

      {grouped.map((grp) => (
        <section key={grp.key} className="rounded-md border border-borderSubtle bg-surface p-4 shadow-sm">
          <h3 className="border-b border-borderSubtle pb-2 text-xs font-semibold uppercase tracking-wide text-navy">
            {grp.title}
          </h3>
          <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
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

      <div className="flex flex-wrap items-center justify-between gap-4 rounded-md border border-borderSubtle bg-surface p-4 shadow-sm">
        <div className="flex flex-wrap gap-4 text-xs text-navy">
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={includeExplanation}
              onChange={(e) => setIncludeExplanation(e.target.checked)}
              className="rounded border-borderSubtle text-tealAccent"
            />
            Include SHAP explanation (when accepted)
          </label>
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={includeEvidence}
              onChange={(e) => setIncludeEvidence(e.target.checked)}
              className="rounded border-borderSubtle text-tealAccent"
            />
            Retrieve related literature (does not alter prediction)
          </label>
        </div>

        <button
          type="submit"
          disabled={isSubmitting}
          className="rounded-md bg-tealAccent px-5 py-2 text-xs font-semibold text-white hover:bg-tealAccent/90 disabled:opacity-60"
        >
          {isSubmitting ? "Evaluating Reliability..." : "Submit Assessment"}
        </button>
      </div>
    </form>
  );
}
