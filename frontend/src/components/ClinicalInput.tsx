import type { UseFormRegister } from "react-hook-form";
import type { SchemaFieldDef } from "../types/api";

interface ClinicalInputProps {
  field: SchemaFieldDef;
  register: UseFormRegister<Record<string, string>>;
  errorMessage?: string;
}

export function ClinicalInput({ field, register, errorMessage }: ClinicalInputProps) {
  const inputId = `field-${field.name}`;

  const validateValue = (raw: string): true | string => {
    const trimmed = raw.trim();
    if (!trimmed) {
      return field.allow_null ? true : `${field.label} is required`;
    }
    if (field.data_type === "categorical") {
      return true;
    }
    const num = Number(trimmed);
    if (Number.isNaN(num)) {
      return `${field.label} must be a valid number`;
    }
    if (field.data_type === "integer" && !Number.isInteger(num)) {
      return `${field.label} must be a whole number`;
    }
    if (field.min_value !== null && num < field.min_value) {
      return `Please enter ${field.min_value} or higher`;
    }
    if (field.max_value !== null && num > field.max_value) {
      return `Please enter ${field.max_value} or lower`;
    }
    return true;
  };

  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={inputId} className="text-xs font-medium text-navy">
          {field.label}
        </label>
        {field.unit && field.unit !== "numeric" && field.unit !== "category" && (
          <span className="text-[11px] text-slateMuted">{field.unit}</span>
        )}
      </div>

      {field.options && field.options.length > 0 ? (
        <select
          id={inputId}
          {...register(field.name, { validate: validateValue })}
          className="w-full rounded-lg border border-borderSubtle bg-surface px-3 py-2 text-xs text-navy transition-colors focus:border-tealAccent"
        >
          <option value="">Not provided</option>
          {field.options.map((opt) => (
            <option key={String(opt.value)} value={String(opt.value)}>
              {opt.label}
            </option>
          ))}
        </select>
      ) : (
        <input
          id={inputId}
          type="number"
          step={field.data_type === "integer" ? "1" : "any"}
          placeholder={
            field.min_value !== null && field.max_value !== null
              ? `${field.min_value} to ${field.max_value}`
              : "Enter value"
          }
          {...register(field.name, { validate: validateValue })}
          className="w-full rounded-lg border border-borderSubtle bg-surface px-3 py-2 text-xs tabular-nums text-navy transition-colors placeholder:text-zinc-400 focus:border-tealAccent"
        />
      )}

      <p className="text-[11px] leading-snug text-slateMuted">{field.description}</p>
      {errorMessage && (
        <p role="alert" className="text-[11px] font-medium text-criticalRed">
          {errorMessage}
        </p>
      )}
    </div>
  );
}
