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
      return `${field.label} must be a whole integer`;
    }
    if (field.min_value !== null && num < field.min_value) {
      return `Must be >= ${field.min_value} ${field.unit}`;
    }
    if (field.max_value !== null && num > field.max_value) {
      return `Must be <= ${field.max_value} ${field.unit}`;
    }
    return true;
  };

  return (
    <div className="space-y-1">
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={inputId} className="text-xs font-medium text-navy">
          {field.label}
          {!field.allow_null && <span className="ml-0.5 text-criticalRed">*</span>}
        </label>
        <span className="font-mono text-[11px] text-slateMuted">{field.unit}</span>
      </div>

      {field.options && field.options.length > 0 ? (
        <select
          id={inputId}
          {...register(field.name, { validate: validateValue })}
          className="w-full rounded border border-borderSubtle bg-surface px-2.5 py-1.5 text-xs text-navy"
        >
          <option value="">-- Missing / Unknown --</option>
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
              ? `${field.min_value}–${field.max_value} (optional)`
              : "Leave blank if missing"
          }
          {...register(field.name, { validate: validateValue })}
          className="w-full rounded border border-borderSubtle bg-surface px-2.5 py-1.5 font-mono text-xs text-navy placeholder:font-sans placeholder:text-slateMuted/70"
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
