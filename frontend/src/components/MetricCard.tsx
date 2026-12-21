import { Info } from "lucide-react";

interface MetricCardProps {
  label: string;
  value: string | number;
  subtitle?: string;
  tooltip?: string;
  accent?: "default" | "teal" | "amber" | "red";
}

export function MetricCard({
  label,
  value,
  subtitle,
  tooltip,
  accent = "default",
}: MetricCardProps) {
  const valueColor =
    accent === "teal"
      ? "text-tealAccent"
      : accent === "amber"
      ? "text-warnAmber"
      : accent === "red"
      ? "text-criticalRed"
      : "text-navy";

  return (
    <div className="rounded-md border border-borderSubtle bg-surface p-4 shadow-sm">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium uppercase tracking-wide text-slateMuted">
          {label}
        </span>
        {tooltip && (
          <span
            title={tooltip}
            aria-label={tooltip}
            className="cursor-help text-slateMuted hover:text-navy"
          >
            <Info className="h-3.5 w-3.5" />
          </span>
        )}
      </div>
      <div className={`mt-1.5 font-mono text-xl font-semibold ${valueColor}`}>
        {value}
      </div>
      {subtitle && <p className="mt-1 text-xs text-slateMuted">{subtitle}</p>}
    </div>
  );
}
