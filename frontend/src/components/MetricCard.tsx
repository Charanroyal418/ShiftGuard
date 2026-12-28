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
    <div className="rounded-lg border border-borderSubtle bg-surface px-4 py-3.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-medium text-slateMuted">{label}</span>
        {tooltip && (
          <span
            title={tooltip}
            aria-label={tooltip}
            className="cursor-help text-zinc-400 transition-colors hover:text-navy"
          >
            <Info className="h-3.5 w-3.5" />
          </span>
        )}
      </div>
      <div className={`mt-1 text-lg font-semibold tracking-tight tabular-nums ${valueColor}`}>
        {value}
      </div>
      {subtitle && <p className="mt-1 text-[11px] leading-snug text-slateMuted">{subtitle}</p>}
    </div>
  );
}
