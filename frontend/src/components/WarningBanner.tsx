import { AlertTriangle, ShieldAlert, Info } from "lucide-react";
import type { ReactNode } from "react";

interface WarningBannerProps {
  variant?: "critical" | "warning" | "info";
  title: string;
  children: ReactNode;
}

export function WarningBanner({
  variant = "warning",
  title,
  children,
}: WarningBannerProps) {
  const styles =
    variant === "critical"
      ? "border-criticalRed/40 bg-red-50 text-navy"
      : variant === "warning"
      ? "border-warnAmber/40 bg-amber-50 text-navy"
      : "border-tealAccent/30 bg-softTeal/50 text-navy";

  const iconColor =
    variant === "critical"
      ? "text-criticalRed"
      : variant === "warning"
      ? "text-warnAmber"
      : "text-tealAccent";

  const Icon =
    variant === "critical" ? ShieldAlert : variant === "warning" ? AlertTriangle : Info;

  return (
    <div
      role="alert"
      className={`flex items-start gap-3 rounded-md border px-4 py-3 text-sm ${styles}`}
    >
      <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${iconColor}`} aria-hidden="true" />
      <div className="min-w-0 flex-1">
        <div className="font-semibold">{title}</div>
        <div className="mt-0.5 text-xs leading-relaxed text-navy/90">{children}</div>
      </div>
    </div>
  );
}
