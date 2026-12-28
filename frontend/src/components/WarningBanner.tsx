import type { ReactNode } from "react";

interface WarningBannerProps {
  variant?: "critical" | "warning" | "info";
  title: string;
  children: ReactNode;
}

export function WarningBanner({
  variant = "info",
  title,
  children,
}: WarningBannerProps) {
  const styles =
    variant === "critical"
      ? "border-amber-200 bg-warmSand/90 text-navy"
      : variant === "warning"
      ? "border-borderSubtle bg-warmSand/60 text-navy"
      : "border-borderSubtle bg-surface text-navy";

  return (
    <div
      role="alert"
      className={`rounded-xl border px-4 py-3.5 text-sm shadow-card ${styles}`}
    >
      <div className="text-xs font-semibold text-navy">{title}</div>
      <div className="mt-1 text-xs leading-relaxed text-slateMuted">{children}</div>
    </div>
  );
}
