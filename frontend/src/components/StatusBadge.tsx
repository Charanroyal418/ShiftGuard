interface StatusBadgeProps {
  status: string;
  label?: string;
}

export function StatusBadge({ status, label }: StatusBadgeProps) {
  const norm = status.toLowerCase();
  let classes = "border-borderSubtle bg-slate-100 text-slateMuted";

  if (
    norm === "accepted" ||
    norm === "ready" ||
    norm === "ok" ||
    norm === "supported" ||
    norm.includes("pass")
  ) {
    classes = "border-tealAccent/30 bg-softTeal text-tealAccent";
  } else if (
    norm.includes("caution") ||
    norm.includes("warning") ||
    norm.includes("pending") ||
    norm.includes("exploratory") ||
    norm.includes("deferred") ||
    norm.includes("partial")
  ) {
    classes = "border-warnAmber/30 bg-amber-50 text-warnAmber";
  } else if (
    norm === "abstained" ||
    norm === "invalid_input" ||
    norm === "unsupported_task" ||
    norm.includes("blocked") ||
    norm.includes("disabled") ||
    norm.includes("fail") ||
    norm.includes("error") ||
    norm.includes("unavailable")
  ) {
    classes = "border-criticalRed/30 bg-red-50 text-criticalRed";
  }

  return (
    <span
      className={`inline-flex items-center rounded border px-2 py-0.5 font-mono text-xs font-medium ${classes}`}
    >
      {label ?? status}
    </span>
  );
}
