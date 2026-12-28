interface StatusBadgeProps {
  status: string;
  label?: string;
}

export function StatusBadge({ status, label }: StatusBadgeProps) {
  const norm = status.toLowerCase();
  let classes = "border-borderSubtle bg-zinc-100/70 text-slateMuted";
  let dotColor = "bg-zinc-400";

  if (
    norm === "accepted" ||
    norm === "ready" ||
    norm === "ok" ||
    norm === "supported" ||
    norm.includes("pass")
  ) {
    classes = "border-tealAccent/20 bg-softTeal text-tealAccent";
    dotColor = "bg-tealAccent";
  } else if (
    norm.includes("caution") ||
    norm.includes("warning") ||
    norm.includes("pending") ||
    norm.includes("exploratory") ||
    norm.includes("deferred") ||
    norm.includes("partial")
  ) {
    classes = "border-amber-200/80 bg-warmSand text-warnAmber";
    dotColor = "bg-warnAmber";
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
    classes = "border-amber-200 bg-warmSand text-warnAmber";
    dotColor = "bg-warnAmber";
  }

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${classes}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${dotColor}`} aria-hidden="true" />
      <span>{label ?? status}</span>
    </span>
  );
}
