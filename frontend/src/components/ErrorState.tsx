import { AlertCircle } from "lucide-react";

interface ErrorStateProps {
  title?: string;
  message?: string;
  error?: unknown;
  onRetry?: () => void;
}

export function ErrorState({
  title = "Unable to Connect",
  message,
  error,
  onRetry,
}: ErrorStateProps) {
  const displayMessage =
    message ??
    (error instanceof Error ? error.message : "Unable to complete the request.");

  return (
    <div
      role="alert"
      className="rounded-xl border border-amber-200 bg-warmSand p-5 text-sm text-navy shadow-card"
    >
      <div className="flex items-start gap-3">
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-warnAmber" />
        <div className="flex-1">
          <div className="text-xs font-semibold text-navy">{title}</div>
          <p className="mt-1 text-xs leading-relaxed text-slateMuted">{displayMessage}</p>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="mt-3 rounded-lg border border-borderSubtle bg-surface px-3.5 py-1.5 text-xs font-medium text-navy transition-colors hover:bg-zinc-50"
            >
              Try Again
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
