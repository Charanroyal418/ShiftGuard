import { AlertCircle } from "lucide-react";

interface ErrorStateProps {
  title?: string;
  message: string;
  onRetry?: () => void;
}

export function ErrorState({
  title = "Backend Request Failed",
  message,
  onRetry,
}: ErrorStateProps) {
  return (
    <div
      role="alert"
      className="rounded-md border border-criticalRed/30 bg-red-50/70 p-4 text-sm text-navy"
    >
      <div className="flex items-start gap-2.5">
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-criticalRed" />
        <div className="flex-1">
          <div className="font-semibold text-criticalRed">{title}</div>
          <p className="mt-1 text-xs text-navy/90">{message}</p>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="mt-3 rounded border border-borderSubtle bg-surface px-3 py-1 text-xs font-medium text-navy hover:bg-slate-50"
            >
              Retry Connection
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
