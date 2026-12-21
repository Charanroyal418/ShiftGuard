import { Menu } from "lucide-react";
import { StatusBadge } from "./StatusBadge";

interface TopBarProps {
  pageTitle: string;
  backendHealthy: boolean;
  backendChecking: boolean;
  onOpenMobileNav: () => void;
}

export function TopBar({
  pageTitle,
  backendHealthy,
  backendChecking,
  onOpenMobileNav,
}: TopBarProps) {
  return (
    <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b border-borderSubtle bg-surface px-4 sm:px-6">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobileNav}
          aria-label="Open navigation menu"
          className="rounded border border-borderSubtle p-1.5 text-navy hover:bg-slate-50 lg:hidden"
        >
          <Menu className="h-4 w-4" />
        </button>
        <div>
          <h1 className="text-sm font-semibold text-navy sm:text-base">{pageTitle}</h1>
        </div>
      </div>

      <div className="flex items-center gap-2 sm:gap-3">
        <StatusBadge
          status={backendChecking ? "pending" : backendHealthy ? "ok" : "unavailable"}
          label={
            backendChecking
              ? "API: Checking"
              : backendHealthy
              ? "API: Connected"
              : "API: Offline"
          }
        />
        <span className="rounded border border-warnAmber/40 bg-amber-50 px-2.5 py-0.5 text-[11px] font-semibold text-warnAmber">
          Research Prototype
        </span>
      </div>
    </header>
  );
}
