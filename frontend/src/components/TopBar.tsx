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
    <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-borderSubtle bg-surface/95 px-5 backdrop-blur-sm sm:px-8">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobileNav}
          aria-label="Open navigation menu"
          className="rounded-lg border border-borderSubtle p-1.5 text-navy hover:bg-zinc-100 lg:hidden"
        >
          <Menu className="h-4 w-4" />
        </button>
        <h1 className="font-display text-base font-semibold tracking-tight text-navy">
          {pageTitle}
        </h1>
      </div>

      <StatusBadge
        status={backendChecking ? "pending" : backendHealthy ? "ok" : "unavailable"}
        label={
          backendChecking
            ? "Checking Service"
            : backendHealthy
            ? "Service Ready"
            : "Service Offline"
        }
      />
    </header>
  );
}
