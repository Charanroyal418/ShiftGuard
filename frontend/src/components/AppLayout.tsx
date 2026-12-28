import { useState, type ReactNode } from "react";
import { useLocation } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { shiftGuardApi } from "../api/client";
import { NAV_ITEMS, Sidebar } from "./Sidebar";
import { TopBar } from "./TopBar";

export function AppLayout({ children }: { children: ReactNode }) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: shiftGuardApi.getHealth,
    retry: 1,
    staleTime: 15000,
  });

  const currentNav =
    NAV_ITEMS.find((n) => (n.to === "/" ? location.pathname === "/" : location.pathname.startsWith(n.to))) ??
    NAV_ITEMS[0];

  return (
    <div className="flex min-h-screen bg-canvas text-navy">
      <Sidebar mobileOpen={mobileOpen} onCloseMobile={() => setMobileOpen(false)} />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar
          pageTitle={currentNav.label}
          backendHealthy={healthQuery.isSuccess && healthQuery.data?.status === "ok"}
          backendChecking={healthQuery.isLoading}
          onOpenMobileNav={() => setMobileOpen(true)}
        />
        <main className="mx-auto w-full max-w-5xl flex-1 px-5 py-8 sm:px-8">{children}</main>
        <footer className="border-t border-borderSubtle bg-surface/60 px-5 py-3.5 text-center text-xs text-slateMuted sm:px-8">
          Academic research prototype. Not intended for medical diagnosis.
        </footer>
      </div>
    </div>
  );
}
