import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppLayout } from "./components/AppLayout";
import { SessionProvider } from "./context/SessionContext";
import { ClinicalAssessmentPage } from "./pages/ClinicalAssessmentPage";
import { DifferentialResearchPage } from "./pages/DifferentialResearchPage";
import { EvidenceExplorerPage } from "./pages/EvidenceExplorerPage";
import { ExplainabilityPage } from "./pages/ExplainabilityPage";
import { ModelPerformancePage } from "./pages/ModelPerformancePage";
import { OverviewPage } from "./pages/OverviewPage";
import { ReliabilityAnalysisPage } from "./pages/ReliabilityAnalysisPage";
import { ResearchReportsPage } from "./pages/ResearchReportsPage";
import { SystemStatusPage } from "./pages/SystemStatusPage";

export function ShiftGuardRouterApp({ queryClient }: { queryClient?: QueryClient }) {
  const client =
    queryClient ??
    new QueryClient({
      defaultOptions: {
        queries: {
          refetchOnWindowFocus: false,
          retry: false,
        },
      },
    });

  return (
    <QueryClientProvider client={client}>
      <SessionProvider>
        <AppLayout>
          <Routes>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/assess" element={<ClinicalAssessmentPage />} />
            <Route path="/differential" element={<DifferentialResearchPage />} />
            <Route path="/reliability" element={<ReliabilityAnalysisPage />} />
            <Route path="/explainability" element={<ExplainabilityPage />} />
            <Route path="/evidence" element={<EvidenceExplorerPage />} />
            <Route path="/performance" element={<ModelPerformancePage />} />
            <Route path="/reports" element={<ResearchReportsPage />} />
            <Route path="/system" element={<SystemStatusPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </AppLayout>
      </SessionProvider>
    </QueryClientProvider>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <ShiftGuardRouterApp />
    </BrowserRouter>
  );
}
