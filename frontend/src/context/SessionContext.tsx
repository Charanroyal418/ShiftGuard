import React, { createContext, useContext, useState } from "react";
import type { SessionAssessmentRecord } from "../types/api";

interface SessionContextValue {
  selectedTaskId: string;
  setSelectedTaskId: (taskId: string) => void;
  sessions: SessionAssessmentRecord[];
  activeSession: SessionAssessmentRecord | null;
  addSession: (record: SessionAssessmentRecord) => void;
  selectSession: (id: string) => void;
  clearSessions: () => void;
}

const SessionContext = createContext<SessionContextValue | undefined>(undefined);

/**
 * Memory-only session store for research assessments.
 * Clinical inputs are NEVER persisted to localStorage/sessionStorage or cookies.
 */
export function SessionProvider({ children }: { children: React.ReactNode }) {
  const [selectedTaskId, setSelectedTaskId] = useState<string>("heart_disease_cleveland");
  const [sessions, setSessions] = useState<SessionAssessmentRecord[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);

  const addSession = (record: SessionAssessmentRecord) => {
    setSessions((prev) => [record, ...prev].slice(0, 10));
    setActiveId(record.id);
    setSelectedTaskId(record.taskId);
  };

  const clearSessions = () => {
    setSessions([]);
    setActiveId(null);
  };

  const activeSession = sessions.find((s) => s.id === activeId) ?? sessions[0] ?? null;

  return (
    <SessionContext.Provider
      value={{
        selectedTaskId,
        setSelectedTaskId,
        sessions,
        activeSession,
        addSession,
        selectSession: setActiveId,
        clearSessions,
      }}
    >
      {children}
    </SessionContext.Provider>
  );
}

export function useResearchSession() {
  const ctx = useContext(SessionContext);
  if (!ctx) {
    throw new Error("useResearchSession must be used inside SessionProvider");
  }
  return ctx;
}
