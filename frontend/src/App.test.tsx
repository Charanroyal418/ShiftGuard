import { render, screen } from "@testing-library/react";
import "@testing-library/jest-dom";
import { describe, it, expect, vi, beforeEach } from "vitest";
import App from "./App";

describe("ShiftGuard App Shell & Offline Guard", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders honest backend unavailable notice when API is unreachable", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("Connection refused"));
    render(<App />);
    expect(screen.getAllByText(/ShiftGuard/i).length).toBeGreaterThanOrEqual(1);
    const errs = await screen.findAllByText(/Unable to reach ShiftGuard API/i);
    expect(errs.length).toBeGreaterThanOrEqual(1);
  });
});
