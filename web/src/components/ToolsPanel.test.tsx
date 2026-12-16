import { describe, it, expect, afterEach, beforeEach, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { ToolsPanel } from "./ToolsPanel";
import { api } from "../lib/api";
import type { WsEvent } from "../lib/types";

let onWorkerEvent: ((event: WsEvent) => void) | undefined;
vi.mock("../lib/ws", () => ({
  useWorkerEvents: (callback: (event: WsEvent) => void) => { onWorkerEvent = callback; },
}));
vi.mock("../lib/useJobReconcile", () => ({ useJobReconcile: () => {} }));

beforeEach(() => {
  vi.spyOn(api, "jobs").mockResolvedValue([]);
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  onWorkerEvent = undefined;
});

describe("ToolsPanel stage labels", () => {
  it("glosses every machine stage name with a human description", async () => {
    await act(async () => { render(<ToolsPanel externalBusy={false} refreshJobs={() => {}} />); });
    // S3: pipeline vocabulary (muq, genre-sim, …) never appears unglossed.
    for (const stage of ["scan", "muq", "genre-sim", "artifacts", "verify"]) {
      const el = screen.getByText(stage);
      const title = el.getAttribute("title") || el.closest("label")?.getAttribute("title");
      expect(title, `stage "${stage}" needs a title gloss`).toBeTruthy();
    }
  });
});

describe("ToolsPanel analysis logs", () => {
  it("reopens an active analysis, refreshes its logs, and keeps them after cancellation", async () => {
    vi.useFakeTimers();
    Element.prototype.scrollIntoView = () => {};
    const analysis = {
      job_id: "analysis",
      status: "running" as const,
      stage: "Stage 3/15 - Discogs: running",
      request_params: { stages: [], force: false, dry_run: false },
    };
    vi.mocked(api.jobs).mockResolvedValue([
      { job_id: "playlist", status: "success", stage: "Done", request_params: { mode: "artist" } },
      analysis,
    ]);
    vi.spyOn(api, "job").mockResolvedValue({ ...analysis, status: "cancelled" });
    const jobLogs = vi.spyOn(api, "jobLogs")
      .mockResolvedValueOnce({ logs: ["INFO: Starting Analyze Library"] })
      .mockResolvedValueOnce({ logs: ["INFO: Discogs: 25 releases checked"] })
      .mockResolvedValueOnce({ logs: ["INFO: Analyze Library cancelled"] });

    await act(async () => { render(<ToolsPanel externalBusy={false} refreshJobs={() => {}} />); });

    const logs = within(screen.getByTestId("log-panel"));
    expect(screen.getByText(analysis.stage)).toBeTruthy();
    expect(logs.getByText("INFO: Starting Analyze Library")).toBeTruthy();

    await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
    expect(logs.getByText("INFO: Discogs: 25 releases checked")).toBeTruthy();

    await act(async () => { onWorkerEvent?.({ type: "done", job_id: "analysis" }); });
    expect(logs.getByText("INFO: Analyze Library cancelled")).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(4000); });
    expect(jobLogs.mock.calls).toEqual([["analysis"], ["analysis"], ["analysis"]]);
  });

  it("loads logs as soon as a new analysis is submitted", async () => {
    Element.prototype.scrollIntoView = () => {};
    vi.spyOn(api, "analyzeLibrary").mockResolvedValue({ job_id: "new-run" });
    const jobLogs = vi.spyOn(api, "jobLogs").mockResolvedValue({ logs: ["INFO: Scanning files"] });

    await act(async () => { render(<ToolsPanel externalBusy={false} refreshJobs={() => {}} />); });
    await act(async () => { fireEvent.click(screen.getAllByRole("button", { name: "Run" })[0]); });

    expect(jobLogs).toHaveBeenCalledWith("new-run");
    expect(within(screen.getByTestId("log-panel")).getByText("INFO: Scanning files")).toBeTruthy();
  });
});

describe("ToolsPanel failures are shown", () => {
  it("shows a cancel failure and a failed fetch of the finished job", async () => {
    Element.prototype.scrollIntoView = () => {};
    vi.spyOn(api, "analyzeLibrary").mockResolvedValue({ job_id: "run" });
    vi.spyOn(api, "jobLogs").mockResolvedValue({ logs: [] });
    vi.spyOn(api, "cancelJob").mockRejectedValue(Object.assign(new Error("Server exploded"), { status: 500 }));
    vi.spyOn(api, "job").mockRejectedValue(new Error("HTTP 500"));

    await act(async () => { render(<ToolsPanel externalBusy={false} refreshJobs={() => {}} />); });
    await act(async () => { fireEvent.click(screen.getAllByRole("button", { name: "Run" })[0]); });

    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Cancel" })); });
    expect(screen.getByText("Couldn't cancel: Server exploded")).toBeTruthy();

    await act(async () => { onWorkerEvent?.({ type: "done", job_id: "run" }); });
    expect(screen.getByText("Couldn't load the finished job: HTTP 500")).toBeTruthy();
  });

  it("does not call it an error to cancel a job that had already finished", async () => {
    Element.prototype.scrollIntoView = () => {};
    vi.spyOn(api, "analyzeLibrary").mockResolvedValue({ job_id: "run" });
    vi.spyOn(api, "jobLogs").mockResolvedValue({ logs: [] });
    // The server answers 409 "Job is not running" once the job has ended.
    vi.spyOn(api, "cancelJob").mockRejectedValue(Object.assign(new Error("Job is not running"), { status: 409 }));

    await act(async () => { render(<ToolsPanel externalBusy={false} refreshJobs={() => {}} />); });
    await act(async () => { fireEvent.click(screen.getAllByRole("button", { name: "Run" })[0]); });
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Cancel" })); });

    expect(screen.queryByText(/Couldn't cancel/)).toBeNull();
  });
});
