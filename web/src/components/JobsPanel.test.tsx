import { describe, it, expect, afterEach, vi } from "vitest";
import { render, screen, cleanup, fireEvent, within } from "@testing-library/react";
import { JobsPanel } from "./JobsPanel";
import type { JobOut } from "../lib/types";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

const noop = () => {};
const NOW = Date.now() / 1000;
const DAY = 24 * 3600;

function job(id: string, over: Partial<JobOut> & { edited?: boolean; name?: string } = {}): JobOut {
  const { edited, name, ...rest } = over;
  return {
    job_id: id, status: "success", stage: "done", created_at: NOW,
    request_params: { mode: "artist" },
    playlist_summary: { name: name ?? `Mix ${id}`, track_count: 30, metrics: { mean_transition: 0.5 }, edited },
    ...rest,
  };
}

function renderPanel(jobs: JobOut[], over: Partial<Parameters<typeof JobsPanel>[0]> = {}) {
  const props = { jobs, onSelect: vi.fn(), onCancel: vi.fn(), onRerun: vi.fn(), onClear: vi.fn(), onRemove: vi.fn(), ...over };
  render(<JobsPanel {...props} />);
  return props;
}

describe("JobsPanel empty state", () => {
  it("names the action that fills the panel instead of a blank void", () => {
    render(<JobsPanel jobs={[]} onSelect={noop} onCancel={noop} onRerun={noop} onClear={noop} onRemove={noop} />);
    // S2: an empty screen is an invitation to act, not a black void.
    expect(screen.getByText(/No jobs yet/)).toBeTruthy();
  });

  it("says it is loading rather than claiming there is nothing", () => {
    renderPanel([], { loading: true });
    expect(screen.queryByText(/No jobs yet/)).toBeNull();
    expect(screen.getByText(/Loading/)).toBeTruthy();
  });

  it("says when the list could not be loaded", () => {
    renderPanel([], { loadFailed: true });
    expect(screen.getByRole("status").textContent).toMatch(/couldn.t load/i);
  });
});

describe("JobsPanel rows", () => {
  it("marks only edited playlists", () => {
    renderPanel([job("a", { edited: true }), job("b")]);
    const rows = screen.getAllByTestId("job-row");
    expect(within(rows[0]).getByText("edited")).toBeTruthy();
    expect(within(rows[1]).queryByText("edited")).toBeNull();
  });

  it("shows only the time for today and the date for an older job", () => {
    renderPanel([job("today"), job("old", { created_at: NOW - 3 * DAY })]);
    const [today, old] = screen.getAllByTestId("job-row");
    const oldDate = new Date((NOW - 3 * DAY) * 1000).toLocaleDateString([], { month: "short", day: "numeric" });
    expect(old.textContent).toContain(oldDate);
    expect(today.textContent).not.toContain(oldDate);
  });

  it("offers remove for finished jobs but not running ones", () => {
    renderPanel([job("done"), job("run", { status: "running", playlist_summary: null })]);
    const [done, running] = screen.getAllByTestId("job-row");
    expect(within(done).getByTestId("job-remove")).toBeTruthy();
    expect(within(running).queryByTestId("job-remove")).toBeNull();
  });

  it("removes an unedited playlist without asking", () => {
    const confirm = vi.spyOn(window, "confirm");
    const props = renderPanel([job("a")]);
    fireEvent.click(screen.getByTestId("job-remove"));
    expect(confirm).not.toHaveBeenCalled();
    expect(props.onRemove).toHaveBeenCalledWith(expect.objectContaining({ job_id: "a" }));
  });

  it("asks before removing an edited playlist, says what is lost, and honors a no", () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    const props = renderPanel([job("a", { edited: true, name: "Slow mix" })]);
    fireEvent.click(screen.getByTestId("job-remove"));
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(confirm.mock.calls[0][0]).toMatch(/Slow mix/);
    expect(confirm.mock.calls[0][0]).toMatch(/replacements/);
    expect(props.onRemove).not.toHaveBeenCalled();
    confirm.mockReturnValue(true);
    fireEvent.click(screen.getByTestId("job-remove"));
    expect(props.onRemove).toHaveBeenCalledTimes(1);
  });

  it("keeps every row control at least 24px tall on a mouse and 44px on touch", () => {
    renderPanel([job("a")]);
    for (const b of screen.getAllByRole("button")) {
      expect(b.className).toMatch(/min-h-6/);
      expect(b.className).toMatch(/pointer-coarse:min-h-11/);
    }
  });
});

describe("JobsPanel clear", () => {
  it("asks first, says how many rows go and that edited playlists stay", () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    const props = renderPanel([job("a"), job("b"), job("c", { edited: true }), job("r", { status: "running", playlist_summary: null })]);
    fireEvent.click(screen.getByTestId("jobs-clear"));
    const text = String(confirm.mock.calls[0][0]);
    expect(text).toMatch(/\b2\b/);
    expect(text).toMatch(/1 edited playlist/);
    expect(text).toMatch(/kept/);
    expect(props.onClear).not.toHaveBeenCalled();
  });

  it("clears once the owner agrees", () => {
    vi.spyOn(window, "confirm").mockReturnValue(true);
    const props = renderPanel([job("a")]);
    fireEvent.click(screen.getByTestId("jobs-clear"));
    expect(props.onClear).toHaveBeenCalledTimes(1);
  });

  it("is not offered when every finished playlist is edited", () => {
    renderPanel([job("a", { edited: true })]);
    expect(screen.queryByTestId("jobs-clear")).toBeNull();
  });
});
