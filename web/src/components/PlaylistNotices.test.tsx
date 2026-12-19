import { describe, it, expect, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";
import { vi } from "vitest";
import { PlaylistNotices, noticeCount } from "./PlaylistNotices";
import type { PlaylistOut } from "../lib/types";

afterEach(() => cleanup());

function playlist(over: Partial<PlaylistOut> = {}): PlaylistOut {
  return { job_id: "j1", name: "Mix", track_count: 0, tracks: [], metrics: {}, ...over };
}

const NOISY = playlist({
  warnings: ["x", "y"],
  history_status: { source: "lastfm", complete: false, stale: true },
  relaxations: [{ bridge: "a to b", relaxed: ["min_gap"], severity: "guideline" }],
});

describe("noticeCount", () => {
  it("is 0 with no playlist and no problem", () => {
    expect(noticeCount(null, null)).toBe(0);
  });

  it("counts each applicable notice once: warnings, stale history, relaxations, save problem", () => {
    expect(noticeCount(NOISY, { jobId: "j1", message: "could not save" })).toBe(4);
    expect(noticeCount(NOISY, null)).toBe(3);
  });

  it("does not count a save problem that belongs to another playlist", () => {
    expect(noticeCount(playlist(), { jobId: "other", message: "could not save" })).toBe(0);
  });

  it("is 0 for a clean playlist", () => {
    expect(noticeCount(playlist({ warnings: [], relaxations: [], history_status: null }), null)).toBe(0);
  });
});

describe("noticeCount with a dismissed relaxation notice", () => {
  it("drops by one when the relaxations were dismissed", () => {
    expect(noticeCount(NOISY, null, true)).toBe(2);
    expect(noticeCount(NOISY, null, false)).toBe(3);
  });

  it("does not go negative for a playlist with no relaxations", () => {
    expect(noticeCount(playlist({ warnings: ["x"] }), null, true)).toBe(1);
  });
});

describe("PlaylistNotices relaxation dismissal", () => {
  it("hides the relaxation notice while dismissed and keeps the others", () => {
    render(<PlaylistNotices playlist={NOISY} saveProblem={null} relaxationsDismissed onDismissRelaxations={() => {}} />);
    expect(screen.queryByText(/Relaxed to fit/)).toBeNull();
    expect(screen.getByTestId("degraded-notice")).toBeTruthy();
  });

  it("reports the dismissal to its owner instead of keeping it", () => {
    const onDismiss = vi.fn();
    render(<PlaylistNotices playlist={NOISY} saveProblem={null} onDismissRelaxations={onDismiss} />);
    fireEvent.click(screen.getByLabelText("Dismiss"));
    expect(onDismiss).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/Relaxed to fit/)).toBeTruthy(); // still shown until the owner says so
  });
});

describe("PlaylistNotices", () => {
  it("renders all four notices for a playlist that has them", () => {
    render(<PlaylistNotices playlist={NOISY} saveProblem={{ jobId: "j1", message: "could not save" }} />);
    expect(screen.getByTestId("degraded-notice")).toBeTruthy();
    expect(screen.getByText(/Last\.fm history was incomplete/)).toBeTruthy();
    expect(screen.getByText(/Relaxed to fit/)).toBeTruthy();
    expect(screen.getByTestId("save-problem").textContent).toBe("could not save");
  });

  it("renders nothing for a clean playlist", () => {
    const { container } = render(<PlaylistNotices playlist={playlist()} saveProblem={null} />);
    expect(container.innerHTML).toBe("");
  });

  it("shows no save problem that belongs to another playlist", () => {
    render(<PlaylistNotices playlist={playlist()} saveProblem={{ jobId: "other", message: "no" }} />);
    expect(screen.queryByTestId("save-problem")).toBeNull();
  });
});
