import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { PlayerProvider, usePlayer } from "../contexts/PlayerContext";
import { ReplaceDialog } from "./ReplaceDialog";
import { api } from "../lib/api";
import type { CandidateOut, PlaylistOut } from "../lib/types";

const playlist: PlaylistOut = {
  name: "Mix", track_count: 4, job_id: "job",
  tracks: ([["Crown", null], ["Disarm", 0.47], ["Commercial", 0.44], ["Slap", 0.6]] as const).map(([title, score], position) => ({
    position, title, transition_score: score, rating_key: `k${position}`, artist: `Artist ${position}`,
    artist_key: `a${position}`, album: "", genres: [], file_path: "", duration_ms: 1,
  })),
  metrics: { mean_transition: 0.503, min_transition: 0.44, distinct_artists: 4 },
};
const candidate = (title: string, incoming: number, outgoing: number): CandidateOut => ({
  track_id: title, title, artist: "X", artist_key: title, album: "", genres: [], file_path: "", duration_ms: 1,
  incoming_transition: incoming, outgoing_transition: outgoing, fit_score: (incoming + outgoing) / 2,
});
const onConfirm = vi.fn();

// jsdom has no media playback: record what is played and fire the real events.
let sounding: string | null = null;
let failPlayback = () => {};

/** Stands in for the main player, already playing a playlist track. */
function MainPlayer() {
  const player = usePlayer();
  return (
    <button onClick={() => player.load(playlist.tracks, 3)}>
      main {player.current?.title ?? "empty"} {player.playing ? "playing" : "paused"}
    </button>
  );
}

beforeEach(() => {
  onConfirm.mockReset();
  sounding = null;
  vi.spyOn(HTMLMediaElement.prototype, "play").mockImplementation(async function (this: HTMLMediaElement) {
    sounding = new URL(this.src).pathname;
    failPlayback = () => this.dispatchEvent(new Event("error"));
    this.dispatchEvent(new Event("play"));
  });
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(function (this: HTMLMediaElement) {
    sounding = null; this.dispatchEvent(new Event("pause"));
  });
  vi.spyOn(api, "replaceSuggestions").mockResolvedValue({
    position: 1, candidates: [candidate("Bus", 0.2, 0.83), candidate("Reins", 0.47, 0.46)],
  });
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); });

const trackIds = ["k0", "k1", "k2", "k3"];
const ui = (isOpen: boolean) => (
  <PlayerProvider>
    <MainPlayer />
    <ReplaceDialog open={isOpen} onOpenChange={() => {}} playlist={playlist} jobId="job"
      playlistTrackIds={trackIds} position={1} onConfirm={onConfirm} />
  </PlayerProvider>
);
const open = async () => {
  render(ui(true));
  return screen.findAllByTestId("replace-candidate");
};

it("shows both handoff scores for the current track and every candidate", async () => {
  const rows = await open();
  expect(within(rows[0]).getByTestId("score-in").textContent).toBe("0.20");
  expect(within(rows[0]).getByTestId("score-out").textContent).toBe("0.83");
  const current = screen.getByTestId("replace-current");
  expect(current.textContent).toContain("Disarm");
  expect(within(current).getByTestId("score-in").textContent).toBe("0.47");
  expect(within(current).getByTestId("score-out").textContent).toBe("0.44");
});

it("previews the playlist scores for the selected candidate", async () => {
  await open();
  fireEvent.click(screen.getByRole("button", { name: "Bus" }));
  const preview = screen.getByTestId("replace-preview").textContent;
  expect(preview).toContain("0.50 → 0.54");
  expect(preview).toContain("0.44 → 0.20");
});

it("sorts by the weaker handoff and replaces with the track that was picked", async () => {
  await open();
  fireEvent.click(screen.getByRole("button", { name: "Bus" }));
  fireEvent.click(screen.getByRole("button", { name: "Weaker handoff" }));
  expect(screen.getAllByTestId("replace-candidate")[0].textContent).toContain("Reins");
  fireEvent.click(screen.getByRole("button", { name: "Replace" }));
  expect(onConfirm).toHaveBeenCalledWith(1, expect.objectContaining({ track_id: "Bus" }));
});

it("plays, pauses and switches between candidates without selecting them", async () => {
  await open();
  fireEvent.click(screen.getByRole("button", { name: "Play Bus" }));
  expect(sounding).toBe("/api/audio/Bus");
  expect(screen.getByTestId("preview-bar").textContent).toContain("Bus");
  expect((screen.getByRole("button", { name: "Replace" }) as HTMLButtonElement).disabled).toBe(true);

  fireEvent.click(screen.getByRole("button", { name: "Play Reins" }));
  expect(sounding).toBe("/api/audio/Reins");
  fireEvent.click(within(screen.getAllByTestId("replace-candidate")[1]).getByRole("button", { name: "Pause Reins" }));
  expect(sounding).toBeNull();
});

it("plays the track being replaced, for comparison", async () => {
  await open();
  fireEvent.click(screen.getByRole("button", { name: "Play Disarm" }));
  expect(sounding).toBe("/api/audio/k1");
});

it("pauses the main player but leaves its track loaded, and goes quiet on close", async () => {
  const view = render(ui(false));
  fireEvent.click(screen.getByText(/^main/));
  expect(screen.getByText("main Slap playing")).toBeTruthy();
  view.rerender(ui(true));
  await screen.findAllByTestId("replace-candidate");
  fireEvent.click(screen.getByRole("button", { name: "Play Bus" }));
  expect(screen.getByText("main Slap paused")).toBeTruthy();
  view.rerender(ui(false));
  expect(sounding).toBeNull();
});

it("says so when a candidate's file can't be played", async () => {
  await open();
  fireEvent.click(screen.getByRole("button", { name: "Play Bus" }));
  act(() => failPlayback());
  expect(screen.getByTestId("preview-bar").textContent).toContain("can't be played");
});
