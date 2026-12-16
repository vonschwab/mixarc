import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../lib/api";
import type { RadioEpisode, RadioProgramming, RadioRules, TrackOut } from "../lib/types";
import { ExportRadioDialog } from "./ExportRadioDialog";
import { DEFAULT_RADIO_RULES, programmingLines } from "../lib/radioRules";
import { RadioChannelControl } from "./RadioChannelControl";
import { RadioProgrammingSummary } from "./RadioProgrammingSummary";

const episode = { id: "ep1", number: 1, title: "Episode 001", aired_on: "2026-12-07" };
const plan: RadioProgramming = {
  channel_id: "bummer", channel_name: "Bummer Camp", episode_number: 2, rules: DEFAULT_RADIO_RULES,
  rotation_episodes: [episode], artists_excluded: 26, rotation_tracks_excluded: 310, cooldown_tracks_excluded: 25,
  tracks_excluded: 312, seed_conflicts: [],
};
const conflict = {
  kind: "artist_rotation" as const, track_id: "edm-2", artist: "Early Day Miners", title: "Into Pines", episode,
  overridden: true, message: "Seed Early Day Miners – Into Pines: artist was featured in “Episode 001”",
};

afterEach(() => {
  cleanup();
  sessionStorage.clear();
  vi.restoreAllMocks();
});

describe("Radio programming readout", () => {
  it("states each rule on its own, with freshness reported separately", () => {
    expect(programmingLines(plan, false)).toEqual([
      "Artist rotation: previous 1 episode · 26 artists excluded",
      "Track cooldown: 90 days · 25 tracks excluded",
      "Personal freshness: off",
    ]);
    const off: RadioRules = { ...DEFAULT_RADIO_RULES, artist_rotation_enabled: false, track_cooldown_enabled: false };
    expect(programmingLines({ ...plan, rules: off }, true)).toEqual([
      "Artist rotation: off", "Track cooldown: off", "Personal freshness: on",
    ]);
  });

  it("shows the next episode and names a conflicting seed before generation", async () => {
    const read = vi.spyOn(api, "radioProgramming").mockResolvedValue({ ...plan, seed_conflicts: [conflict] });
    render(<RadioProgrammingSummary channel="bummer" seedTrackIds={["edm-2"]} artists={[]} freshnessEnabled={false} />);
    expect(await screen.findByText("Bummer Camp — Episode 002")).toBeTruthy();
    expect(read).toHaveBeenCalledWith("bummer", { seed_track_ids: ["edm-2"], artists: [] }, expect.anything());
    expect(screen.getByText("Personal freshness: off")).toBeTruthy();
    expect(screen.getByRole("status").textContent).toContain("Into Pines");
    expect(screen.getByRole("status").textContent).toContain("other tracks by this artist stay excluded");
  });

  it("renders nothing without a channel and never asks the server", () => {
    const read = vi.spyOn(api, "radioProgramming");
    const { container } = render(<RadioProgrammingSummary channel="" seedTrackIds={[]} artists={[]} freshnessEnabled />);
    expect(container.innerHTML).toBe("");
    expect(read).not.toHaveBeenCalled();
  });
});

describe("Radio channel rules and history", () => {
  const aired: RadioEpisode = {
    id: "ep1", title: "First show", aired_on: "2026-12-07", status: "aired", track_count: 25, url: null, number: 1,
  };

  async function openArchives(onHistoryChange = vi.fn()) {
    vi.spyOn(api, "radioChannels").mockResolvedValue({ channels: [{ id: "bummer", name: "Bummer Camp", rules: DEFAULT_RADIO_RULES }] });
    vi.spyOn(api, "radioArchive").mockResolvedValue({ episodes: [aired] });
    render(<RadioChannelControl value="bummer" onChange={vi.fn()} selectClass="" onHistoryChange={onHistoryChange} />);
    await screen.findByRole("option", { name: "Bummer Camp" });
    fireEvent.click(screen.getByRole("button", { name: "Manage radio archives" }));
    await screen.findByText("Episode 001 · First show");
    return onHistoryChange;
  }

  it("saves the channel's rules and tells the generator view to re-read them", async () => {
    const save = vi.spyOn(api, "saveRadioRules").mockImplementation(async (_channel, rules) => rules);
    const onHistoryChange = await openArchives();
    const saveButton = screen.getByRole<HTMLButtonElement>("button", { name: "Save rules" });
    expect(saveButton.disabled).toBe(true);
    expect(screen.getByRole<HTMLInputElement>("spinbutton", { name: "Track cooldown in days" }).value).toBe("90");
    fireEvent.change(screen.getByRole("spinbutton", { name: "Artist cooldown in episodes" }), { target: { value: "2" } });
    fireEvent.click(screen.getByRole("checkbox", { name: "Allow explicit seed overrides (with a warning)" }));
    expect(saveButton.disabled).toBe(false);
    fireEvent.click(saveButton);
    await waitFor(() => expect(save).toHaveBeenCalledWith("bummer", {
      ...DEFAULT_RADIO_RULES, artist_cooldown_episodes: 2, allow_seed_overrides: false,
    }));
    await waitFor(() => expect(onHistoryChange).toHaveBeenCalled());
    await waitFor(() => expect(saveButton.disabled).toBe(true));
  });

  it("removes a finalized episode only after a second, explicit confirmation", async () => {
    const remove = vi.spyOn(api, "removeRadioEpisode").mockResolvedValue({ ok: true });
    const onHistoryChange = await openArchives();
    fireEvent.click(screen.getByRole("button", { name: "Remove from history" }));
    expect(remove).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Confirm: remove from history" }));
    await waitFor(() => expect(remove).toHaveBeenCalledWith("bummer", "ep1"));
    await waitFor(() => expect(onHistoryChange).toHaveBeenCalled());
  });

  it("shows the tracklist that aired, with seeds and overrides marked", async () => {
    vi.spyOn(api, "radioEpisode").mockResolvedValue({
      ...episode, tracks: [
        { position: 0, track_id: "a", artist: "Shy Boys", title: "Disconnect", album: "", duration_ms: 1, seed: true, overrides: ["artist_rotation"] },
        { position: 1, track_id: "b", artist: "C-Clamp", title: "Meridian", album: "", duration_ms: 1, seed: false, overrides: [] },
      ],
    });
    await openArchives();
    fireEvent.click(screen.getByRole("button", { name: "Tracklist" }));
    expect(await screen.findByText("Shy Boys – Disconnect · seed · override")).toBeTruthy();
    expect(screen.getByText("C-Clamp – Meridian")).toBeTruthy();
  });
});

describe("Radio export with programming rules", () => {
  const tracks: TrackOut[] = ["edm-2", "cc-1"].map((id, position) => ({
    rating_key: id, position, artist: id, title: "A Track", album: "A Release", duration_ms: 480_000,
    file_path: `/library/${id}.flac`, genres: [],
  }));
  const channel = { id: "bummer", name: "Bummer Camp" };
  const blocked = {
    issues: ["Track 2 (cc-1 – A Track): this artist was featured in “Episode 001”."], notices: [], can_override: true,
    conflicts: [{ kind: "artist_rotation" as const, track_id: "cc-1", position: 2, overridden: false, message: "…" }],
    duration_ms: 960_000, render_available: true, upload_available: false, episode_number: 2,
  };

  it("sends the playlist's seeds and seed overrides, and lets an edit be kept explicitly", async () => {
    const preview = vi.spyOn(api, "previewRadio").mockImplementation(async (body) => (
      body.override_track_ids?.includes("cc-1")
        ? { ...blocked, issues: [], notices: ["Track 2 kept as an explicit override."], conflicts: [] }
        : blocked
    ));
    render(<ExportRadioDialog open onOpenChange={vi.fn()} defaultName="Episode 002" tracks={tracks} channel={channel}
      programming={{ ...plan, seed_conflicts: [conflict], seed_track_ids: ["edm-2", "replaced-seed"] }} onExportTidal={vi.fn()} />);
    const renderButton = screen.getByRole<HTMLButtonElement>("button", { name: "Render locally" });
    const keep = await screen.findByRole("button", { name: "Keep this track anyway (recorded as an override)" });
    // The seed that was swapped out of the playlist is no longer sent as a seed.
    expect(preview).toHaveBeenLastCalledWith(
      expect.objectContaining({ seed_track_ids: ["edm-2"], override_track_ids: ["edm-2"] }), expect.anything());
    expect(renderButton.disabled).toBe(true);
    expect(screen.getByText(/Episode 002$/)).toBeTruthy();
    fireEvent.click(keep);
    expect(await screen.findByText("Track 2 kept as an explicit override.")).toBeTruthy();
    expect(preview).toHaveBeenLastCalledWith(
      expect.objectContaining({ override_track_ids: ["edm-2", "cc-1"] }), expect.anything());
    await waitFor(() => expect(renderButton.disabled).toBe(false));
  });

  it("offers no override when the channel forbids them", async () => {
    vi.spyOn(api, "previewRadio").mockResolvedValue({ ...blocked, can_override: false });
    render(<ExportRadioDialog open onOpenChange={vi.fn()} defaultName="Episode 002" tracks={tracks} channel={channel}
      onExportTidal={vi.fn()} />);
    expect(await screen.findByText(/this artist was featured/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /anyway/ })).toBeNull();
  });
});
