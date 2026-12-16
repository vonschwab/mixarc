import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../lib/api";
import type { RadioChannel, RadioJob, TrackOut } from "../lib/types";
import { DEFAULT_RADIO_RULES } from "../lib/radioRules";
import { ExportRadioDialog } from "./ExportRadioDialog";

const tracks: TrackOut[] = ["second", "first"].map((id, position) => ({
  rating_key: id, position, artist: id, title: "A Track", album: "A Release", duration_ms: 480_000,
  file_path: `/library/${id}.flac`, genres: [],
}));
const channel: RadioChannel = { id: "bummer", name: "Bummer Camp", rules: DEFAULT_RADIO_RULES };
const genre_tags = ["slowcore", "folk rock", "post-rock", "indie folk", "indie rock", "dream pop"]
  .map((name, index) => ({ name, count: 9 - index }));
const preview = { issues: [], duration_ms: 960_000, render_available: true, upload_available: true, genre_tags };
const rendered: RadioJob = {
  id: "test-radio", status: "ready", title: "Bummer Camp — Episode 002", track_ids: ["second", "first"], unlisted: true,
  position: 2, count: 2, error: null, url: null, duration_ms: 960_000, has_audio: true, upload_available: true,
  has_playlist: true, channel_id: "bummer", channel_name: "Bummer Camp", tags: ["Bummer Camp", "slowcore"],
  cover: "cover.png", genre_tags,
};
const pressed = (name: string | RegExp) => screen.getByRole("button", { name }).getAttribute("aria-pressed");

afterEach(() => {
  cleanup();
  sessionStorage.clear();
  vi.restoreAllMocks();
});

function open(props: Partial<Parameters<typeof ExportRadioDialog>[0]> = {}) {
  render(<ExportRadioDialog open onOpenChange={vi.fn()} defaultName="Bummer Camp — Episode 002" tracks={tracks}
    channel={channel} onExportTidal={vi.fn()} {...props} />);
}

describe("Radio show tags and cover art", () => {
  it("sends the channel tag plus the most common genres, and lets the listener change them", async () => {
    vi.spyOn(api, "previewRadio").mockResolvedValue(preview);
    const start = vi.spyOn(api, "startRadio").mockResolvedValue({ ...rendered, status: "rendering" });
    vi.spyOn(api, "radioJob").mockResolvedValue({ ...rendered, status: "rendering" });
    open();
    // The channel takes one of Mixcloud's five tags; the four most common genres fill the rest.
    expect(await screen.findByText("Mixcloud tags · 5 of 5")).toBeTruthy();
    expect(pressed(/^slowcore/)).toBe("true");
    expect(pressed(/^indie folk/)).toBe("true");
    const extra = screen.getByRole<HTMLButtonElement>("button", { name: /^indie rock/ });
    expect(extra.getAttribute("aria-pressed")).toBe("false");
    expect(extra.disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: /^folk rock/ }));
    expect(extra.disabled).toBe(false);
    fireEvent.click(extra);
    const renderButton = screen.getByRole<HTMLButtonElement>("button", { name: "Render locally" });
    await waitFor(() => expect(renderButton.disabled).toBe(false));
    fireEvent.click(renderButton);
    expect(start).toHaveBeenCalledWith(expect.objectContaining({ tags: ["slowcore", "post-rock", "indie folk", "indie rock"] }));
    expect(start.mock.calls[0][0]).not.toHaveProperty("cover_id");
  });

  it("does not ask for a new rule check when only the tags change", async () => {
    const check = vi.spyOn(api, "previewRadio").mockResolvedValue(preview);
    open();
    fireEvent.click(await screen.findByRole("button", { name: /^slowcore/ }));
    await new Promise((done) => setTimeout(done, 400));
    expect(check).toHaveBeenCalledTimes(1);
  });

  it("stages the chosen cover art and attaches it to the show", async () => {
    vi.spyOn(api, "previewRadio").mockResolvedValue({ ...preview, genre_tags: [] });
    const stage = vi.spyOn(api, "stageRadioCover").mockResolvedValue({ id: "cover-1", format: "png" });
    const start = vi.spyOn(api, "startRadio").mockResolvedValue({ ...rendered, status: "rendering" });
    vi.spyOn(api, "radioJob").mockResolvedValue({ ...rendered, status: "rendering" });
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: () => "blob:cover", revokeObjectURL: vi.fn() }));
    open({ channel: null });
    expect(await screen.findByText(/no genre tags to suggest/)).toBeTruthy();
    const file = new File([new Uint8Array([0x89, 0x50])], "bummer-camp.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Cover art"), { target: { files: [file] } });
    expect(await screen.findByText("bummer-camp.png")).toBeTruthy();
    expect(stage).toHaveBeenCalledWith(file);
    expect(screen.getByRole("img", { name: "Cover art preview" }).getAttribute("src")).toBe("blob:cover");
    const renderButton = screen.getByRole<HTMLButtonElement>("button", { name: "Render locally" });
    await waitFor(() => expect(renderButton.disabled).toBe(false));
    fireEvent.click(renderButton);
    expect(start).toHaveBeenCalledWith(expect.objectContaining({ cover_id: "cover-1", tags: [] }));
  });

  it("refuses an image over Mixcloud's 10 MB limit without sending it", async () => {
    vi.spyOn(api, "previewRadio").mockResolvedValue(preview);
    const stage = vi.spyOn(api, "stageRadioCover");
    open();
    const file = new File(["x"], "huge.png", { type: "image/png" });
    Object.defineProperty(file, "size", { value: 10 * 1024 * 1024 + 1 });
    fireEvent.change(screen.getByLabelText("Cover art"), { target: { files: [file] } });
    expect((await screen.findByRole("alert")).textContent).toBe("Cover art must be 10 MB or smaller.");
    expect(stage).not.toHaveBeenCalled();
  });

  it("lets a rendered show's tags and cover be changed before it is uploaded", async () => {
    sessionStorage.setItem("mixarc-radio-job", rendered.id);
    vi.spyOn(api, "radioJob").mockResolvedValue(rendered);
    const upload = vi.spyOn(api, "uploadRadio").mockResolvedValue({ ...rendered, status: "uploading" });
    open();
    // The saved tags are the starting point, and the saved cover is shown.
    expect(await screen.findByText("Mixcloud tags · 2 of 5")).toBeTruthy();
    expect(pressed(/^slowcore/)).toBe("true");
    expect(pressed(/^folk rock/)).toBe("false");
    expect(screen.getByRole("img", { name: "Cover art preview" }).getAttribute("src"))
      .toBe("/api/export/radio/jobs/test-radio/cover");
    fireEvent.click(screen.getByRole("button", { name: /^dream pop/ }));
    fireEvent.click(screen.getByRole("button", { name: "Remove" }));
    expect(screen.queryByRole("img", { name: "Cover art preview" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Upload to Mixcloud" }));
    expect(upload).toHaveBeenCalledWith("test-radio", { tags: ["slowcore", "dream pop"], remove_cover: true });
  });

  it("shows the tags a published show carries, with nothing left to edit", async () => {
    sessionStorage.setItem("mixarc-radio-job", rendered.id);
    vi.spyOn(api, "radioJob").mockResolvedValue({
      ...rendered, status: "uploaded", url: "https://www.mixcloud.com/example/show/" });
    open();
    expect(await screen.findByText("Mixcloud tags · Bummer Camp, slowcore")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Choose image" })).toBeNull();
  });
});
