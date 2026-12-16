import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, render, screen } from "@testing-library/react";
import { BlacklistPanel } from "./BlacklistPanel";
import { api } from "../lib/api";

const blacklist = {
  artists: [{ scope: "artist" as const, display_name: "Nick Drake", artist: "Nick Drake" }],
  albums: [],
  tracks: [],
  total: 1,
};

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("BlacklistPanel loads its two lists independently", () => {
  it("keeps the blacklist visible when the live-album list fails, and says what failed", async () => {
    vi.spyOn(api, "getBlacklist").mockResolvedValue(blacklist);
    vi.spyOn(api, "liveAlbums").mockRejectedValue(new Error("HTTP 500"));
    await act(async () => { render(<BlacklistPanel />); });
    expect(screen.getByText("Nick Drake")).toBeTruthy();
    expect(screen.getByText("Couldn't load live albums: HTTP 500")).toBeTruthy();
    expect(screen.queryByText(/No albums marked live yet/)).toBeNull();
  });

  it("keeps the live albums visible when the blacklist fails, and says what failed", async () => {
    vi.spyOn(api, "getBlacklist").mockRejectedValue(new Error("HTTP 409"));
    vi.spyOn(api, "liveAlbums").mockResolvedValue({ entries: [{ artist: "Neil Young", album: "Live Rust" }] });
    await act(async () => { render(<BlacklistPanel />); });
    expect(screen.getByText("Couldn't load the blacklist: HTTP 409")).toBeTruthy();
    expect(screen.getByText("Neil Young — Live Rust")).toBeTruthy();
  });

  it("shows both lists and no error when both load", async () => {
    vi.spyOn(api, "getBlacklist").mockResolvedValue(blacklist);
    vi.spyOn(api, "liveAlbums").mockResolvedValue({ entries: [] });
    await act(async () => { render(<BlacklistPanel />); });
    expect(screen.getByText("Nick Drake")).toBeTruthy();
    expect(screen.getByText(/No albums marked live yet/)).toBeTruthy();
    expect(screen.queryByText(/Couldn't load/)).toBeNull();
  });
});
