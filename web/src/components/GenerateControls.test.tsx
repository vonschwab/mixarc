import { describe, it, expect, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup, waitFor, within } from "@testing-library/react";
import { GenerateControls } from "./GenerateControls";
import { api } from "../lib/api";

afterEach(() => { cleanup(); localStorage.clear(); vi.restoreAllMocks(); });

function renderControls(props: Partial<Parameters<typeof GenerateControls>[0]> = {}) {
  return render(
    <GenerateControls
      mode="artist"
      onModeChange={() => {}}
      seedTrackIds={[]}
      seedDisplays={[]}
      onSubmit={() => {}}
      busy={false}
      {...props}
    />,
  );
}

describe("GenerateControls disclosure", () => {
  it("renders a collapsed advanced region with a More controls toggle", () => {
    renderControls();
    const toggle = screen.getByTestId("more-controls");
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    // Collapsed: advanced region carries the container-query hide class.
    expect(screen.getByTestId("advanced-controls").className).toContain("@max-md:hidden");
  });

  it("expands and collapses when the toggle is clicked", () => {
    renderControls();
    const toggle = screen.getByTestId("more-controls");
    fireEvent.click(toggle);
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByTestId("advanced-controls").className).not.toContain("@max-md:hidden");
    fireEvent.click(toggle);
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(screen.getByTestId("advanced-controls").className).toContain("@max-md:hidden");
  });
});

describe("GenerateControls Radio channels", () => {
  it("selects the channel before generation and keeps the Last.fm settings independent", async () => {
    vi.spyOn(api, "radioChannels").mockResolvedValue({ channels: [
      { id: "night-channel", name: "Night Radio" }, { id: "day-channel", name: "Day Radio" },
    ] });
    const onSubmit = vi.fn();
    renderControls({ onSubmit });
    await screen.findByRole("option", { name: "Night Radio" });
    const selector = screen.getByRole("combobox", { name: "Radio channel" });
    const generate = screen.getByTestId("generate-playlist");
    fireEvent.change(screen.getByPlaceholderText("Artist name…"), { target: { value: "Acetone" } });
    fireEvent.change(selector, { target: { value: "night-channel" } });
    fireEvent.click(generate);
    expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ radio_channel_id: "night-channel", recency_enabled: true }));
    fireEvent.change(selector, { target: { value: "day-channel" } });
    fireEvent.click(generate);
    expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ radio_channel_id: "day-channel" }));
    fireEvent.change(selector, { target: { value: "" } });
    fireEvent.click(generate);
    expect(onSubmit.mock.lastCall?.[0]).not.toHaveProperty("radio_channel_id");
  });

  it("opens another channel's archive without changing the channel for generation", async () => {
    vi.spyOn(api, "radioChannels").mockResolvedValue({ channels: [
      { id: "night-channel", name: "Night Radio" }, { id: "day-channel", name: "Day Radio" },
    ] });
    const archive = vi.spyOn(api, "radioArchive").mockResolvedValue({ episodes: [] });
    const onSubmit = vi.fn();
    renderControls({ onSubmit });
    await screen.findByRole("option", { name: "Night Radio" });
    const generationChannel = screen.getByRole("combobox", { name: "Radio channel" });
    fireEvent.change(generationChannel, { target: { value: "night-channel" } });
    fireEvent.click(screen.getByRole("button", { name: "Manage radio archives" }));
    const dialog = within(screen.getByRole("dialog", { name: "Radio archives" }));
    fireEvent.change(dialog.getByRole("combobox", { name: "Channel archive" }), { target: { value: "day-channel" } });
    await waitFor(() => expect(archive).toHaveBeenLastCalledWith("day-channel"));
    await dialog.findByText("This channel’s archive is empty.");
    fireEvent.click(dialog.getByRole("button", { name: "Close" }));
    fireEvent.change(screen.getByPlaceholderText("Artist name…"), { target: { value: "Acetone" } });
    fireEvent.click(screen.getByTestId("generate-playlist"));
    expect(onSubmit).toHaveBeenCalledWith(expect.objectContaining({ radio_channel_id: "night-channel" }));
  });
});

describe("GenerateControls genre mode", () => {
  it("shows genre autocomplete suggestions in genre mode and picking one fills the input with the canonical name", async () => {
    vi.spyOn(api, "genresSearch").mockResolvedValue({
      items: [{ genre_id: "shoegaze", name: "shoegaze" }],
    });
    renderControls({ mode: "genre" });
    const input = screen.getByPlaceholderText("Genre…") as HTMLInputElement;
    fireEvent.change(input, { target: { value: "shoe" } });
    await waitFor(() => expect(api.genresSearch).toHaveBeenCalled());
    const suggestion = await screen.findByText("shoegaze");
    fireEvent.click(suggestion);
    // The picked canonical name is what ultimately feeds GenerateRequestBody.genre —
    // asserting only that the suggestion rendered would pass even if onPick were wired
    // to a no-op.
    expect(input.value).toBe("shoegaze");
  });

  it("hides the artist Style popover in genre mode", () => {
    renderControls({ mode: "genre" });
    expect(screen.queryByText(/style/i)).toBeNull();
  });

  it("defaults to Sonic character and submits an explicit related-genre selection", () => {
    const onSubmit = vi.fn();
    renderControls({ mode: "genre", onSubmit });
    const choice = screen.getByRole("combobox", { name: "Genre selection" }) as HTMLSelectElement;
    expect(choice.value).toBe("character");
    const generate = screen.getByRole("button", { name: /generate/i });
    fireEvent.change(screen.getByPlaceholderText("Genre…"), { target: { value: "slowcore" } });
    fireEvent.click(generate);
    expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ genre_strategy: "character" }));
    fireEvent.change(choice, { target: { value: "related" } });
    fireEvent.click(generate);
    expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ genre_strategy: "related" }));
  });

  it("Enter submits when no genre suggestions are open", async () => {
    vi.spyOn(api, "genresSearch").mockResolvedValue({ items: [] });
    const onSubmit = vi.fn();
    renderControls({ mode: "genre", onSubmit });
    const input = screen.getByPlaceholderText("Genre…");
    fireEvent.change(input, { target: { value: "shoegaze" } });
    await waitFor(() => expect(api.genresSearch).toHaveBeenCalled());
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onSubmit).toHaveBeenCalledTimes(1);
  });

  it("Enter picks the top suggestion instead of submitting when suggestions are open", async () => {
    vi.spyOn(api, "genresSearch").mockResolvedValue({
      items: [{ genre_id: "shoegaze", name: "shoegaze" }],
    });
    const onSubmit = vi.fn();
    renderControls({ mode: "genre", onSubmit });
    const input = screen.getByPlaceholderText("Genre…") as HTMLInputElement;
    fireEvent.change(input, { target: { value: "shoe" } });
    await screen.findByText("shoegaze"); // suggestion dropdown open
    fireEvent.keyDown(input, { key: "Enter" });
    expect(input.value).toBe("shoegaze");
    expect(onSubmit).not.toHaveBeenCalled();
  });
});

describe("GenerateControls New Seeds button", () => {
  it("renders the New Seeds button in artist mode", () => {
    renderControls({ mode: "artist" });
    const button = screen.queryByTitle("Re-roll: same settings, fresh seed tracks.");
    expect(button).not.toBeNull();
    expect(button?.textContent).toContain("↻ New Seeds");
  });

  it("renders the New Seeds button in genre mode", () => {
    renderControls({ mode: "genre" });
    const button = screen.queryByTitle("Re-roll: same settings, fresh seed tracks.");
    expect(button).not.toBeNull();
    expect(button?.textContent).toContain("↻ New Seeds");
  });

  it("does not render the New Seeds button in seeds mode", () => {
    renderControls({ mode: "seeds" });
    const button = screen.queryByTitle("Re-roll: same settings, fresh seed tracks.");
    expect(button).toBeNull();
  });

  it("clicking the New Seeds button in genre mode submits with incremented seed_epoch", () => {
    const onSubmit = vi.fn();
    renderControls({ mode: "genre", onSubmit });

    // First click should submit with epoch 1
    const button = screen.queryByTitle("Re-roll: same settings, fresh seed tracks.");
    expect(button).not.toBeNull();
    fireEvent.click(button!);
    expect(onSubmit).toHaveBeenCalledTimes(1);
    const firstCall = onSubmit.mock.calls[0][0];
    expect(firstCall.seed_epoch).toBe(1);

    // Second click should submit with epoch 2
    fireEvent.click(button!);
    expect(onSubmit).toHaveBeenCalledTimes(2);
    const secondCall = onSubmit.mock.calls[1][0];
    expect(secondCall.seed_epoch).toBe(2);
  });
});

describe("GenerateControls multi-artist blend", () => {
  it("sends the artists list when a second artist chip is added", () => {
    const onSubmit = vi.fn();
    renderControls({ mode: "artist", onSubmit });

    fireEvent.change(screen.getByPlaceholderText("Artist name…"), { target: { value: "Brian Eno" } });
    fireEvent.click(screen.getByRole("button", { name: /add artist/i }));
    fireEvent.change(screen.getByPlaceholderText(/second artist/i), { target: { value: "Harold Budd" } });
    fireEvent.click(screen.getByRole("button", { name: /generate/i }));

    const payload = onSubmit.mock.calls[0][0];
    expect(payload.artist).toBe("Brian Eno");
    expect(payload.artists).toEqual(["Brian Eno", "Harold Budd"]);
  });

  it("omits artists entirely for a single artist (wire payload unchanged)", () => {
    const onSubmit = vi.fn();
    renderControls({ mode: "artist", onSubmit });

    fireEvent.change(screen.getByPlaceholderText("Artist name…"), { target: { value: "Brian Eno" } });
    fireEvent.click(screen.getByRole("button", { name: /generate/i }));

    const payload = onSubmit.mock.calls[0][0];
    // JSON.stringify (api.generate) drops undefined-valued keys, so this
    // matches the pre-feature wire payload byte-for-byte.
    expect(payload.artists).toBeUndefined();
  });

  it("removing an extra artist chip drops it from the artists list", () => {
    const onSubmit = vi.fn();
    renderControls({ mode: "artist", onSubmit });

    fireEvent.change(screen.getByPlaceholderText("Artist name…"), { target: { value: "Brian Eno" } });
    fireEvent.click(screen.getByRole("button", { name: /add artist/i }));
    fireEvent.change(screen.getByPlaceholderText(/second artist/i), { target: { value: "Harold Budd" } });
    fireEvent.click(screen.getByRole("button", { name: /remove artist 2/i }));
    fireEvent.click(screen.getByRole("button", { name: /generate/i }));

    const payload = onSubmit.mock.calls[0][0];
    expect(payload.artists).toBeUndefined();
  });

  it("blank extra-artist chips are stripped before sending", () => {
    const onSubmit = vi.fn();
    renderControls({ mode: "artist", onSubmit });

    fireEvent.change(screen.getByPlaceholderText("Artist name…"), { target: { value: "Brian Eno" } });
    fireEvent.click(screen.getByRole("button", { name: /add artist/i }));
    fireEvent.change(screen.getByPlaceholderText(/second artist/i), { target: { value: "   " } });
    fireEvent.click(screen.getByRole("button", { name: /generate/i }));

    const payload = onSubmit.mock.calls[0][0];
    expect(payload.artists).toBeUndefined();
  });

  it("shows autocomplete suggestions on an artist chip and picking one fills the chip and reaches the payload", async () => {
    // Scoped to a "har" prefix so the primary artist input's own autocomplete
    // (query "Brian Eno", same mocked endpoint) doesn't also surface "Harold
    // Budd" and create an ambiguous duplicate match for screen.findByText.
    vi.spyOn(api, "autocomplete").mockImplementation(async (q: string) => ({
      items: q.toLowerCase().startsWith("har") ? ["Harold Budd"] : [],
      has_more: false,
    }));
    const onSubmit = vi.fn();
    renderControls({ mode: "artist", onSubmit });

    fireEvent.change(screen.getByPlaceholderText("Artist name…"), { target: { value: "Brian Eno" } });
    fireEvent.click(screen.getByRole("button", { name: /add artist/i }));
    const chipInput = screen.getByPlaceholderText(/second artist/i) as HTMLInputElement;
    fireEvent.focus(chipInput);
    fireEvent.change(chipInput, { target: { value: "Har" } });
    await waitFor(() => expect(api.autocomplete).toHaveBeenCalled());

    const suggestion = await screen.findByText("Harold Budd");
    fireEvent.click(suggestion);
    expect(chipInput.value).toBe("Harold Budd");
    // Picking a chip suggestion must not immediately reopen the dropdown.
    expect(screen.queryByText("Harold Budd", { selector: "li" })).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: /generate/i }));
    const payload = onSubmit.mock.calls[0][0];
    expect(payload.artists).toEqual(["Brian Eno", "Harold Budd"]);
  });

  it("refocusing an already-picked chip does not reopen its dropdown or refire the search", async () => {
    // Scoped to a "har" prefix so the primary artist input's own autocomplete
    // can't also surface "Harold Budd" and create an ambiguous duplicate match.
    const autocompleteMock = vi.spyOn(api, "autocomplete").mockImplementation(async (q: string) => ({
      items: q.toLowerCase().startsWith("har") ? ["Harold Budd"] : [],
      has_more: false,
    }));
    renderControls({ mode: "artist" });

    fireEvent.change(screen.getByPlaceholderText("Artist name…"), { target: { value: "Brian Eno" } });
    fireEvent.click(screen.getByRole("button", { name: /add artist/i })); // chip 0 ("Second artist…")
    fireEvent.click(screen.getByRole("button", { name: /add artist/i })); // chip 1 ("Another artist…")
    const chip0 = screen.getByPlaceholderText(/second artist/i) as HTMLInputElement;
    const chip1 = screen.getByPlaceholderText(/another artist/i) as HTMLInputElement;

    // Pick a suggestion into chip 0.
    fireEvent.focus(chip0);
    fireEvent.change(chip0, { target: { value: "Har" } });
    const suggestion = await screen.findByText("Harold Budd");
    fireEvent.click(suggestion);
    expect(chip0.value).toBe("Harold Budd");
    const callsAfterPick = autocompleteMock.mock.calls.length;

    // Focus away to chip 1, then refocus chip 0 without editing it.
    fireEvent.focus(chip1);
    fireEvent.focus(chip0);

    // Give the hook's debounce window a chance to fire if it were going to.
    await new Promise((resolve) => setTimeout(resolve, 250));

    expect(screen.queryByText("Harold Budd", { selector: "li" })).toBeNull();
    expect(autocompleteMock.mock.calls.length).toBe(callsAfterPick);
  });

  it("removing an earlier chip re-targets the active search to the same logical chip, not a stale index", async () => {
    const autocompleteMock = vi.spyOn(api, "autocomplete").mockImplementation(async (q: string) => ({
      items: q ? [`${q} Result`] : [],
      has_more: false,
    }));
    renderControls({ mode: "artist" });

    fireEvent.change(screen.getByPlaceholderText("Artist name…"), { target: { value: "Brian Eno" } });
    fireEvent.click(screen.getByRole("button", { name: /add artist/i })); // chip 0
    fireEvent.click(screen.getByRole("button", { name: /add artist/i })); // chip 1
    const chip0 = screen.getByPlaceholderText(/second artist/i) as HTMLInputElement;
    const chip1 = screen.getByPlaceholderText(/another artist/i) as HTMLInputElement;
    expect(chip0.value).toBe(""); // chip 0 stays untouched — it's what gets removed below

    // Focus chip 1 (index 1) and start typing — it owns the shared search.
    fireEvent.focus(chip1);
    fireEvent.change(chip1, { target: { value: "Budd" } });
    await screen.findByText("Budd Result");

    // Remove chip 0 (index 0). Chip 1's content ("Budd") is now at index 0;
    // a stale `activeChip === 1` would re-read the now-blank index 1 (or an
    // out-of-range index) and silently retarget/drop the search instead of
    // following the surviving chip.
    fireEvent.click(screen.getByRole("button", { name: /remove artist 2/i }));

    // Exactly one chip remains, and it still holds what was typed — the
    // removal did not clear or misdirect the in-progress chip.
    const remainingInputs = screen.getAllByPlaceholderText(/second artist|another artist/i) as HTMLInputElement[];
    expect(remainingInputs).toHaveLength(1);
    expect(remainingInputs[0].value).toBe("Budd");

    // The shared search must still be live for THIS (now re-indexed) chip —
    // not stuck pointing at the removed or an out-of-range index. Typing
    // further and getting a matching result proves it re-targeted correctly
    // rather than silently going stale.
    fireEvent.change(remainingInputs[0], { target: { value: "Buddy" } });
    await screen.findByText("Buddy Result");
    expect(autocompleteMock.mock.calls.some(([q]) => q === "Buddy")).toBe(true);
  });

  it("removing the active chip itself closes its dropdown and clears the active chip", async () => {
    const autocompleteMock = vi.spyOn(api, "autocomplete").mockImplementation(async (q: string) => ({
      items: q ? [`${q} Result`] : [],
      has_more: false,
    }));
    renderControls({ mode: "artist" });

    fireEvent.change(screen.getByPlaceholderText("Artist name…"), { target: { value: "Brian Eno" } });
    fireEvent.click(screen.getByRole("button", { name: /add artist/i })); // chip 0
    fireEvent.click(screen.getByRole("button", { name: /add artist/i })); // chip 1
    const chip0 = screen.getByPlaceholderText(/second artist/i) as HTMLInputElement;

    // Focus chip 0 and open its dropdown — it is the active chip when removed below.
    fireEvent.focus(chip0);
    fireEvent.change(chip0, { target: { value: "Budd" } });
    await screen.findByText("Budd Result");

    // Remove chip 0 — the chip that was active. removeChip's `prev === i` branch
    // must reset the search and null out activeChip, not leave a stale open
    // dropdown pointing at a now-removed (or wrongly re-indexed) chip.
    fireEvent.click(screen.getByRole("button", { name: /remove artist 2/i }));

    expect(screen.queryByText("Budd Result")).toBeNull();
    const remaining = screen.getAllByPlaceholderText(/second artist|another artist/i) as HTMLInputElement[];
    expect(remaining).toHaveLength(1);
    expect(remaining[0].value).toBe(""); // the surviving (former chip 1) was never touched
    expect(autocompleteMock).toHaveBeenCalled();
  });

  it("removing a chip after the active one leaves the active chip's dropdown untouched", async () => {
    vi.spyOn(api, "autocomplete").mockImplementation(async (q: string) => ({
      items: q ? [`${q} Result`] : [],
      has_more: false,
    }));
    renderControls({ mode: "artist" });

    fireEvent.change(screen.getByPlaceholderText("Artist name…"), { target: { value: "Brian Eno" } });
    fireEvent.click(screen.getByRole("button", { name: /add artist/i })); // chip 0
    fireEvent.click(screen.getByRole("button", { name: /add artist/i })); // chip 1
    const chip0 = screen.getByPlaceholderText(/second artist/i) as HTMLInputElement;

    // Focus chip 0 (the EARLIER chip) and open its dropdown.
    fireEvent.focus(chip0);
    fireEvent.change(chip0, { target: { value: "Budd" } });
    await screen.findByText("Budd Result");

    // Remove chip 1 — AFTER the active chip. removeChip's re-targeting
    // (`prev > i ? prev - 1 : prev`) must leave activeChip (0) unchanged since
    // 0 is not greater than the removed index (1); chip 0's own dropdown and
    // in-progress search must be completely unaffected.
    fireEvent.click(screen.getByRole("button", { name: /remove artist 3/i }));

    expect(screen.queryByText("Budd Result")).not.toBeNull();
    expect(chip0.value).toBe("Budd");

    fireEvent.change(chip0, { target: { value: "Buddy" } });
    await screen.findByText("Buddy Result");
  });

  it("clears extra artist chips when leaving artist mode", () => {
    const { rerender } = renderControls({ mode: "artist" });
    fireEvent.click(screen.getByRole("button", { name: /add artist/i }));
    expect(screen.queryByPlaceholderText(/second artist/i)).not.toBeNull();

    rerender(
      <GenerateControls
        mode="genre"
        onModeChange={() => {}}
        seedTrackIds={[]}
        seedDisplays={[]}
        onSubmit={() => {}}
        busy={false}
      />,
    );
    rerender(
      <GenerateControls
        mode="artist"
        onModeChange={() => {}}
        seedTrackIds={[]}
        seedDisplays={[]}
        onSubmit={() => {}}
        busy={false}
      />,
    );

    expect(screen.queryByPlaceholderText(/second artist/i)).toBeNull();
  });
});

describe("GenerateControls seed-mode genre lean", () => {
  const SEEDS = { seedTrackIds: ["t1", "t2", "t3"], seedDisplays: ["A - X", "B - Y", "C - Z"] };

  // The popover closes itself when its trigger has no layout box, which is
  // always the case in jsdom: give elements one so it can open.
  function withLayout() {
    vi.spyOn(HTMLElement.prototype, "getClientRects").mockReturnValue([{}] as unknown as DOMRectList);
  }

  async function openLean() {
    fireEvent.click(await screen.findByRole("button", { name: /genre lean/i }));
    return within(await screen.findByTestId("steering-chips"));
  }

  it("lists the seeds' genres most common first and sends the chosen one", async () => {
    withLayout();
    const seedGenres = vi.spyOn(api, "seedGenres").mockResolvedValue({ genres: [
      { name: "slowcore", count: 3 }, { name: "dream pop", count: 2 }, { name: "post-rock", count: 1 },
    ] });
    const onSubmit = vi.fn();
    renderControls({ mode: "seeds", onSubmit, ...SEEDS });
    const chips = await openLean();
    expect(seedGenres).toHaveBeenCalledWith(["t1", "t2", "t3"]);
    expect(chips.getAllByRole("button").map((b) => b.textContent)).toEqual(["slowcore3", "dream pop2", "post-rock1"]);
    expect(chips.getByRole("button", { name: /slowcore/ }).getAttribute("title")).toBe("3 of 3 seeds");

    fireEvent.click(screen.getByTestId("generate-playlist"));
    expect(onSubmit.mock.lastCall?.[0].steering_tags).toBeUndefined();

    fireEvent.click(chips.getByRole("button", { name: /slowcore/ }));
    expect(chips.getByRole("button", { name: /slowcore/ }).getAttribute("aria-pressed")).toBe("true");
    fireEvent.click(screen.getByTestId("generate-playlist"));
    expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ mode: "seeds", steering_tags: ["slowcore"] }));
  });

  it("drops a chosen genre the new seed set no longer carries", async () => {
    withLayout();
    vi.spyOn(api, "seedGenres").mockImplementation(async (ids) => ({
      genres: ids.includes("t3")
        ? [{ name: "slowcore", count: 2 }, { name: "dream pop", count: 1 }]
        : [{ name: "dream pop", count: 1 }],
    }));
    const onSubmit = vi.fn();
    const view = renderControls({ mode: "seeds", onSubmit, ...SEEDS });
    const chips = await openLean();
    fireEvent.click(chips.getByRole("button", { name: /slowcore/ }));
    fireEvent.click(chips.getByRole("button", { name: /dream pop/ }));

    view.rerender(
      <GenerateControls mode="seeds" onModeChange={() => {}} seedTrackIds={["t1"]} seedDisplays={["A - X"]}
        onSubmit={onSubmit} busy={false} />,
    );
    await waitFor(() => expect(screen.queryByRole("button", { name: /slowcore/ })).toBeNull());
    fireEvent.click(screen.getByTestId("generate-playlist"));
    expect(onSubmit).toHaveBeenLastCalledWith(expect.objectContaining({ steering_tags: ["dream pop"] }));
  });

  it("explains an empty list instead of showing a blank card", async () => {
    withLayout();
    vi.spyOn(api, "seedGenres").mockResolvedValue({ genres: [] });
    renderControls({ mode: "seeds", ...SEEDS });
    fireEvent.click(await screen.findByRole("button", { name: /genre lean/i }));
    expect(await screen.findByText("No published genres for these seeds, so there is nothing to lean toward.")).toBeTruthy();
  });

  it("is not offered in genre mode", () => {
    renderControls({ mode: "genre" });
    expect(screen.queryByRole("button", { name: /genre lean/i })).toBeNull();
  });
});
