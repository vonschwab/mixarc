import { useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { useInfiniteSearch } from "../lib/useInfiniteSearch";
import { useLocalStorage } from "../lib/useLocalStorage";
import type { FlowDial, GenerateRequestBody, Mode, PaceDial, RangeDial, SeedPositions } from "../lib/types";
import { sanitizeSeedLocks } from "../lib/seedLocks";
import { migrateStyleSettings, ONE_EACH_KEY } from "../lib/oneEach";
import { StylePopover } from "./StylePopover";
import { GenreAutocomplete } from "./GenreAutocomplete";
import { RadioChannelControl } from "./RadioChannelControl";
import { RadioProgrammingSummary } from "./RadioProgrammingSummary";
import { btnCompact, btnPrimary, toolbarLabel } from "../lib/ui";
import { sameRequest, summarizeFolded } from "../lib/settingsSummary";

// ── Constants ────────────────────────────────────────────────────────────────

const ONE_EACH_TIP =
  "At most one track per artist across the whole playlist. Your seed artists count toward that, so they are never repeated in the bridges (seeds you pick yourself are always kept).";

// ── Shared style helpers ──────────────────────────────────────────────────────

const SEL = "bg-well border border-border rounded text-xs text-muted py-[3px] px-1.5 cursor-pointer disabled:opacity-30 disabled:cursor-default";

function Lbl({ title, children }: { title?: string; children: React.ReactNode }) {
  return (
    <span title={title} className={toolbarLabel}>
      {children}
    </span>
  );
}

// A bordered cell within a toolbar row
function Cell({ children, grow, className = "" }: {
  children: React.ReactNode;
  grow?: boolean;
  className?: string;
}) {
  return (
    <div className={[
      "flex items-center gap-[6px] px-3 py-[6px]",
      "border-r border-hairline last:border-r-0",
      grow ? "flex-1 min-w-0" : "",
      className,
    ].join(" ")}>
      {children}
    </div>
  );
}

function Segmented({ value, options, onChange, offDefault }: {
  value: string; options: { v: string; label: string; tip: string }[];
  onChange: (v: string) => void; offDefault: boolean;
}) {
  return (
    <div className="flex rounded border border-border overflow-hidden">
      {options.map((o) => (
        <button key={o.v} type="button" title={o.tip} onClick={() => onChange(o.v)}
          className={[
            "text-xs px-2 py-[3px] whitespace-nowrap",
            o.v === value ? "bg-border text-text" : "bg-well text-faint hover:text-muted",
          ].join(" ")}>
          {o.label}{o.v === value && offDefault ? " •" : ""}
        </button>
      ))}
    </div>
  );
}

// ── Component ─────────────────────────────────────────────────────────────────

export function GenerateControls({
  mode,
  onModeChange,
  seedTrackIds,
  seedDisplays,
  seedPositions,
  onSubmit,
  busy,
  mobile = false,
  fold,
  playlistRequest,
  children,
}: {
  mode: Mode;
  onModeChange: (m: Mode) => void;
  seedTrackIds: string[];
  // Display strings ("Title - Artist") parallel to seedTrackIds. The backend
  // requires seed_tracks (the fuzzy-match fallback) alongside seed_track_ids
  // (the exact-match optimization); sending IDs alone fails generation.
  seedDisplays: string[];
  // Seeds locked to open (0) or close (-1) the playlist, keyed by track id.
  seedPositions?: SeedPositions;
  onSubmit: (body: GenerateRequestBody) => void;
  busy: boolean;
  mobile?: boolean;
  // Desktop only: lets the optional rows fold away behind a one-line reminder. The rows stay
  // mounted while folded, so nothing typed in them is lost.
  fold?: { folded: boolean; onToggle: () => void };
  // The request that made the playlist on screen (null = not known). When the controls no
  // longer match it, a "Changed since this playlist" tag shows beside Generate.
  playlistRequest?: Record<string, unknown> | null;
  children?: React.ReactNode;
}) {
  const [seed, setSeed] = useLocalStorage("pg_seed_text", "");
  const [genreStrategy, setGenreStrategy] = useLocalStorage<"character" | "related">("pg_genre_strategy", "character");
  const [tracks, setTracks] = useLocalStorage("pg_tracks", 30);
  const [radioChannel, setRadioChannel] = useLocalStorage("pg_radio_channel", "");
  // Bumped when the Archives dialog changes a channel's rules or history, so the
  // programming readout below re-reads them.
  const [radioRevision, setRadioRevision] = useState(0);
  // The selected channel's name, reported by the channel control once its list has loaded.
  const [radioChannelName, setRadioChannelName] = useState<string | null>(null);
  const DIAL_DEFAULTS = { range: "open", flow: "normal", pace: "natural" } as const;
  // Forward-migrate dial values saved before the 2026-07-06 Flow/Pace rename so a
  // stale localStorage entry can't silently no-op or leave a detent un-highlighted.
  const DIAL_ALIASES: Record<string, string> = {
    drift: "smooth", balanced: "normal", journey: "normal", steady: "locked_in",
  };
  const [dialsRaw, setDials] = useLocalStorage<Record<string, string>>("pg_dials", { ...DIAL_DEFAULTS });
  const mig = (v: string | undefined, def: string) => (v ? DIAL_ALIASES[v] ?? v : def);
  const dials = {
    range: mig(dialsRaw.range, DIAL_DEFAULTS.range),
    flow: mig(dialsRaw.flow, DIAL_DEFAULTS.flow),
    pace: mig(dialsRaw.pace, DIAL_DEFAULTS.pace),
  };
  const dialsOffDefault =
    dials.range !== DIAL_DEFAULTS.range || dials.flow !== DIAL_DEFAULTS.flow || dials.pace !== DIAL_DEFAULTS.pace;

  // Row 3 — freshness + spacing
  const [recencyEnabled, setRecencyEnabled] = useLocalStorage("pg_recency_enabled", true);
  const [recencyDays, setRecencyDays] = useLocalStorage("pg_recency_days", 14);
  const [recencyPlays, setRecencyPlays] = useLocalStorage("pg_recency_plays", 1);
  const [excludeRecentSeeds, setExcludeRecentSeeds] = useLocalStorage("pg_exclude_recent_seeds", false);
  const [instrumental, setInstrumental] = useLocalStorage("pg_instrumental", false);
  const [excludeLive, setExcludeLive] = useLocalStorage("pg_exclude_live", true);
  const [artistSpacing, setArtistSpacing] = useLocalStorage("pg_artist_spacing", "normal");
  const [initialOneEach] = useState(migrateStyleSettings);
  const [oneEach, setOneEach] = useLocalStorage(ONE_EACH_KEY, initialOneEach);

  // Multi-artist blend: `seed` is artist #1; these are chips for artist #2..N.
  // Kept separate from the tag-chip reset effect below (which is keyed on
  // [seed, mode] and fires on every keystroke) — resetting extras on every
  // seed edit would erase what the user just typed into a chip.
  const [extraArtists, setExtraArtists] = useLocalStorage<string[]>("pg_extra_artists", []);

  // Artist-mode settings
  const [artistPresence, setArtistPresence] = useLocalStorage("pg_artist_presence", "medium");
  const [includeCollabs, setIncludeCollabs] = useLocalStorage("pg_include_collabs", false);
  const [popularSeedsMode, setPopularSeedsMode] = useLocalStorage<"off" | "on" | "fire">("pg_popular_seeds_mode", "off");
  const [popularityMode, setPopularityMode] = useLocalStorage<"off" | "on" | "oops">("pg_popularity_mode", "off");
  const [seedEpoch, setSeedEpoch] = useState(0);

  // On a narrow *container* (<@md = 448px) matching and filters collapse
  // behind this toggle. At >=448px they are always shown regardless of state.
  const [showMore, setShowMore] = useState(false);

  // Autocomplete (artist mode) — bounded-page infinite scroll
  const artistSearch = useInfiniteSearch<string>({ fetchPage: api.autocomplete, pageSize: 30 });
  // Initialize from the persisted seed so a remount (e.g. mobile tab switch
  // unmounting this component) treats the stored name as already-selected and
  // does NOT reopen the autocomplete dropdown.
  const selectedRef = useRef<string | null>(seed);
  const dropdownRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLUListElement>(null);

  // Extra-artist chip autocomplete — ONE shared hook instance across all chips
  // (React hooks can't be called in a loop). Driven by whichever chip is
  // currently focused (`activeChip`); `chipSelectedByIndex` mirrors `selectedRef`
  // above so picking a suggestion doesn't immediately reopen the dropdown.
  // Deliberately a separate instance from `artistSearch` — that one's query is
  // bound to `seed` by an effect below, and sharing would make the two fight
  // over one query state.
  //
  // The "last picked" guard is keyed PER CHIP INDEX (not a single scalar like
  // `selectedRef`): refocusing an already-filled chip must not reopen its
  // dropdown, but focusing a *different* chip must not clear the first chip's
  // guard either — a shared scalar conflates the two chips. Re-keyed on chip
  // removal (see removeChip) so indices stay aligned as later chips shift down.
  const chipSearch = useInfiniteSearch<string>({ fetchPage: api.autocomplete, pageSize: 30 });
  const [activeChip, setActiveChip] = useState<number | null>(null);
  const chipSelectedByIndex = useRef<Record<number, string | null>>({});
  const chipDropdownRefs = useRef<Record<number, HTMLElement | null>>({});

  // Tag steering (artist mode): the artist's published genres as selectable chips.
  const [artistTags, setArtistTags] = useState<
    { name: string; release_count: number; confidence: number }[]
  >([]);
  const [steeringTags, setSteeringTags] = useState<string[]>([]);
  const [tagsFetched, setTagsFetched] = useState(false);
  // Bump to force a genre (re)fetch even when `seed` is unchanged — e.g. clicking the
  // autocomplete item whose full name you already typed (so setSeed is a no-op and the
  // fetch effect would never re-run), or opening the Style popover to refresh.
  const [tagEpoch, setTagEpoch] = useState(0);

  // Tag steering (seed mode): the genres of the staged seeds, most common first.
  const [seedTags, setSeedTags] = useState<{ name: string; count: number }[]>([]);
  const [seedTagsFetched, setSeedTagsFetched] = useState(false);
  const seedKey = seedTrackIds.join(",");

  // Reset the chips whenever the artist / mode changes.
  useEffect(() => {
    setSteeringTags([]);
    setArtistTags([]);
    setTagsFetched(false);
  }, [seed, mode]);

  // Reset extra-artist chips when leaving artist mode entirely — kept on a
  // separate [mode]-only effect (see declaration above) so typing in `seed`
  // never clears them.
  useEffect(() => {
    if (mode !== "artist") {
      setExtraArtists([]);
      chipSearch.reset();
      setActiveChip(null);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode]);

  // Fetch the confirmed artist's published genres. Re-runs on selection AND on tagEpoch
  // bumps (re-selecting the same name, or Style opened). Always resolves `tagsFetched` so
  // a transient fetch error can't leave the chips stuck on "Loading…".
  useEffect(() => {
    if (mode !== "artist" || !seed.trim() || seed !== selectedRef.current) return;
    let cancelled = false;
    setTagsFetched(false);
    api.artistGenres(seed)
      .then((r) => { if (!cancelled) { setArtistTags(r.genres ?? []); setTagsFetched(true); } })
      .catch(() => { if (!cancelled) setTagsFetched(true); });
    return () => { cancelled = true; };
  }, [seed, mode, tagEpoch]);

  // Fetch the staged seeds' genres when the seed set changes (not per keystroke).
  // A genre the new seed set no longer carries is dropped from the selection, so
  // a lean never outlives the seeds it was chosen from. A failed fetch keeps the
  // current chips and selection: it says nothing about the seeds.
  useEffect(() => {
    if (mode !== "seeds") return;
    if (!seedKey) { setSeedTags([]); setSeedTagsFetched(true); setSteeringTags([]); return; }
    let cancelled = false;
    api.seedGenres(seedKey.split(","))
      .then((r) => {
        if (cancelled) return;
        const genres = r.genres ?? [];
        setSeedTags(genres);
        setSeedTagsFetched(true);
        const names = new Set(genres.map((g) => g.name));
        setSteeringTags((prev) => (prev.every((t) => names.has(t)) ? prev : prev.filter((t) => names.has(t))));
      })
      .catch(() => { if (!cancelled) setSeedTagsFetched(true); });
    return () => { cancelled = true; };
  }, [seedKey, mode, tagEpoch]);

  function toggleSteeringTag(name: string) {
    setSteeringTags((prev) =>
      prev.includes(name) ? prev.filter((t) => t !== name)
        : prev.length >= 3 ? prev
        : [...prev, name],
    );
  }

  // Close autocomplete on outside click
  useEffect(() => {
    function onOutside(e: MouseEvent) {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target as Node)) {
        artistSearch.reset();
      }
    }
    document.addEventListener("mousedown", onOutside);
    return () => document.removeEventListener("mousedown", onOutside);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Drive the artist autocomplete from the seed input. Skip one cycle after a
  // selection so picking a name doesn't immediately re-open the dropdown.
  useEffect(() => {
    if (mode !== "artist") { artistSearch.reset(); selectedRef.current = null; return; }
    if (seed === selectedRef.current) return; // just selected this name — don't reopen the dropdown
    artistSearch.setQuery(seed);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seed, mode]);

  // Close the chip autocomplete on outside click — mirrors the seed-input
  // effect above, scoped to whichever chip's wrapper is currently active.
  useEffect(() => {
    function onOutside(e: MouseEvent) {
      if (activeChip === null) return;
      const wrapper = chipDropdownRefs.current[activeChip];
      if (wrapper && !wrapper.contains(e.target as Node)) {
        chipSearch.reset();
        setActiveChip(null);
      }
    }
    document.addEventListener("mousedown", onOutside);
    return () => document.removeEventListener("mousedown", onOutside);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeChip]);

  // Drive the shared chip autocomplete from whichever chip is active. Skip
  // one cycle after a selection (chipSelectedByIndex, keyed by THIS chip's
  // index) so picking a name doesn't immediately re-open the dropdown for
  // that chip — and so refocusing a *different* already-filled chip doesn't
  // spuriously reopen it either.
  useEffect(() => {
    if (activeChip === null) { chipSearch.reset(); return; }
    const val = extraArtists[activeChip] ?? "";
    if (val === (chipSelectedByIndex.current[activeChip] ?? null)) return; // just selected this name — don't reopen the dropdown
    chipSearch.setQuery(val);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeChip, extraArtists]);

  // Remove chip `i`, keeping `activeChip`, the per-chip "last picked" guard,
  // and the search itself aligned with the re-indexed array (every chip after
  // `i` shifts down by one). Without this, removing an earlier chip while a
  // later one is focused silently retargets the live search at the wrong chip.
  function removeChip(i: number) {
    setExtraArtists(extraArtists.filter((_, j) => j !== i));
    const reindexed: Record<number, string | null> = {};
    Object.entries(chipSelectedByIndex.current).forEach(([kStr, v]) => {
      const k = Number(kStr);
      if (k === i) return;
      reindexed[k < i ? k : k - 1] = v;
    });
    chipSelectedByIndex.current = reindexed;
    setActiveChip((prev) => {
      if (prev === null) return null;
      if (prev === i) { chipSearch.reset(); return null; } // the active chip itself was removed
      return prev > i ? prev - 1 : prev;
    });
  }

  // Shared visual style for the artist-name input and the genre autocomplete input.
  const inputClassName = "w-full min-w-0 bg-well border border-border rounded text-xs text-text px-2.5 py-[3px] pointer-coarse:min-h-9";

  function buildBody(epoch: number): GenerateRequestBody {
    // Only non-blank extra chips count, and only in artist mode. Kept empty
    // (=> `artists` omitted below, and JSON.stringify drops undefined keys)
    // for the plain single-artist case so that request is byte-identical to
    // before this feature existed.
    const cleanedExtras = mode === "artist" ? extraArtists.map((a) => a.trim()).filter(Boolean) : [];
    // Only locks of staged seeds are sent, and only in seeds mode; the field is
    // left out entirely when nothing is locked.
    const seedLocks = mode === "seeds" ? sanitizeSeedLocks(seedPositions, seedTrackIds) : {};
    return {
      mode,
      tracks,
      ...(radioChannel ? { radio_channel_id: radioChannel } : {}),
      artist: mode === "artist" ? seed : undefined,
      artists: cleanedExtras.length > 0 ? [seed.trim(), ...cleanedExtras] : undefined,
      genre: mode === "genre" ? seed : undefined,
      genre_strategy: mode === "genre" ? (genreStrategy === "related" ? "related" : "character") : undefined,
      seed_tracks: mode === "seeds" ? seedDisplays : undefined,
      seed_track_ids: mode === "seeds" ? seedTrackIds : undefined,
      ...(Object.keys(seedLocks).length > 0 ? { seed_positions: seedLocks } : {}),
      range_dial: dials.range as RangeDial,
      flow_dial: dials.flow as FlowDial,
      pace_dial: dials.pace as PaceDial,
      recency_enabled: recencyEnabled,
      recency_days: recencyDays,
      recency_plays_threshold: recencyPlays,
      exclude_seed_tracks_from_recency: excludeRecentSeeds,
      instrumental: instrumental,
      exclude_live: excludeLive,
      artist_spacing: artistSpacing,
      artist_diversity_mode: oneEach ? "one_per_artist" : "weighted",
      artist_presence: artistPresence,
      include_collaborations: includeCollabs,
      popular_seeds_mode: popularityMode === "oops" ? "fire" : popularSeedsMode,
      popularity_mode: popularityMode,
      seed_epoch: epoch,
      steering_tags: (mode === "artist" || mode === "seeds") && steeringTags.length ? steeringTags : undefined,
    };
  }

  function submit(epoch: number = seedEpoch) {
    onSubmit(buildBody(epoch));
  }

  const changedSincePlaylist = playlistRequest != null && !sameRequest(buildBody(seedEpoch), playlistRequest);
  const folded = fold?.folded === true;
  // Only the rows that exist in this mode: the Artist-options row is Artist mode's alone.
  const settingsRows = ["settings-row-radio", ...(mode === "artist" ? ["settings-row-artist"] : []), "settings-row-freshness"].join(" ");

  const generate = (
    <button
      type="button"
      data-testid="generate-playlist"
      onClick={() => submit()}
      disabled={busy || (mobile && mode === "seeds" && seedTrackIds.length === 0)}
      className={`${btnPrimary} font-bold whitespace-nowrap ${mobile ? "min-h-11 w-full text-sm" : ""}`}
    >
      {busy ? "Generating…" : "▸ Generate"}
    </button>
  );

  const options = (
    <div className="@container border-b border-border">

      {/* Mode and seed stay together as the actions wrap. */}
      <div className="flex flex-wrap items-start bg-panel border-b border-hairline">
        <div className="flex min-w-0 flex-[1_1_17rem] items-start">

          {fold && (
            <Cell className="pr-0">
              <button
                type="button"
                data-testid="fold-settings"
                aria-expanded={!folded}
                aria-controls={settingsRows}
                onClick={fold.onToggle}
                className={`${btnCompact} min-h-6`}
                title={folded ? "Show all the settings" : "Fold the settings to a reminder line"}
              >
                Settings {folded ? "▸" : "▾"}
              </button>
            </Cell>
          )}

          {/* Mode selector */}
          <Cell className="pr-2">
            <select
              aria-label="Generation mode"
              value={mode}
              onChange={(e) => { onModeChange(e.target.value as Mode); setSeed(""); artistSearch.reset(); }}
              className={`${SEL} pointer-coarse:min-h-9`}
              title="Generation mode"
            >
              <option value="artist">ARTIST</option>
              <option value="seeds">SEEDS</option>
              <option value="genre">GENRE</option>
              <option value="history">HISTORY</option>
            </select>
          </Cell>

          {/* Text input: artist mode — free-text with its own name autocomplete */}
          {mode === "artist" && (
            <Cell grow className="pl-2">
              <div className="flex flex-col gap-1.5 w-full">
                <div ref={dropdownRef} className="relative w-full">
                  <input
                    aria-label="Artist name"
                    data-testid="seed-input"
                    value={seed}
                    onChange={(e) => { selectedRef.current = null; setSeed(e.target.value); }}
                    onKeyDown={(e) => e.key === "Enter" && submit()}
                    placeholder="Artist name…"
                    className={inputClassName}
                  />
                  {artistSearch.items.length > 0 && (
                    <ul
                      ref={listRef}
                      onScroll={() => {
                        const el = listRef.current;
                        if (el && el.scrollHeight - el.scrollTop - el.clientHeight < 48) artistSearch.loadMore();
                      }}
                      className="absolute z-10 mt-1 w-full bg-panel border border-border rounded shadow-xl max-h-48 overflow-auto"
                    >
                      {artistSearch.items.map((s) => (
                        <li
                          key={s}
                          onClick={() => { selectedRef.current = s; setSeed(s); artistSearch.reset(); setTagEpoch((e) => e + 1); }}
                          className="px-2.5 py-1.5 text-xs text-text hover:bg-rowsel cursor-pointer"
                        >
                          {s}
                        </li>
                      ))}
                      {(artistSearch.loading || artistSearch.hasMore) && (
                        <li className="px-2.5 py-1.5 text-2xs text-faint">
                          {artistSearch.loading ? "Loading…" : "Scroll for more"}
                        </li>
                      )}
                    </ul>
                  )}
                </div>

                {/* Multi-artist blend: `seed` is artist #1; chips below add #2..N. */}
                <div className="flex flex-wrap items-center gap-1.5">
                  {extraArtists.map((name, i) => (
                    <span
                      key={i}
                      ref={(el) => { chipDropdownRefs.current[i] = el; }}
                      className="relative inline-flex items-center gap-1 rounded-full border border-border bg-well pl-2.5 pr-1 py-[3px]"
                    >
                      <input
                        value={name}
                        // Only claim the shared search for this chip — do NOT clear its
                        // "last picked" guard here. Nulling on focus (rather than only on
                        // an actual edit) is exactly what reopened the dropdown for an
                        // untouched, already-filled chip on refocus.
                        onFocus={() => setActiveChip(i)}
                        onChange={(e) => {
                          chipSelectedByIndex.current[i] = null;
                          setActiveChip(i);
                          setExtraArtists(extraArtists.map((v, j) => (j === i ? e.target.value : v)));
                        }}
                        placeholder={i === 0 ? "Second artist…" : "Another artist…"}
                        className="bg-transparent outline-none text-xs text-text w-28"
                      />
                      <button
                        type="button"
                        aria-label={`Remove artist ${i + 2}`}
                        onClick={() => removeChip(i)}
                        className="text-faint hover:text-text inline-flex items-center justify-center leading-none pointer-coarse:min-h-11 pointer-coarse:min-w-11"
                      >
                        ×
                      </button>
                      {/* Chip autocomplete dropdown — same style as the primary input's,
                          but narrower-anchored under this chip and width-capped so it
                          stays readable without forcing horizontal page scroll. Center-anchored
                          (left-1/2 + -translate-x-1/2) rather than left-0: a chip can sit
                          anywhere in the wrapping row, including flush against the right edge
                          on a narrow viewport, and there's no cheap CSS-only way to know which
                          side has room without measuring the chip's position in JS. Centering
                          halves the worst-case overflow on either side versus left-anchoring a
                          wide dropdown off a narrow chip; max-w clamps it to the viewport. */}
                      {activeChip === i && chipSearch.items.length > 0 && (
                        <ul
                          onScroll={(e) => {
                            const el = e.currentTarget;
                            if (el.scrollHeight - el.scrollTop - el.clientHeight < 48) chipSearch.loadMore();
                          }}
                          className="absolute z-10 top-full left-1/2 -translate-x-1/2 mt-1 w-56 max-w-[calc(100vw-2rem)] bg-panel border border-border rounded shadow-xl max-h-48 overflow-auto"
                        >
                          {chipSearch.items.map((s) => (
                            <li
                              key={s}
                              onClick={() => {
                                chipSelectedByIndex.current[i] = s;
                                setExtraArtists(extraArtists.map((v, j) => (j === i ? s : v)));
                                chipSearch.reset();
                              }}
                              className="px-2.5 py-1.5 text-xs text-text hover:bg-rowsel cursor-pointer"
                            >
                              {s}
                            </li>
                          ))}
                          {(chipSearch.loading || chipSearch.hasMore) && (
                            <li className="px-2.5 py-1.5 text-2xs text-faint">
                              {chipSearch.loading ? "Loading…" : "Scroll for more"}
                            </li>
                          )}
                        </ul>
                      )}
                    </span>
                  ))}
                  {extraArtists.length < 3 && (
                    <button
                      type="button"
                      onClick={() => setExtraArtists([...extraArtists, ""])}
                      className="text-xs text-faint hover:text-muted border border-dashed border-border rounded-full px-2.5 py-[3px] pointer-coarse:min-h-11"
                    >
                      + Add artist
                    </button>
                  )}
                </div>
              </div>
            </Cell>
          )}

          {/* Text input: genre mode — alias-aware canonical genre autocomplete
              (picking a suggestion guarantees a real canonical name; see
              GenreAutocomplete.tsx and /api/genres/search). */}
          {mode === "genre" && (
            <Cell grow className="pl-2">
              <div
                className="w-full"
                onKeyDown={(e) => {
                  // GenreAutocomplete's own onKeyDown preventDefault()s Enter only when
                  // it acts (a suggestion is open and gets picked). If it didn't act —
                  // no suggestions open, e.g. an exact canonical name was typed, or a
                  // suggestion was already picked — fall through to submit, restoring
                  // the "type + Enter" flow the shared artist/genre input used to have.
                  // Deliberately reads e.defaultPrevented rather than mirroring the
                  // component's internal suggestions state (would duplicate state).
                  if (e.key === "Enter" && !e.defaultPrevented) submit();
                }}
              >
                <GenreAutocomplete
                  data-testid="seed-input"
                  value={seed}
                  onChange={setSeed}
                  onPick={(name) => setSeed(name)}
                  placeholder="Genre…"
                  className={inputClassName}
                />
              </div>
            </Cell>
          )}
          {/* Seeds mode: show count badge */}
          {!mobile && mode === "seeds" && seedTrackIds.length > 0 && (
            <Cell grow>
              <span className="text-2xs text-faint">
                {seedTrackIds.length} seed{seedTrackIds.length !== 1 ? "s" : ""} — manage below ↓
              </span>
            </Cell>
          )}
        </div>

        {/* Tracks */}
        <Cell>
          <Lbl title="Number of tracks to generate.">tracks</Lbl>
          <input
            aria-label="Tracks"
            type="number"
            inputMode="numeric"
            min={1}
            max={200}
            value={tracks}
            onChange={(e) => setTracks(Number(e.target.value))}
            className={`w-12 bg-well border border-border rounded text-xs text-text px-2 py-[3px] text-center [appearance:textfield] [&::-webkit-outer-spin-button]:appearance-none [&::-webkit-inner-spin-button]:appearance-none ${mobile ? "min-h-9" : ""}`}
          />
        </Cell>

        {mode === "genre" && (
          <Cell>
            <select
              aria-label="Genre selection"
              value={genreStrategy}
              onChange={(e) => setGenreStrategy(e.target.value === "related" ? "related" : "character")}
              className={`${SEL} pointer-coarse:min-h-9`}
              disabled={busy}
            >
              <option value="character">Sonic character</option>
              <option value="related">Related genres</option>
            </select>
          </Cell>
        )}
        {changedSincePlaylist && (
          <Cell>
            <span data-testid="settings-changed" className="text-xs text-warn whitespace-nowrap">
              Changed since this playlist
            </span>
          </Cell>
        )}
        {!mobile && <Cell>{generate}</Cell>}
        {(mode === "artist" || mode === "genre") && (
          <Cell>
            <button type="button" onClick={() => { setSeedEpoch((e) => e + 1); submit(seedEpoch + 1); }}
              disabled={busy}
              className={btnCompact}
              title="Re-roll: same settings, fresh seed tracks.">
              ↻ New Seeds
            </button>
          </Cell>
        )}
        <Cell className="@md:hidden">
          <button
            type="button"
            data-testid="more-controls"
            aria-expanded={showMore}
            aria-controls="advanced-controls-region"
            onClick={() => setShowMore((v) => !v)}
            className={btnCompact}
          >
            {showMore ? "Less controls ▴" : "More controls ▾"}
          </button>
        </Cell>
      </div>

      <div
        {...(fold ? { id: "settings-row-radio", "data-testid": "settings-row-radio" } : {})}
        className={`bg-panel2 border-b border-hairline${folded ? " hidden" : ""}`}
      >
        <Cell>
          <RadioChannelControl value={radioChannel} onChange={setRadioChannel} selectClass={SEL}
            onHistoryChange={() => setRadioRevision((n) => n + 1)} onNameChange={setRadioChannelName} />
        </Cell>
        <RadioProgrammingSummary
          channel={radioChannel}
          seedTrackIds={mode === "seeds" ? seedTrackIds : []}
          artists={mode === "artist" ? [seed, ...extraArtists].map((name) => name.trim()).filter(Boolean) : []}
          freshnessEnabled={recencyEnabled}
          revision={radioRevision}
        />
      </div>

      <div id="advanced-controls-region" data-testid="advanced-controls" className={showMore ? "" : "@max-md:hidden"}>
        {mode === "artist" && (
          <div
            {...(fold ? { id: "settings-row-artist", "data-testid": "settings-row-artist" } : {})}
            className={folded ? "hidden" : "flex flex-wrap items-center bg-panel2 border-b border-hairline"}
          >
            <Cell>
              <Lbl title="Target share of the playlist from the seed artist. Very Low ≈ 5%, Low ≈ 10%, Medium ≈ 12%, High ≈ 20%, Very High ≈ 33%.">
                artist presence
              </Lbl>
              <select
                value={artistPresence}
                onChange={(e) => setArtistPresence(e.target.value)}
                className={SEL}
                title="Target share of the playlist from the seed artist. Very Low ≈ 5%, Low ≈ 10%, Medium ≈ 12%, High ≈ 20%, Very High ≈ 33%."
              >
                <option value="very_low">very low</option>
                <option value="low">low</option>
                <option value="medium">medium</option>
                <option value="high">high</option>
                <option value="very_high">very high</option>
              </select>
            </Cell>
            <Cell>
              <StylePopover
                key={String(showMore)}
                artistTags={artistTags.map((t) => ({
                  name: t.name,
                  detail: `${t.release_count} release${t.release_count === 1 ? "" : "s"}`,
                }))}
                steeringTags={steeringTags}
                onToggleTag={toggleSteeringTag}
                tagsFetched={tagsFetched}
                onOpen={() => setTagEpoch((e) => e + 1)}
              />
            </Cell>
            <Cell>
              <label
                className="flex items-center gap-1.5 cursor-pointer select-none"
                title="Include collaboration tracks (e.g. 'Miles Davis & John Coltrane', 'Bill Evans Trio') in the seed pool alongside solo tracks."
              >
                <input
                  type="checkbox"
                  checked={includeCollabs}
                  onChange={(e) => setIncludeCollabs(e.target.checked)}
                  className="accent-accent cursor-pointer"
                />
                <Lbl>include collaborations</Lbl>
              </label>
            </Cell>
            <Cell>
              <Lbl title="Seed piers from this artist's most popular tracks. Off = cluster-medoid selection; On = popularity-weighted medoids; 🔥 Pure Hits = top-N most popular tracks only. Forced 🔥 when Bangers = Oops.">
                popular seeds
              </Lbl>
              <select
                value={popularityMode === "oops" ? "fire" : popularSeedsMode}
                onChange={(e) => setPopularSeedsMode(e.target.value as "off" | "on" | "fire")}
                disabled={popularityMode === "oops"}
                className={SEL}
                title="Seed piers from this artist's most popular tracks. Off = cluster-medoid selection; On = popularity-weighted medoids; 🔥 Pure Hits = top-N most popular tracks only. Forced 🔥 when Bangers = Oops."
              >
                <option value="off">Off</option>
                <option value="on">On</option>
                <option value="fire">🔥</option>
              </select>
            </Cell>
          </div>
        )}

      {/* ── Dials + matching ─────────────────────────────────────────────── */}
      <div className="flex flex-wrap items-center bg-panel2 border-b border-hairline">
        <Cell>
          <Lbl title="How far from home the music can come from — what's considered for the playlist.">range</Lbl>
          <Segmented value={dials.range} offDefault={dials.range !== DIAL_DEFAULTS.range}
            onChange={(v) => setDials({ ...dials, range: v })}
            options={[
              { v: "home", label: "Home", tip: "Only the seed's home territory — sound and genre." },
              { v: "close", label: "Close", tip: "Close neighbors of the seed's sound and genre." },
              { v: "open", label: "Open", tip: "Balanced reach (default)." },
              { v: "wander", label: "Wander", tip: "Range further afield in sound and genre." },
            ]} />
        </Cell>
        <Cell>
          <Lbl title="How smoothly one track flows into the next.">flow</Lbl>
          <Segmented value={dials.flow} offDefault={dials.flow !== DIAL_DEFAULTS.flow}
            onChange={(v) => setDials({ ...dials, flow: v })}
            options={[
              { v: "normal", label: "Normal", tip: "The usual mix of smooth joins and momentum (default)." },
              { v: "smooth", label: "Smooth", tip: "The gentlest possible track-to-track joins." },
            ]} />
        </Cell>
        <Cell>
          <Lbl title="Tempo discipline.">pace</Lbl>
          <Segmented value={dials.pace} offDefault={dials.pace !== DIAL_DEFAULTS.pace}
            onChange={(v) => setDials({ ...dials, pace: v })}
            options={[
              { v: "locked_in", label: "Locked-In", tip: "Hold the seed's tempo and groove tightly." },
              { v: "natural", label: "Natural", tip: "Gentle tempo anchoring (default)." },
              { v: "free", label: "Free", tip: "No tempo constraint." },
            ]} />
        </Cell>
        {mode === "seeds" && (
          <Cell>
            <StylePopover
              key={String(showMore)}
              label="genre lean"
              triggerTitle="Genre lean: nudge the tracks between your seeds toward up to three of the seeds' genres. A lean, not a filter."
              emptyText={seedTrackIds.length
                ? "No published genres for these seeds, so there is nothing to lean toward."
                : "Add seed tracks to see their genres."}
              artistTags={seedTags.map((t) => ({
                name: t.name,
                count: t.count,
                detail: `${t.count} of ${seedTrackIds.length} seed${seedTrackIds.length === 1 ? "" : "s"}`,
              }))}
              steeringTags={steeringTags}
              onToggleTag={toggleSteeringTag}
              tagsFetched={seedTagsFetched}
              onOpen={() => setTagEpoch((e) => e + 1)}
            />
          </Cell>
        )}
        {dialsOffDefault && (
          <Cell>
            <button type="button" title="Reset dials to defaults"
              onClick={() => setDials({ ...DIAL_DEFAULTS })}
              className="text-xs text-faint hover:text-muted">↺</button>
          </Cell>
        )}
        <Cell>
          <Lbl title="Oops, All Bangers — bias the bridge tracks toward each artist's most popular (Last.fm) songs. Off = today; On = lean popular; Oops, All Bangers = library greatest-hits.">bangers</Lbl>
          <select value={popularityMode} onChange={(e) => setPopularityMode(e.target.value as "off" | "on" | "oops")} className={SEL}
            title="Bias the bridge tracks toward each artist's most popular (Last.fm) songs.">
            <option value="off">Off</option>
            <option value="on">On</option>
            <option value="oops">Oops, All Bangers</option>
          </select>
        </Cell>
      </div>

      {/* Folded: one line that says what the hidden rows hold. */}
      {folded && fold && (() => {
        const reminder = summarizeFolded(buildBody(seedEpoch), { radioChannelName });
        return (
          <button
            type="button"
            data-testid="settings-summary"
            onClick={fold.onToggle}
            title={reminder}
            className="block w-full min-w-0 min-h-6 pointer-coarse:min-h-11 truncate border-b border-hairline bg-bg px-3 py-1 text-left text-xs text-muted hover:text-text"
          >
            {reminder}
          </button>
        );
      })()}

      {/* ── Freshness + spacing ──────────────────────────────────────────── */}
      <div
        {...(fold ? { id: "settings-row-freshness", "data-testid": "settings-row-freshness" } : {})}
        className={folded ? "hidden" : "flex flex-wrap items-center bg-bg"}
      >
        <Cell>
          <label
            className="flex items-center gap-1.5 cursor-pointer select-none"
            title="Exclude tracks played recently. Uncheck to ignore playback history entirely."
          >
            <input
              type="checkbox"
              checked={recencyEnabled}
              onChange={(e) => setRecencyEnabled(e.target.checked)}
              className="accent-accent cursor-pointer"
            />
            <Lbl>freshness</Lbl>
          </label>
        </Cell>
        <Cell>
          <Lbl title="How far back to look for recently-played tracks.">within</Lbl>
          <select value={recencyDays} onChange={(e) => setRecencyDays(Number(e.target.value))} disabled={!recencyEnabled} className={SEL}
            title="How far back to look for recently-played tracks.">
            {[7, 14, 30, 60, 90].map((d) => <option key={d} value={d}>{d}d</option>)}
          </select>
        </Cell>
        <Cell>
          <Lbl title="Minimum play count to consider a track recently played.">played</Lbl>
          <select value={recencyPlays} onChange={(e) => setRecencyPlays(Number(e.target.value))} disabled={!recencyEnabled} className={SEL}
            title="Minimum play count to consider a track recently played.">
            {[1, 2, 3].map((n) => <option key={n} value={n}>{n}+</option>)}
          </select>
          <Lbl>times</Lbl>
        </Cell>
        <Cell>
          <label
            className="flex items-center gap-1.5 cursor-pointer select-none"
            title="Also apply the recency filter to seed candidates, not just bridge tracks."
          >
            <input
              type="checkbox"
              checked={excludeRecentSeeds}
              onChange={(e) => setExcludeRecentSeeds(e.target.checked)}
              disabled={!recencyEnabled}
              className="accent-accent cursor-pointer disabled:opacity-30"
            />
            <Lbl>skip recent seeds</Lbl>
          </label>
        </Cell>
        <Cell>
          <label
            className="flex items-center gap-1.5 cursor-pointer select-none"
            title="Demote vocal-classified tracks (spoken-word / poetry) from bridges. Soft, never a hard filter. Note: heavily-processed vocals (vocoder/talkbox) may read as instrumental and slip through."
          >
            <input
              type="checkbox"
              checked={instrumental}
              onChange={(e) => setInstrumental(e.target.checked)}
              className="accent-accent cursor-pointer"
            />
            <Lbl>instrumental</Lbl>
          </label>
        </Cell>
        <Cell>
          <label
            className="flex items-center gap-1.5 cursor-pointer select-none"
          >
            <input
              type="checkbox"
              checked={excludeLive}
              onChange={(e) => setExcludeLive(e.target.checked)}
              className="accent-accent cursor-pointer"
            />
            <Lbl title="Keep live-marked albums out of playlists when a studio version of the song exists (live-only songs are kept). Mark albums live from a track's context menu.">exclude live</Lbl>
          </label>
        </Cell>
        <Cell>
          <Lbl title="Minimum tracks between the same artist appearing again. Loose = 3, Normal = 6, Strong = 9, Very Strong = 12.">
            artist gap
          </Lbl>
          <select value={artistSpacing} onChange={(e) => setArtistSpacing(e.target.value)} className={SEL}
            title="Minimum tracks between the same artist appearing again. Loose = 3, Normal = 6, Strong = 9, Very Strong = 12.">
            <option value="loose">loose</option>
            <option value="normal">normal</option>
            <option value="strong">strong</option>
            <option value="very_strong">very strong</option>
          </select>
        </Cell>
        <Cell>
          <label
            className="flex items-center gap-1.5 cursor-pointer select-none"
            title={ONE_EACH_TIP}
          >
            <input
              type="checkbox"
              checked={oneEach}
              onChange={(e) => setOneEach(e.target.checked)}
              className="accent-accent cursor-pointer"
            />
            <Lbl>one each</Lbl>
          </label>
        </Cell>
      </div>
      </div>

    </div>
  );

  if (!mobile) return <>{options}{children}</>;

  return (
    <>
      <div
        data-testid="generate-scroll"
        className="min-h-0 min-w-0 flex-1 overflow-y-auto overflow-x-hidden overscroll-contain"
      >
        {options}
        {children}
      </div>
      <div className="shrink-0 border-t border-border bg-panel px-4 py-2">{generate}</div>
    </>
  );
}
