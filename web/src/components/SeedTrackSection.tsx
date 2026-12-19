import { useEffect, useRef, useState } from "react";
import type { Ref } from "react";
import { api } from "../lib/api";
import { usePlayer } from "../contexts/PlayerContext";
import type { SeedPositions, SeedTrack, TrackOut } from "../lib/types";
import type { SeedLockSlot } from "../lib/seedLocks";
import { GenreChips } from "./GenreChips";
import { Section } from "./Section";
import { SEEDS_MIN } from "../lib/centreLayout";
import { useInfiniteSearch } from "../lib/useInfiniteSearch";
import { btnToggle, btnToggleOff, btnToggleOn, chip as CHIP } from "../lib/ui";

function seedToTrackOut(seed: SeedTrack, index: number): TrackOut {
  return {
    position: index + 1,
    rating_key: seed.track_id,
    title: seed.title,
    artist: seed.artist,
    album: seed.album,
    duration_ms: seed.duration_ms,
    file_path: seed.file_path,
    genres: seed.genres,
  };
}

/** Desktop only: the list renders itself as a foldable Section of the centre column. */
export type SeedPanel = { folded: boolean; onToggle: () => void; height: number; bodyRef: Ref<HTMLDivElement> };

/** The one line the Seeds header shows: how many, and which are pinned first / last. */
// Lives beside the component it summarises; a pure helper, so fast refresh is not a concern.
// eslint-disable-next-line react-refresh/only-export-components
export function seedsSummary(tracks: SeedTrack[], locks: SeedPositions): string {
  if (tracks.length === 0) return "No seeds yet";
  let text = `${tracks.length} ${tracks.length === 1 ? "seed" : "seeds"}`;
  const first = tracks.find((t) => locks[t.track_id] === 0);
  const last = tracks.find((t) => locks[t.track_id] === -1);
  if (first) text += ` \u00b7 ${first.title} first`;
  if (last) text += ` \u00b7 ${last.title} last`;
  return text;
}

// First / Last toggles for one seed row. Each is always visible (never
// hover-only) and marks its pressed state with a check mark as well as color.
// The width is fixed so the check mark appearing never moves the button, and
// First and Last line up from row to row.
function SeedLockButtons({
  title,
  heldValue,
  mobile,
  onToggle,
}: {
  title: string;
  heldValue: 0 | -1 | undefined;
  mobile: boolean;
  onToggle: (slot: SeedLockSlot) => void;
}) {
  const slots: { slot: SeedLockSlot; label: string; value: 0 | -1; name: string; tip: string }[] = [
    { slot: "first", label: "First", value: 0, name: `First: open the playlist with ${title}`, tip: "Open the playlist with this seed" },
    { slot: "last", label: "Last", value: -1, name: `Last: close the playlist with ${title}`, tip: "Close the playlist with this seed" },
  ];
  return (
    <div className={`flex items-center gap-1.5 ${mobile ? "mt-1" : ""}`}>
      {slots.map(({ slot, label, value, name, tip }) => {
        const on = heldValue === value;
        return (
          <button
            key={slot}
            type="button"
            aria-pressed={on}
            aria-label={name}
            title={tip}
            onClick={() => onToggle(slot)}
            className={`${btnToggle} ${on ? btnToggleOn : btnToggleOff} ${mobile
              ? "min-h-11 min-w-18 px-3"
              : "min-h-6 w-16 px-2 pointer-coarse:min-h-11"}`}
          >
            {on && <span aria-hidden="true">✓</span>}
            {label}
          </button>
        );
      })}
    </div>
  );
}

export function SeedTrackSection({
  tracks,
  onAdd,
  onRemove,
  onClear,
  locks,
  onToggleLock,
  mobile = false,
  panel,
}: {
  tracks: SeedTrack[];
  onAdd: (track: SeedTrack) => void;
  onRemove: (id: string) => void;
  onClear: () => void;
  locks: SeedPositions;
  onToggleLock: (id: string, slot: SeedLockSlot) => void;
  mobile?: boolean;
  panel?: SeedPanel;
}) {
  // First/Last only mean something when there is a middle to leave unpinned.
  const lockable = tracks.length >= 2;
  const search = useInfiniteSearch<SeedTrack>({
    fetchPage: api.searchTracks,
    pageSize: 25,
    maxItems: 400,
  });
  const listRef = useRef<HTMLUListElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const dropdownRef = useRef<HTMLDivElement>(null);
  const player = usePlayer();
  const trackOuts = tracks.map(seedToTrackOut);

  // Graph-canonical genres for staged seeds, fetched when the seed SET changes
  // (not per keystroke — the search dropdown keeps its metadata genres).
  // Until the fetch lands (or if it fails), t.genres is the placeholder.
  const [canonGenres, setCanonGenres] = useState<Record<string, string[]>>({});
  const idsKey = tracks.map((t) => t.track_id).join("|");
  useEffect(() => {
    if (tracks.length === 0) {
      setCanonGenres({});
      return;
    }
    let cancelled = false;
    api
      .trackGenres(tracks.map((t) => t.track_id))
      .then((m) => {
        if (!cancelled) setCanonGenres(m);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [idsKey]);

  useEffect(() => {
    function onOutside(e: PointerEvent) {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target as Node)) {
        search.reset();
      }
    }
    document.addEventListener("pointerdown", onOutside);
    return () => document.removeEventListener("pointerdown", onOutside);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function addTrack(track: SeedTrack) {
    if (tracks.some((t) => t.track_id === track.track_id)) return;
    onAdd(track);
    search.reset();
    if (mobile) inputRef.current?.blur();
  }

  const searchBox = (
    <div
      ref={dropdownRef}
      className={mobile ? "min-w-0" : panel ? "relative w-64 min-w-0" : "relative min-w-0 flex-1 px-3 py-[5px]"}
    >
      <input
        ref={inputRef}
        data-testid="seed-search-input"
        aria-label="Search for seed tracks"
        value={search.query}
        onChange={(e) => search.setQuery(e.target.value)}
        placeholder="Search by title, artist, or album…"
        className={`w-full bg-well border border-border rounded text-text px-2.5 py-1 ${mobile ? "min-h-11 text-base" : "text-xs"}`}
      />
      {search.items.length > 0 && (
        <ul
          ref={listRef}
          onScroll={() => {
            const el = listRef.current;
            if (el && el.scrollHeight - el.scrollTop - el.clientHeight < 48) search.loadMore();
          }}
          className={`mt-1 bg-panel border border-border rounded overflow-auto overscroll-contain ${mobile
            ? "max-h-[min(15rem,35dvh)]"
            : panel
              // Anchored to the box in the header (not to the body), so the section's body and the
              // sections below can neither clip it nor paint over it.
              ? "absolute z-20 right-0 top-full w-[26rem] max-w-[calc(100vw-2rem)] max-h-60 shadow-xl"
              : "absolute z-20 left-3 right-3 max-h-60 shadow-xl"}`}
        >
          {search.items.map((r) => (
            <li key={r.track_id} className="border-b border-hairline last:border-b-0">
              <button
                type="button"
                className="flex w-full min-h-11 flex-wrap items-center gap-x-2 gap-y-1 px-3 py-2 text-left text-xs enabled:hover:bg-rowsel disabled:opacity-40"
                disabled={tracks.some((t) => t.track_id === r.track_id)}
                onClick={() => addTrack(r)}
              >
                <span className="min-w-0 flex-1 basis-48">
                  <span className="block wrap-anywhere font-medium text-text">{r.title}</span>
                  <span className="block text-faint wrap-anywhere">
                    <span>{r.artist}</span>
                    {r.album && (
                      <>
                        <span aria-hidden="true"> — </span>
                        <span>{r.album}</span>
                      </>
                    )}
                  </span>
                </span>
                {r.genres.length > 0 && (
                  <span className="flex max-w-full flex-wrap gap-1.5">
                    {r.genres.slice(0, 2).map((g) => (
                      <span key={g} className={`${CHIP} max-w-full truncate`}>{g}</span>
                    ))}
                  </span>
                )}
              </button>
            </li>
          ))}
          {search.items.length >= 400 && search.hasMore ? (
            <li className="px-3 py-2 text-2xs text-faint">Showing first 400 — refine your search</li>
          ) : (search.loading || search.hasMore) ? (
            <li className="px-3 py-2 text-2xs text-faint">{search.loading ? "Loading…" : "Scroll for more"}</li>
          ) : null}
        </ul>
      )}
    </div>
  );

  const clearButton = tracks.length > 0 && (
    <button
      type="button"
      onClick={onClear}
      className={`${mobile ? "min-h-11 px-2 text-xs" : "text-2xs"} text-faint hover:text-danger`}
    >
      Clear all
    </button>
  );

  if (panel) {
    return (
      <Section
        id="seeds"
        title="Seeds"
        summary={seedsSummary(tracks, locks)}
        right={<>{searchBox}{clearButton}</>}
        folded={panel.folded}
        onToggle={panel.onToggle}
        bodyHeight={panel.height}
        bodyMin={SEEDS_MIN}
        bodyRef={panel.bodyRef}
      >
        {tracks.length === 0 ? (
          <div className="px-4 py-5 text-center text-sm text-faint">
            Search for tracks to add as seeds. MixArc places them in the order that flows best.
          </div>
        ) : (
          <>
            {lockable && (
              <p data-testid="seed-lock-hint" className="border-b border-hairline bg-bg px-3 py-1.5 text-xs text-faint">
                First and Last pin a seed to the start or end of the playlist. The other seeds are placed where the playlist flows best.
              </p>
            )}
            <div className="bg-bg text-xs">
              {tracks.map((t, i) => {
                const isCurrent = player.current?.rating_key === t.track_id;
                const isPlaying = isCurrent && player.playing;
                const byline = `${t.artist}${t.album ? ` \u2014 ${t.album}` : ""}`;
                return (
                  <div
                    key={t.track_id}
                    data-testid="seed-row"
                    className={`group flex min-h-8 items-center gap-2 whitespace-nowrap border-b border-hairline px-3 ${isCurrent ? "bg-rowsel" : "hover:bg-panel2"}`}
                  >
                    <button
                      type="button"
                      onClick={() => {
                        if (isCurrent && isPlaying) player.setPlaying(false);
                        else if (isCurrent) player.setPlaying(true);
                        else player.load(trackOuts, i);
                      }}
                      className={`w-5 shrink-0 text-center text-sm leading-none pointer-coarse:size-11 ${isCurrent
                        ? "text-accent" : "text-faint opacity-30 group-hover:opacity-80 pointer-coarse:opacity-60"}`}
                      aria-label={`${isPlaying ? "Pause" : "Play"} ${t.title}`}
                      title={isPlaying ? "Pause" : "Play"}
                    >
                      {isPlaying ? "\u275a\u275a" : "\u25b6"}
                    </button>
                    <span className={`w-5 shrink-0 text-right font-mono text-2xs ${isCurrent ? "text-accent" : "text-faint"}`}>{i + 1}</span>
                    <span
                      title={t.title}
                      className={`min-w-0 flex-[3] truncate font-medium ${isCurrent ? "text-accent" : "text-text"}`}
                    >
                      {t.title}
                    </span>
                    <span title={byline} className="min-w-0 flex-[2] truncate text-faint">{byline}</span>
                    <span className="flex min-w-0 shrink gap-1 overflow-hidden">
                      <GenreChips
                        genres={canonGenres[t.track_id] ?? t.genres}
                        chipClass={`${CHIP} max-w-28 truncate`}
                        cap={3}
                      />
                    </span>
                    {lockable && (
                      <SeedLockButtons
                        title={t.title}
                        heldValue={locks[t.track_id]}
                        mobile={false}
                        onToggle={(slot) => onToggleLock(t.track_id, slot)}
                      />
                    )}
                    <button
                      type="button"
                      onClick={() => onRemove(t.track_id)}
                      className="w-5 shrink-0 text-center text-base leading-none text-faint opacity-0 hover:!opacity-100 hover:text-danger group-hover:opacity-60 pointer-coarse:size-11 pointer-coarse:opacity-60"
                      title="Remove seed"
                      aria-label={`Remove seed ${t.title}`}
                    >
                      ×
                    </button>
                  </div>
                );
              })}
            </div>
          </>
        )}
      </Section>
    );
  }

  return (
    <section aria-label="Seed tracks" className="border-b border-border">
      {mobile ? (
        <>
          <div className="sticky top-0 z-20 border-b border-hairline bg-panel px-4 py-2">{searchBox}</div>
          {tracks.length > 0 && (
            <div className="flex items-center justify-between gap-2 border-b border-hairline px-4">
              <span className="text-sm font-medium text-text" role="status">
                {tracks.length} {tracks.length === 1 ? "seed" : "seeds"} selected
              </span>
              {clearButton}
            </div>
          )}
        </>
      ) : (
        <div className="flex items-center border-b border-hairline bg-panel">
          <div className="px-3 py-[7px] border-r border-hairline">
            <span className="text-2xs uppercase tracking-[.08em] text-faint font-medium whitespace-nowrap">seeds</span>
          </div>
          {searchBox}
          {clearButton && <div className="px-3 border-l border-hairline">{clearButton}</div>}
        </div>
      )}

      {/* Track table */}
      {tracks.length === 0 ? (
        <div className="px-4 py-5 text-center text-sm text-faint">
          Search for tracks to add as seeds. MixArc places them in the order that flows best.
        </div>
      ) : (
        <>
        {lockable && (
          <p
            data-testid="seed-lock-hint"
            className={`border-b border-hairline text-xs ${mobile ? "bg-bg px-4 py-2 text-muted" : "bg-bg px-3 py-1.5 text-faint"}`}
          >
            First and Last pin a seed to the start or end of the playlist. The other seeds are placed where the playlist flows best.
          </p>
        )}
        <table className={`w-full text-xs bg-bg ${mobile ? "table-fixed" : ""}`}>
          <tbody>
            {tracks.map((t, i) => {
              const isCurrent = player.current?.rating_key === t.track_id;
              const isPlaying = isCurrent && player.playing;
              return (
                <tr
                  key={t.track_id}
                  data-testid="seed-row"
                  className={`group border-b border-hairline ${isCurrent ? "bg-rowsel" : "hover:bg-panel2"}`}
                >
                  {/* Play */}
                  <td className={mobile ? "w-12 pl-1 text-center" : "pl-3 pr-1 py-2 w-7 text-center"}>
                    <button
                      type="button"
                      onClick={() => {
                        if (isCurrent && isPlaying) player.setPlaying(false);
                        else if (isCurrent) player.setPlaying(true);
                        else player.load(trackOuts, i);
                      }}
                      className={`text-sm leading-none ${mobile ? "size-11" : ""} ${isCurrent
                        ? "text-accent" : mobile ? "text-muted" : "text-faint opacity-30 group-hover:opacity-80"}`}
                      aria-label={`${isPlaying ? "Pause" : "Play"} ${t.title}`}
                      title={isPlaying ? "Pause" : "Play"}
                    >
                      {isPlaying ? "❚❚" : "▶"}
                    </button>
                  </td>
                  {/* Index */}
                  <td className={`font-mono text-2xs ${mobile ? "w-6 text-center" : "pr-3 py-2 w-7 text-right"} ${isCurrent ? "text-accent" : "text-faint"}`}>
                    {i + 1}
                  </td>
                  {/* Title + genres */}
                  <td className={mobile ? "p-2 wrap-anywhere" : "py-2 pr-4"}>
                    <div className={mobile ? "" : "flex items-center gap-1.5 flex-wrap"}>
                      <span className={`font-medium ${mobile ? "text-sm" : ""} ${isCurrent ? "text-accent" : "text-text"}`}>{t.title}</span>
                      {mobile && (
                        <div className="line-clamp-2 text-xs text-muted">
                          {t.artist}{t.album ? ` — ${t.album}` : ""}
                        </div>
                      )}
                      <div className={mobile ? "mt-1 flex flex-wrap gap-1" : "contents"}>
                        <GenreChips
                          genres={canonGenres[t.track_id] ?? t.genres}
                          chipClass={mobile ? `${CHIP} max-w-full truncate` : CHIP}
                          cap={mobile ? 2 : undefined}
                        />
                      </div>
                      {mobile && lockable && (
                        <SeedLockButtons
                          title={t.title}
                          heldValue={locks[t.track_id]}
                          mobile
                          onToggle={(slot) => onToggleLock(t.track_id, slot)}
                        />
                      )}
                    </div>
                  </td>
                  {/* Artist / album */}
                  {!mobile && (
                    <td className="py-2 pr-4 text-faint whitespace-nowrap">
                      {t.artist}{t.album ? ` — ${t.album}` : ""}
                    </td>
                  )}
                  {/* First / Last */}
                  {!mobile && lockable && (
                    <td className="py-1 pr-3">
                      <SeedLockButtons
                        title={t.title}
                        heldValue={locks[t.track_id]}
                        mobile={false}
                        onToggle={(slot) => onToggleLock(t.track_id, slot)}
                      />
                    </td>
                  )}
                  {/* Remove */}
                  <td className={mobile ? "w-12 pr-1 text-center" : "py-2 pr-3 w-7 text-center"}>
                    <button
                      type="button"
                      onClick={() => onRemove(t.track_id)}
                      className={`text-faint hover:text-danger leading-none ${mobile
                        ? "size-11 text-xl"
                        : "text-base opacity-0 group-hover:opacity-60 pointer-coarse:opacity-60 hover:!opacity-100"}`}
                      title="Remove seed"
                      aria-label={`Remove seed ${t.title}`}
                    >
                      ×
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        </>
      )}
    </section>
  );
}
