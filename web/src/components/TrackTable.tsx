import {
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  useReactTable,
  type SortingState,
} from "@tanstack/react-table";
import { useEffect, useRef, useState } from "react";
import type { TrackOut } from "../lib/types";
import { usePlayer } from "../contexts/PlayerContext";
import { formatDuration } from "../lib/duration";
import { useMediaQuery } from "../lib/useMediaQuery";
import { GenreChips } from "./GenreChips";
import { chip } from "../lib/ui";

const fmt = (n?: number | null) => (n == null ? "—" : n.toFixed(2));

export interface TrackTableProps {
  tracks: TrackOut[];
  blacklisted?: Set<string>;
  // x/y are viewport coordinates used to anchor the context menu at the cursor.
  onContextAction?: (track: TrackOut, index: number, x: number, y: number) => void;
  // The column headers stick to the top of the scroll area that holds the table.
  stickyHeader?: boolean;
  // Rows (by playlist order, inclusive) the Map has picked. They are marked and, when the range
  // changes, the list scrolls to show them unless they are already fully visible.
  highlight?: { start: number; end: number } | null;
  // A click on a row, with the track's index in the playlist (not its place in a sorted table).
  onRowSelect?: (index: number) => void;
  // False while the list is folded away (still mounted, but not laid out). Opening it with a range
  // picked brings that range into view the same way a new pick does. Default: showing.
  showing?: boolean;
}

/** The nearest ancestor that scrolls vertically: the list's own box, found without a test id. */
function scrollParent(el: HTMLElement): HTMLElement | null {
  for (let p = el.parentElement; p; p = p.parentElement) {
    const overflow = getComputedStyle(p).overflowY;
    if (overflow === "auto" || overflow === "scroll") return p;
  }
  return null;
}

export function TrackTable({ tracks, blacklisted, onContextAction, stickyHeader, highlight, onRowSelect, showing = true }: TrackTableProps) {
  const [sorting, setSorting] = useState<SortingState>([]);
  const tableRef = useRef<HTMLTableElement>(null);
  const start = highlight?.start ?? null;
  const end = highlight?.end ?? null;
  // When the Map picks a new range: if the first and last highlighted rows (as the table shows them
  // now, sorted or not) are both fully visible between the pinned header and the bottom of the
  // list's scroll box, leave the list alone; otherwise scroll that box so the first one sits
  // directly under the pinned header (a range taller than the box simply starts at the top).
  // Only the box's own scrollTop is set: scrollIntoView would also scroll every scrollable (or
  // overflow-hidden) ancestor, the page around the list included. Runs when the range changes and
  // when the list is opened (a range picked while it was folded away could not be measured then).
  useEffect(() => {
    if (start === null || !showing) return;
    const table = tableRef.current;
    if (!table) return;
    const marked = table.querySelectorAll<HTMLElement>('tbody tr[data-highlighted="true"]');
    const first = marked[0];
    const last = marked[marked.length - 1];
    const box = scrollParent(table);
    if (!first || !last || !box) return;
    const boxRect = box.getBoundingClientRect();
    // The header cells are what stick (the thead itself scrolls away), so measure one of them.
    const pinnedCell = stickyHeader ? table.tHead?.querySelector("th") : null;
    const top = pinnedCell ? pinnedCell.getBoundingClientRect().bottom : boxRect.top;
    const firstTop = first.getBoundingClientRect().top;
    if (firstTop >= top - 0.5 && last.getBoundingClientRect().bottom <= boxRect.bottom + 0.5) return;
    box.scrollTop += firstTop - top;
  }, [start, end, stickyHeader, showing]);

  const player = usePlayer();
  // Fewer genre chips on the narrow phone column; the rest fold into "+N".
  const isDesktop = useMediaQuery("(min-width: 1024px)");
  const genreCap = isDesktop ? 6 : 3;

  const hasPopularity = tracks.some((t) => t.popularity_rank != null);
  const col = createColumnHelper<TrackOut>();
  const columns = [
    col.display({
      id: "play",
      header: "",
      cell: (c) => {
        const idx = c.row.index;
        const isCurrent = player.current?.rating_key === c.row.original.rating_key;
        return (
          <button
            data-testid="play-btn"
            onClick={(e) => {
              e.stopPropagation();
              if (isCurrent) player.setPlaying(!player.playing);
              else player.load(tracks, idx);
            }}
            className={`text-sm ${isCurrent ? "text-accent" : "text-faint opacity-40 hover:opacity-100"}`}
            title={isCurrent && player.playing ? "Pause" : "Play"}
          >
            {isCurrent && player.playing ? "❚❚" : "▶"}
          </button>
        );
      },
    }),
    col.accessor("position", {
      header: "#",
      cell: (c) => {
        const isCurrent = player.current?.rating_key === c.row.original.rating_key;
        return (
          <span className={`font-mono text-2xs ${isCurrent ? "text-accent" : "text-faint"}`}>
            {String(c.getValue() + 1).padStart(2, "0")}
          </span>
        );
      },
    }),
    col.accessor("title", {
      header: "Track",
      cell: (c) => {
        const bl = blacklisted?.has(c.row.original.rating_key ?? "");
        return (
          <div>
            <div className={`text-xs ${bl ? "text-text line-through opacity-60" : "text-text"}`}>
              {c.getValue()}
              {bl && (
                <span className="ml-1.5 bg-danger/10 text-danger text-2xs px-1.5 py-0.5 rounded-full whitespace-nowrap">
                  blacklisted
                </span>
              )}
            </div>
            {c.row.original.genres.length > 0 && (
              <div className="flex flex-wrap items-center gap-1 mt-0.5">
                <GenreChips genres={c.row.original.genres} chipClass={chip} cap={genreCap} />
              </div>
            )}
            <div className="text-muted text-2xs mt-0.5">{c.row.original.artist}</div>
          </div>
        );
      },
    }),
    col.accessor("duration_ms", {
      header: "Length",
      cell: (c) => (
        // The library stores 0 when it has no length for a file.
        <span data-testid="track-length" className="font-mono text-xs text-muted">
          {formatDuration(c.getValue() || null) ?? "—"}
        </span>
      ),
    }),
    col.accessor((track) => track.transition_score === undefined ? track.sonic_similarity : track.transition_score, {
      id: "transition_score",
      header: "T",
      cell: (c) => <span className="font-mono text-accent text-xs">{fmt(c.getValue())}</span>,
    }),
    ...(hasPopularity
      ? [
          col.accessor("popularity_rank", {
            header: "Last.fm",
            meta: { cellClass: "@max-md:hidden" },
            cell: (c) => {
              const r = c.getValue();
              return (
                <span
                  className="font-mono text-xs text-faint"
                  title="Last.fm popularity rank within the artist's top tracks (lower = more popular)"
                >
                  {r == null ? "—" : `#${r}`}
                </span>
              );
            },
          }),
        ]
      : []),
    col.display({
      id: "kebab",
      header: "",
      cell: (c) => (
        <button
          data-testid="kebab-btn"
          onClick={(e) => {
            e.stopPropagation();
            onContextAction?.(c.row.original, c.row.index, e.clientX, e.clientY);
          }}
          className="text-muted opacity-0 group-hover:opacity-100 pointer-coarse:opacity-60 hover:text-text text-sm"
          title="Actions"
        >
          ⋯
        </button>
      ),
    }),
  ];

  const table = useReactTable({
    data: tracks,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });

  if (tracks.length === 0) {
    return <div className="p-6 text-center text-muted text-xs">No playlist yet — generate one.</div>;
  }

  return (
    <div className="@container">
      <table ref={tableRef} className="w-full text-left" data-testid="track-table">
        <thead>
          {table.getHeaderGroups().map((hg) => (
            <tr key={hg.id} className="border-b border-border">
              {hg.headers.map((h) => {
                const extra = (h.column.columnDef.meta as { cellClass?: string } | undefined)?.cellClass ?? "";
                return (
                  <th
                    key={h.id}
                    onClick={h.column.getToggleSortingHandler()}
                    className={`px-3 py-2 text-2xs uppercase tracking-wide text-faint cursor-pointer select-none ${
                      stickyHeader ? "sticky top-0 z-10 bg-panel shadow-[inset_0_-1px_0_var(--color-border)]" : ""
                    } ${extra}`}
                  >
                    {flexRender(h.column.columnDef.header, h.getContext())}
                  </th>
                );
              })}
            </tr>
          ))}
        </thead>
        <tbody>
          {table.getRowModel().rows.map((r) => {
            const isCurrent = player.current?.rating_key === r.original.rating_key;
            const marked = start !== null && end !== null && r.index >= start && r.index <= end;
            return (
              <tr
                key={r.id}
                data-index={r.index}
                data-highlighted={marked ? "true" : undefined}
                onClick={onRowSelect ? () => onRowSelect(r.index) : undefined}
                onContextMenu={(e) => {
                  e.preventDefault();
                  onContextAction?.(r.original, r.index, e.clientX, e.clientY);
                }}
                className={`group border-b border-hairline ${onRowSelect ? "cursor-pointer" : ""} ${
                  isCurrent || marked ? "bg-rowsel" : "odd:bg-panel2 hover:bg-rowsel"
                } ${marked ? "[&>td:first-child]:shadow-[inset_3px_0_0_var(--color-accent)]" : ""}`}
              >
                {r.getVisibleCells().map((cell) => {
                  const extra = (cell.column.columnDef.meta as { cellClass?: string } | undefined)?.cellClass ?? "";
                  return (
                    <td key={cell.id} className={`px-3 py-2 align-top ${extra}`}>
                      {flexRender(cell.column.columnDef.cell, cell.getContext())}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
