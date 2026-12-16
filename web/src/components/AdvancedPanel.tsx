import { useState } from "react";
import type { PlaylistOut } from "../lib/types";
import { ArtistLinksPanel } from "./ArtistLinksPanel";
import { BlacklistPanel } from "./BlacklistPanel";
import { DiagnosticsPanel } from "./DiagnosticsPanel";
import { GenreReviewPanel } from "./GenreReviewPanel";
import { TaxonomyReviewPanel } from "./TaxonomyReviewPanel";

type Tab = "diagnostics" | "blacklist" | "review" | "taxonomy" | "links";

export function AdvancedPanel({ playlist }: { playlist: PlaylistOut | null }) {
  const [tab, setTab] = useState<Tab>("diagnostics");

  const tabBtn = (t: Tab, label: string) => (
    <button
      key={t}
      type="button"
      data-testid={`tab-${t}`}
      aria-pressed={tab === t}
      onClick={() => setTab(t)}
      className={`max-w-full rounded text-xs px-2.5 py-1.5 pointer-coarse:min-h-11 ${tab === t ? "text-accent bg-bg" : "text-muted hover:text-text"}`}
    >
      {label}
    </button>
  );

  return (
    <div className="h-full flex flex-col">
      <div role="group" aria-label="Advanced panels" className="flex shrink-0 flex-wrap gap-1 border-b border-border bg-panel2 p-2">
        {tabBtn("diagnostics", "Diagnostics")}
        {tabBtn("blacklist", "Blacklist")}
        {tabBtn("review", "Genre Review")}
        {tabBtn("taxonomy", "Taxonomy")}
        {tabBtn("links", "Artist Links")}
      </div>
      <div className="flex-1 overflow-hidden">
        {tab === "diagnostics" && <DiagnosticsPanel playlist={playlist} />}
        {tab === "blacklist" && <BlacklistPanel />}
        {tab === "review" && <GenreReviewPanel />}
        {tab === "taxonomy" && <TaxonomyReviewPanel />}
        {tab === "links" && <ArtistLinksPanel />}
      </div>
    </div>
  );
}
