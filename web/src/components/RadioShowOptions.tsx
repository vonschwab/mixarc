import { useRef, useState } from "react";
import { api } from "../lib/api";
import { friendlyError } from "../lib/errors";
import { MAX_SHOW_TAGS, tagSlots } from "../lib/radioTags";
import type { RadioGenreTag } from "../lib/types";
import { btnGhost } from "../lib/ui";

/** Mixcloud accepts cover art up to 10 MB. */
const MAX_COVER_BYTES = 10 * 1024 * 1024;

/** Cover art picked in this dialog and held by MixArc until the show is rendered or uploaded. */
export interface StagedCover { id: string; name: string; url: string }

interface Props {
  /** Always published as the first tag, so shows can be grouped by channel. */
  channelName?: string | null;
  /** Most common genres across the show's tracks, most common first. */
  suggestions: RadioGenreTag[];
  tags: string[];
  onTagsChange: (tags: string[]) => void;
  cover: StagedCover | null;
  /** Cover already saved with a rendered show. */
  savedCoverUrl?: string;
  onCoverChange: (cover: StagedCover | null) => void;
}

const same = (a: string, b: string) => a.toLowerCase() === b.toLowerCase();
const tagChip = "inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-xs pointer-coarse:min-h-11 disabled:cursor-not-allowed disabled:opacity-70";

export function RadioShowOptions({ channelName, suggestions, tags, onTagsChange, cover, savedCoverUrl, onCoverChange }: Props) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const picker = useRef<HTMLInputElement>(null);
  const slots = tagSlots(channelName);
  // Chosen tags that are not among the suggestions (saved earlier) stay visible and removable.
  const offered = [
    ...tags.filter((tag) => !suggestions.some((s) => same(s.name, tag))).map((name) => ({ name, count: 0 })),
    ...suggestions.filter((s) => !channelName || !same(s.name, channelName)),
  ];
  const shown = cover?.url || savedCoverUrl;

  function toggle(name: string) {
    onTagsChange(tags.some((tag) => same(tag, name)) ? tags.filter((tag) => !same(tag, name)) : [...tags, name]);
  }

  async function choose(file: File | undefined) {
    if (!file) return;
    setError("");
    if (file.size > MAX_COVER_BYTES) {
      setError("Cover art must be 10 MB or smaller.");
      return;
    }
    setBusy(true);
    try {
      const staged = await api.stageRadioCover(file);
      if (cover?.url) URL.revokeObjectURL(cover.url);
      onCoverChange({ id: staged.id, name: file.name, url: URL.createObjectURL(file) });
    } catch (cause) {
      setError(friendlyError(cause));
    } finally {
      setBusy(false);
      if (picker.current) picker.current.value = "";
    }
  }

  return (
    <>
      <fieldset className="space-y-1.5">
        <legend>Mixcloud tags · {(channelName ? 1 : 0) + tags.length} of {MAX_SHOW_TAGS}</legend>
        <div className="flex flex-wrap gap-1.5">
          {channelName && <span className={`${tagChip} border-accent bg-accent/15 text-text`}
            title="The channel name is always sent as the first tag.">{channelName}</span>}
          {offered.map(({ name, count }) => {
            const on = tags.some((tag) => same(tag, name));
            return (
              <button key={name} type="button" aria-pressed={on} disabled={!on && tags.length >= slots}
                className={`${tagChip} ${on ? "border-accent bg-accent/15 text-text" : "border-border text-muted enabled:hover:text-text"}`}
                onClick={() => toggle(name)}>
                {name}{count > 0 && <span className="text-faint">· {count}</span>}
              </button>
            );
          })}
        </div>
        {offered.length === 0 && <p>No published genres for these tracks, so there are no genre tags to suggest.</p>}
        {suggestions.length > 0 && <p className="text-faint">Most common genres in this playlist, with the number of tracks.
          {tags.length >= slots && " Five tags is Mixcloud’s limit: deselect one to choose another."}</p>}
      </fieldset>
      <div className="space-y-1.5">
        <span id="radio-cover-label">Cover art</span>
        <div className="flex flex-wrap items-center gap-3">
          {shown && <img src={shown} alt="Cover art preview" className="size-16 rounded border border-border object-cover" />}
          <input ref={picker} type="file" accept="image/jpeg,image/png" className="sr-only" aria-labelledby="radio-cover-label"
            onChange={(e) => void choose(e.target.files?.[0])} />
          <button type="button" className={btnGhost} disabled={busy} onClick={() => picker.current?.click()}>
            {busy ? "Reading image…" : shown ? "Replace image" : "Choose image"}
          </button>
          {shown && <button type="button" className={btnGhost} disabled={busy} onClick={() => {
            if (cover?.url) URL.revokeObjectURL(cover.url);
            onCoverChange(null);
          }}>Remove</button>}
        </div>
        {cover && <p className="wrap-anywhere">{cover.name}</p>}
        {!shown && <p className="text-faint">JPEG or PNG, up to 10 MB. Square images suit Mixcloud best.</p>}
        {error && <p role="alert" className="text-warn">{error}</p>}
      </div>
    </>
  );
}
