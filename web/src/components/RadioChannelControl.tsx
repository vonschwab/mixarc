import * as Dialog from "@radix-ui/react-dialog";
import { useEffect, useId, useState } from "react";
import { api } from "../lib/api";
import { friendlyError } from "../lib/errors";
import { localDateStamp } from "../lib/playlistName";
import { DEFAULT_RADIO_RULES } from "../lib/radioRules";
import type { RadioChannel, RadioEpisode, RadioEpisodeDetail, RadioRules } from "../lib/types";
import { btnCompact, btnGhost, btnPrimary, toolbarLabel } from "../lib/ui";

const inputClass = "w-full min-w-0 rounded border border-border bg-well px-2 py-1.5 text-xs text-text pointer-coarse:min-h-11";
const numberClass = "w-16 rounded border border-border bg-well px-2 py-1 text-xs text-text pointer-coarse:min-h-11";
const checkRow = "flex items-center gap-2 pointer-coarse:min-h-11";

interface Props {
  value: string;
  onChange: (id: string) => void;
  selectClass: string;
  /** Called after a channel's rules or finalized history change. */
  onHistoryChange?: () => void;
  /** Reports the selected channel's name (null when none is selected or the list has not loaded). */
  onNameChange?: (name: string | null) => void;
}

export function RadioChannelControl({ value, onChange, selectClass, onHistoryChange, onNameChange }: Props) {
  const id = useId();
  const [channels, setChannels] = useState<RadioChannel[]>([]);
  const [open, setOpen] = useState(false);
  const [archiveChannel, setArchiveChannel] = useState("");
  const [name, setName] = useState("");
  const [title, setTitle] = useState("");
  const [date, setDate] = useState("");
  const [tracklist, setTracklist] = useState("");
  const [airDates, setAirDates] = useState<Record<string, string>>({});
  const [archive, setArchive] = useState<{ channel: string; rows: RadioEpisode[] } | { channel: string; error: string }>();
  const [revision, setRevision] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [channelError, setChannelError] = useState("");
  // Rules being edited, per channel, until they are saved.
  const [rulesDraft, setRulesDraft] = useState<{ channel: string; rules: RadioRules }>();
  const [episodeDetail, setEpisodeDetail] = useState<RadioEpisodeDetail | { id: string; error: string }>();
  const [removing, setRemoving] = useState("");

  useEffect(() => {
    let active = true;
    void api.radioChannels().then(({ channels: list = [] }) => {
      if (active) setChannels(list);
    }).catch((cause: unknown) => { if (active) setChannelError(friendlyError(cause)); });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!open || !archiveChannel) return;
    let active = true;
    void api.radioArchive(archiveChannel).then(({ episodes: rows }) => {
      if (active) setArchive({ channel: archiveChannel, rows });
    }).catch((cause: unknown) => {
      if (active) setArchive({ channel: archiveChannel, error: friendlyError(cause) });
    });
    return () => { active = false; };
  }, [open, archiveChannel, revision]);

  async function apply(action: () => Promise<void>) {
    setBusy(true);
    setError("");
    try { await action(); } catch (cause) { setError(friendlyError(cause)); }
    finally { setBusy(false); }
  }

  const selected = channels.find((channel) => channel.id === value);
  const selectedName = selected?.name ?? null;
  useEffect(() => { onNameChange?.(selectedName); }, [selectedName, onNameChange]);
  const savedRules = channels.find((channel) => channel.id === archiveChannel)?.rules ?? DEFAULT_RADIO_RULES;
  const rules = rulesDraft?.channel === archiveChannel ? rulesDraft.rules : savedRules;
  const rulesDirty = JSON.stringify(rules) !== JSON.stringify(savedRules);
  const rulesValid = rules.artist_cooldown_episodes >= 1 && rules.artist_cooldown_episodes <= 12
    && rules.track_cooldown_days >= 1 && rules.track_cooldown_days <= 3650;
  const editRules = (change: Partial<RadioRules>) => setRulesDraft({ channel: archiveChannel, rules: { ...rules, ...change } });
  const changed = () => {
    setRevision((n) => n + 1);
    onHistoryChange?.();
  };
  const currentArchive = archive?.channel === archiveChannel ? archive : undefined;
  const rows = currentArchive && "rows" in currentArchive ? currentArchive.rows : undefined;
  const archiveError = currentArchive && "error" in currentArchive ? currentArchive.error : undefined;
  const options = <>
    {value && !selected && <option value={value}>Saved Radio channel</option>}
    {channels.map(({ id, name: label }) => <option key={id} value={id}>{label}</option>)}
  </>;

  return (
    <div className="flex w-full min-w-0 items-center gap-2 @md:w-auto">
      <label htmlFor={id} className={toolbarLabel}>Radio channel</label>
      <select id={id} title={selected?.name} className={`${selectClass} w-0 min-w-0 flex-1 truncate pointer-coarse:min-h-11 @md:w-40 @md:flex-none`}
        value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">No channel</option>
        {options}
      </select>
      <Dialog.Root open={open} onOpenChange={(next) => {
        if (next) {
          setArchiveChannel(value);
          setArchive(undefined);
          setError("");
        }
        setOpen(next);
      }}>
        <Dialog.Trigger className={btnCompact} aria-label="Manage radio archives">Archives</Dialog.Trigger>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
          <Dialog.Content className="fixed left-1/2 top-1/2 z-50 flex max-h-[85dvh] w-[500px] max-w-[92vw] -translate-x-1/2 -translate-y-1/2 flex-col rounded-lg border border-border bg-panel shadow-2xl">
            <header className="shrink-0 border-b border-border px-4 py-3 sm:px-5">
              <Dialog.Title className="text-sm font-semibold text-text">Radio archives</Dialog.Title>
            </header>
            <div className="min-h-0 space-y-4 overflow-y-auto overscroll-contain px-4 py-4 text-xs text-muted sm:px-5">
              <Dialog.Description>Each channel keeps its own history and rules. Only episodes you mark as aired count; generating a playlist never adds to the history.</Dialog.Description>
              {channelError && <p role="alert" className="text-warn">{channelError}</p>}
              <label className="block space-y-1">Channel archive
                <select className={`${inputClass} truncate`} value={archiveChannel} disabled={busy} onChange={(e) => {
                  setArchive(undefined);
                  setError("");
                  setArchiveChannel(e.target.value);
                }}>
                  <option value="">Choose a channel</option>
                  {options}
                </select>
              </label>
              {archiveChannel && <>
                <form className="space-y-1.5 border-t border-border pt-3" aria-label="Programming rules" onSubmit={(e) => {
                  e.preventDefault();
                  void apply(async () => {
                    const saved = await api.saveRadioRules(archiveChannel, rules);
                    setChannels((list) => list.map((channel) => channel.id === archiveChannel ? { ...channel, rules: saved } : channel));
                    setRulesDraft(undefined);
                    changed();
                  });
                }}>
                  <h3 className="font-medium text-text">Programming rules</h3>
                  <label className={checkRow}>
                    <input type="checkbox" checked={rules.artist_rotation_enabled}
                      onChange={(e) => editRules({ artist_rotation_enabled: e.target.checked })} />
                    Artist rotation
                  </label>
                  <label className="flex flex-wrap items-center gap-2 pl-5">Rest artists for the previous
                    <input type="number" min={1} max={12} className={numberClass} aria-label="Artist cooldown in episodes"
                      disabled={!rules.artist_rotation_enabled} value={rules.artist_cooldown_episodes}
                      onChange={(e) => editRules({ artist_cooldown_episodes: Number(e.target.value) })} />
                    episodes
                  </label>
                  <label className={checkRow}>
                    <input type="checkbox" checked={rules.track_cooldown_enabled}
                      onChange={(e) => editRules({ track_cooldown_enabled: e.target.checked })} />
                    Track cooldown
                  </label>
                  <label className="flex flex-wrap items-center gap-2 pl-5">A track can air again after
                    <input type="number" min={1} max={3650} className={numberClass} aria-label="Track cooldown in days"
                      disabled={!rules.track_cooldown_enabled} value={rules.track_cooldown_days}
                      onChange={(e) => editRules({ track_cooldown_days: Number(e.target.value) })} />
                    days
                  </label>
                  <label className={checkRow}>
                    <input type="checkbox" checked={rules.allow_seed_overrides}
                      onChange={(e) => editRules({ allow_seed_overrides: e.target.checked })} />
                    Allow explicit seed overrides (with a warning)
                  </label>
                  <button className={btnPrimary} disabled={busy || !rulesDirty || !rulesValid}>Save rules</button>
                </form>
                <h3 className="border-t border-border pt-3 font-medium text-text">Episode history</h3>
                {archiveError ? <p role="alert" className="text-warn">{archiveError}</p> : rows?.length ? <ul className="max-h-64 space-y-2 overflow-y-auto">
                  {rows.map((row) => <li key={row.id} className="border-b border-border pb-2">
                    <div className="font-medium wrap-anywhere text-text">
                      {row.number ? `Episode ${String(row.number).padStart(3, "0")} · ` : ""}{row.title}
                    </div>
                    <div>{row.aired_on ?? row.created_on} · {row.track_count} tracks
                      {row.status === "pending" ? " · Air date unconfirmed" : row.status === "draft" ? " · Draft" : ""}
                    </div>
                    {row.has_playlist && <a className="text-accent underline"
                      href={`/api/export/radio/jobs/${row.id}/playlist`}>Download M3U8</a>}
                    {row.url && <a className="ml-2 text-accent underline" href={row.url}
                      target="_blank" rel="noreferrer">Open on Mixcloud</a>}
                    {(row.status === "pending" || (row.status === "draft" && row.has_playlist)) &&
                    <div className="mt-1 flex flex-wrap gap-2">
                      <label>Air date <input type="date" className="bg-panel2 text-text" max={localDateStamp()}
                        value={airDates[row.id] ?? localDateStamp()}
                        onChange={(e) => setAirDates((dates) => ({ ...dates, [row.id]: e.target.value }))} /></label>
                      {(row.status === "pending" ? [true, false] : [true]).map((aired) =>
                        <button type="button" key={String(aired)} className={btnGhost} disabled={busy}
                        onClick={() => void apply(async () => {
                          const day = airDates[row.id] || localDateStamp();
                          if (row.status === "draft") await api.archiveRadioJob(row.id, day);
                          else await api.resolveRadioEpisode(archiveChannel, row.id, aired, aired ? day : undefined);
                          changed();
                        })}>{aired ? "Confirm it aired" : "Confirm it did not air"}</button>)}
                    </div>}
                    {row.status === "aired" && <div className="mt-1 flex flex-wrap items-center gap-2">
                      <button type="button" className={btnGhost} aria-expanded={episodeDetail?.id === row.id}
                        onClick={() => {
                          if (episodeDetail?.id === row.id) { setEpisodeDetail(undefined); return; }
                          void api.radioEpisode(archiveChannel, row.id).then(setEpisodeDetail)
                            .catch((cause: unknown) => setEpisodeDetail({ id: row.id, error: friendlyError(cause) }));
                        }}>{episodeDetail?.id === row.id ? "Hide tracklist" : "Tracklist"}</button>
                      <label>Air date <input type="date" className="bg-panel2 text-text pointer-coarse:min-h-11" max={localDateStamp()}
                        value={airDates[row.id] ?? row.aired_on ?? ""}
                        onChange={(e) => setAirDates((dates) => ({ ...dates, [row.id]: e.target.value }))} /></label>
                      {airDates[row.id] && airDates[row.id] !== row.aired_on && <button type="button" className={btnGhost}
                        disabled={busy} onClick={() => void apply(async () => {
                          await api.correctRadioEpisode(archiveChannel, row.id, airDates[row.id]);
                          changed();
                        })}>Save date</button>}
                      {removing === row.id ? <>
                        <button type="button" className={btnGhost} disabled={busy} onClick={() => void apply(async () => {
                          await api.removeRadioEpisode(archiveChannel, row.id);
                          setRemoving("");
                          changed();
                        })}>Confirm: remove from history</button>
                        <button type="button" className={btnGhost} onClick={() => setRemoving("")}>Keep</button>
                      </> : <button type="button" className={btnGhost} disabled={busy}
                        onClick={() => setRemoving(row.id)}>Remove from history</button>}
                    </div>}
                    {episodeDetail?.id === row.id && ("error" in episodeDetail
                      ? <p role="alert" className="text-warn">{episodeDetail.error}</p>
                      : <ol className="mt-1 list-decimal space-y-0.5 pl-5">
                        {episodeDetail.tracks.map((track) => <li key={track.position} className="wrap-anywhere">
                          {track.artist} – {track.title}
                          {track.seed ? " · seed" : ""}{track.overrides.length ? " · override" : ""}
                        </li>)}
                      </ol>)}
                  </li>)}
                </ul> : <p role="status">{rows ? "This channel’s archive is empty." : "Loading episode archive…"}</p>}
                <form className="space-y-2 border-t border-border pt-3" onSubmit={(e) => {
                  e.preventDefault();
                  void apply(async () => {
                    await api.importRadioEpisode(archiveChannel, { title: title.trim(), aired_on: date, tracklist });
                    setTitle("");
                    setDate("");
                    setTracklist("");
                    changed();
                  });
                }}>
                  <h3 className="font-medium text-text">Import a past episode</h3>
                  <div className="grid gap-2 min-[400px]:grid-cols-2">
                    <label>Episode title<input className={inputClass} value={title} maxLength={250}
                      onChange={(e) => setTitle(e.target.value)} /></label>
                    <label>Air date<input className={inputClass} type="date" value={date}
                      onChange={(e) => setDate(e.target.value)} /></label>
                  </div>
                  <label className="block">Tracklist
                    <textarea className={inputClass} rows={4} value={tracklist} maxLength={100_000}
                      placeholder="Artist - Song - 00:00:00" onChange={(e) => setTracklist(e.target.value)} />
                  </label>
                  <button className={btnPrimary} disabled={busy || !title.trim() || !date || !tracklist.trim()}>Import episode</button>
                </form>
              </>}
              <form className="flex flex-wrap items-end gap-2 border-t border-border pt-3" onSubmit={(e) => {
                e.preventDefault();
                void apply(async () => {
                  const channel = await api.createRadioChannel(name.trim());
                  setChannels((list) => [...list, { ...channel, rules: DEFAULT_RADIO_RULES }].sort((a, b) => a.name.localeCompare(b.name)));
                  setArchive(undefined);
                  setArchiveChannel(channel.id);
                  setName("");
                });
              }}>
                <label className="min-w-0 flex-[1_1_10rem] space-y-1">New channel name
                  <input className={inputClass} value={name} maxLength={100} onChange={(e) => setName(e.target.value)} />
                </label>
                <button className={btnPrimary} disabled={busy || !name.trim()}>Create channel</button>
              </form>
              {error && <p role="alert" className="text-warn">{error}</p>}
            </div>
            <footer className="flex shrink-0 justify-end rounded-b-lg border-t border-border bg-panel2 px-4 py-3 sm:px-5">
              <Dialog.Close className={btnGhost}>Close</Dialog.Close>
            </footer>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </div>
  );
}
