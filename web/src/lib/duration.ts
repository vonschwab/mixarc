/** Milliseconds as minutes:seconds ("4:05"); null when the length is unknown. */
export function formatDuration(duration: number | null | undefined): string | null {
  const seconds = duration == null ? null : Math.round(duration / 1000);
  return seconds == null ? null : `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}
