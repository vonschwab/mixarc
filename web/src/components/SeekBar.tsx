const fmtTime = (s: number) => {
  if (!Number.isFinite(s)) return "0:00";
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  return `${m}:${sec.toString().padStart(2, "0")}`;
};

export function PlayTime({ elapsed, duration }: { elapsed: number; duration: number }) {
  return (
    <span className="text-faint text-2xs font-mono whitespace-nowrap">
      {fmtTime(elapsed)} / {fmtTime(duration)}
    </span>
  );
}

/** Click-to-seek progress line. Padded hit area around the 2px visual track (discipline T1). */
export function SeekBar({ elapsed, duration, onSeek, testId }: {
  elapsed: number;
  duration: number;
  onSeek: (fraction: number) => void;
  testId: string;
}) {
  return (
    <div
      data-testid={testId}
      className="py-2 cursor-pointer"
      onClick={(e) => {
        if (!duration) return;
        const rect = e.currentTarget.getBoundingClientRect();
        onSeek((e.clientX - rect.left) / rect.width);
      }}
    >
      <div className="h-0.5 bg-border rounded">
        <div className="h-full bg-accent rounded" style={{ width: `${duration ? (elapsed / duration) * 100 : 0}%` }} />
      </div>
    </div>
  );
}
