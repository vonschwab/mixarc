import { useEffect, useRef } from "react";

export function LogPanel({
  lines,
  emptyMessage = "Logs stream here during generation.",
}: {
  lines: string[];
  emptyMessage?: string;
}) {
  const end = useRef<HTMLDivElement>(null);
  const latestLine = lines[lines.length - 1];
  useEffect(() => { end.current?.scrollIntoView(); }, [lines.length, latestLine]);
  return (
    <div className="h-full overflow-auto px-3 py-2 font-mono text-2xs leading-relaxed text-faint" data-testid="log-panel">
      {lines.length === 0 && (
        <div className="py-6 text-center font-sans">{emptyMessage}</div>
      )}
      {lines.map((l, i) => (
        <div key={i} className={l.startsWith("ERROR") ? "text-danger" : l.startsWith("WARNING") ? "text-warn" : ""}>{l}</div>
      ))}
      <div ref={end} />
    </div>
  );
}
