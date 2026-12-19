import type { RelaxationEntry } from "../lib/types";

interface RelaxationNoticeProps {
  relaxations: RelaxationEntry[];
  /** The owner hides the notice (and stops counting it); this component keeps no state of its own. */
  onDismiss?: () => void;
}

export function RelaxationNotice({ relaxations, onDismiss }: RelaxationNoticeProps) {
  if (!relaxations || relaxations.length === 0) return null;

  const hasInvariant = relaxations.some((r) => r.severity === "invariant");

  return (
    <div
      className={`flex items-start gap-2 px-3 py-2 border-b border-border text-xs ${
        hasInvariant
          ? "bg-warn/10 text-warn"
          : "bg-info/10 text-info"
      }`}
    >
      <span className="mt-0.5 shrink-0">{hasInvariant ? "⚠" : "ℹ"}</span>
      <div className="flex-1">
        {relaxations.map((r, i) => (
          <div key={i}>
            <span className="font-semibold">Relaxed to fit:</span>{" "}
            {r.bridge} — dropped {r.relaxed.join(", ")}
            {r.severity === "invariant" && (
              <span className="ml-1 text-warn font-semibold">[invariant]</span>
            )}
          </div>
        ))}
      </div>
      <button
        onClick={onDismiss}
        aria-label="Dismiss"
        className="shrink-0 text-muted hover:text-text leading-none"
      >
        ✕
      </button>
    </div>
  );
}
