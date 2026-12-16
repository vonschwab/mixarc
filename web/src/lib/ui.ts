// Shared className recipes for the small set of recurring control kinds
// (dialog footer buttons, tool-run buttons, genre chips). One definition per
// kind so token/spacing tweaks land in a single place (discipline: reuse-first).

export const btnPrimary =
  "bg-accent text-bg font-semibold text-xs px-3.5 py-1.5 pointer-coarse:min-h-11 rounded disabled:opacity-50";

// Secondary action. The label is full-contrast so an enabled button never reads as
// greyed out next to no primary; only a disabled one is dimmed (2026-12-14).
export const btnGhost =
  "border border-border text-text text-xs px-3.5 py-1.5 pointer-coarse:min-h-11 rounded enabled:hover:border-muted enabled:hover:bg-border/40 disabled:opacity-50 disabled:cursor-not-allowed";

export const btnCompact =
  "border border-border text-muted hover:text-text text-xs px-2.5 py-[3px] pointer-coarse:min-h-11 rounded whitespace-nowrap disabled:opacity-50";

// Small action under a list row (restore, remove, re-run): 24px tall on a mouse
// (WCAG 2.5.8 floor), 44px on touch. Tones only recolor the label and border.
export const btnRow =
  "inline-flex items-center justify-center border text-xs px-2 min-h-6 pointer-coarse:min-h-11 pointer-coarse:px-3 rounded whitespace-nowrap disabled:opacity-40";
export const btnRowNeutral = `${btnRow} border-border text-muted enabled:hover:text-text`;
export const btnRowAccent = `${btnRow} border-accent/30 text-accent`;
export const btnRowDanger = `${btnRow} border-danger/30 text-danger`;

export const toolbarLabel = "text-2xs uppercase tracking-[.08em] text-faint font-medium whitespace-nowrap select-none";

export const chip =
  "text-2xs bg-chip text-chipText px-1.5 py-0.5 rounded-full shrink-0 whitespace-nowrap";

// Two-state toggle button (aria-pressed). The pressed state also carries a heavier
// weight and a leading check mark in the label, so it never rests on color alone.
export const btnToggle =
  "inline-flex items-center justify-center gap-1 border text-xs rounded whitespace-nowrap";
export const btnToggleOff = "border-border text-muted enabled:hover:text-text enabled:hover:border-muted";
export const btnToggleOn = "border-accent bg-accent/15 text-accent font-semibold";
