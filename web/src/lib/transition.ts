// One scale for transition scores wherever they are shown (diagnostics, replace dialog).
export function transitionColor(score: number): string {
  if (score >= 0.6) return "var(--color-accent)";
  if (score >= 0.4) return "var(--color-warn)";
  return "var(--color-danger)";
}

export function fmtScore(score: number | null | undefined): string {
  return typeof score === "number" ? score.toFixed(2) : "—";
}
