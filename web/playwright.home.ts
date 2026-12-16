import { mkdirSync, mkdtempSync, readdirSync, rmSync, statSync, writeFileSync } from "fs";
import { tmpdir } from "os";
import { join } from "path";

/**
 * A throwaway MixArc home for the Playwright server (via MIXARC_HOME).
 *
 * Without it the server resolves the repo checkout as its home and the specs write
 * the listener's real stores (saved playlists, replacement memory, radio history)
 * under data/. The scratch home holds only what the server needs to start: a
 * config pointing the READ-ONLY library database at the checkout's, an empty music
 * folder, and an empty data/ for every store the app creates.
 *
 * The folder is made once per run and `name`: the first config load creates it and
 * exports its path in the environment, so every later load in this run (and the
 * workers) reuses it. Servers that must not share stores use different names.
 */
export function playwrightHome(repoRoot: string, name = "main"): string {
  const variable = `MIXARC_PW_HOME_${name.toUpperCase()}`;
  const existing = process.env[variable];
  if (existing) return existing;

  // Best-effort sweep of homes left by earlier runs.
  const stale = Date.now() - 24 * 3600 * 1000;
  for (const name of readdirSync(tmpdir())) {
    if (!name.startsWith("mixarc-pw-home-")) continue;
    try {
      const path = join(tmpdir(), name);
      if (statSync(path).mtimeMs < stale) rmSync(path, { recursive: true, force: true });
    } catch { /* in use or already gone */ }
  }

  const home = mkdtempSync(join(tmpdir(), `mixarc-pw-home-${name}-`));
  mkdirSync(join(home, "data"));
  mkdirSync(join(home, "music"));
  const posix = (p: string) => p.replace(/\\/g, "/");
  writeFileSync(
    join(home, "config.yaml"),
    `library:\n  music_directory: ${posix(join(home, "music"))}\n  database_path: ${posix(repoRoot)}/data/metadata.db\n`,
  );
  process.env[variable] = home;
  return home;
}
