import { defineConfig } from "@playwright/test";
import { resolve } from "path";
import { fileURLToPath } from "url";
import { playwrightHome } from "./playwright.home";

const __dirname = fileURLToPath(new URL(".", import.meta.url));

const repoRoot = resolve(__dirname, "..").replace(/\\/g, "/");
const webDir = __dirname.replace(/\\/g, "/").replace(/\/$/, "");
// On Windows, python3 may not exist; use python
const pythonCmd = process.platform === "win32" ? "python" : "python3";
const fakePath = `${repoRoot}/tests/fixtures/fake_worker.py`;
const workerCmd = `${pythonCmd} "${fakePath}"`;
// Every store the app writes (saved playlists, replacement memory, radio history, exports)
// goes to a scratch home, never the listener's data/.
const mixarcHome = playwrightHome(repoRoot, "main");
// A second server whose fake worker returns six-track playlists (interior slots to replace).
// The tidal specs on the main server expect the two-track default, so it is not changed there.
const longHome = playwrightHome(repoRoot, "long");
const longPort = 8773;
const serverScript = `${repoRoot}/tools/serve_web.py`;

const LONG_SPECS = /saved-playlists\.spec\.ts/;

export default defineConfig({
  testDir: "./tests",
  timeout: 30000,
  // Serialize: every spec shares ONE backend (single fake-worker process + global
  // job registry). Parallel workers cause CPU contention (timeout flakes) and
  // cross-test state bleed (a generate in one spec leaves a playlist the next
  // spec sees). One worker makes the suite deterministic against the shared server.
  workers: 1,
  fullyParallel: false,
  use: { baseURL: "http://127.0.0.1:8771" },
  projects: [
    { name: "main", testIgnore: LONG_SPECS },
    { name: "long-playlist", testMatch: LONG_SPECS, use: { baseURL: `http://127.0.0.1:${longPort}` } },
  ],
  webServer: [
    {
      // npm --prefix runs the build from the web/ directory; python serves from repo root
      // serve_web now builds by default; this spec already builds explicitly above,
      // so pass --no-build to avoid a redundant second build.
      command: `npm --prefix "${webDir}" run build && ${pythonCmd} "${serverScript}" --port 8771 --no-browser --no-build`,
      url: "http://127.0.0.1:8771/api/health",
      timeout: 120000,
      reuseExistingServer: false,
      env: { PG_WEB_WORKER_CMD: workerCmd, MIXARC_HOME: mixarcHome },
      cwd: repoRoot,
    },
    {
      command: `${pythonCmd} "${serverScript}" --port ${longPort} --no-browser --no-build`,
      url: `http://127.0.0.1:${longPort}/api/health`,
      timeout: 120000,
      reuseExistingServer: false,
      env: { PG_WEB_WORKER_CMD: workerCmd, MIXARC_HOME: longHome, FAKE_WORKER_PLAYLIST_TRACKS: "6" },
      cwd: repoRoot,
    },
  ],
});
