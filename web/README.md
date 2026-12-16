# MixArc web front-end

React 19, TypeScript, Vite and Tailwind 4. The FastAPI app in `src/playlist_web/` serves the built
bundle from `web/dist` and talks to the worker process over NDJSON; this folder holds only the
browser code. For how the layers are wired, see the `web-gui` skill
(`.claude/skills/web-gui/SKILL.md`); for layout, touch-target and token rules, see
[`docs/UI_UX_DISCIPLINE.md`](../docs/UI_UX_DISCIPLINE.md).

## Commands

Run from the repository root.

| Command | What it does |
|---|---|
| `python tools/serve_web.py` | Builds `web/dist`, starts the server (port 8770) and opens the browser. `--no-build` skips the build, `--port N` changes the port. |
| `npm --prefix web run dev` | Vite dev server on 5173 with hot reload. It proxies `/api` and `/ws` to a server already running on 8770. |
| `npm --prefix web run build` | Type-check (`tsc -b`) and build into `web/dist`. |
| `npm --prefix web test` | Vitest unit and component tests (`src/**/*.test.ts(x)`). |
| `npm --prefix web run test:e2e` | Playwright specs in `web/tests/`. It builds, then serves on port 8771 against the fake worker in `tests/fixtures/fake_worker.py`. |
| `npm --prefix web run lint` | ESLint. |

The served GUI runs `web/dist`, not the source: an edit under `web/src/` is invisible until the
bundle is rebuilt.

## Layout

- `src/App.tsx` mounts the Generate and Tools tabs and holds the restore and reconcile state.
- `src/components/` holds the panels and dialogs; `GenerateControls.tsx` has the mode dials and the
  One Each and Instrumental checkboxes, and `SeedTrackSection.tsx` has the First / Last seed-lock
  buttons.
- `src/lib/` holds the API client (`api.ts`), the WebSocket client (`ws.ts`), shared types and the
  small pure helpers (`oneEach.ts`, `seedLocks.ts`, `playlistEdit.ts`).
- `tests/` holds the Playwright specs, including the mobile screenshot sweep
  (`mobile-audit.spec.ts`, output under `web/test-results/`).
