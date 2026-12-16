import { readFile } from "node:fs/promises";
import { expect, test, type Page } from "@playwright/test";
import type { JobOut, TidalConfirmRequest, TidalPreviewRequest, TidalPreviewRow } from "../src/lib/types";

const tidal = "/api/export/tidal";
const sundown = { id: "44", title: "Sundown", artist: "Acetone", album: "Cindy", duration_ms: 200000 };
test.use({ browserName: process.env.PW_BROWSER === "webkit" ? "webkit" : "chromium" });

async function generate(page: Page) {
  await page.goto("/");
  await page.getByTestId("seed-input").fill("Acetone");
  await page.getByRole("button", { name: /Generate/ }).click();
  await expect(page.getByTestId("track-table")).toBeVisible();
}

test("previews and confirms the edited order, including repeats, then recovers a partial export", async ({ page }, testInfo) => {
  await page.route(/\/api\/jobs\/[^/?]+$/, async (route) => {
    const response = await route.fetch();
    if (!response.ok()) return route.fulfill({ response });
    const job = await response.json() as JobOut;
    if (job.playlist) {
      const [first, last] = job.playlist.tracks;
      job.playlist.tracks = [
        first,
        { ...last, rating_key: "k2", title: "Replace me", file_path: "/2.flac" },
        last,
        { ...last, rating_key: "k3", title: "Outage", file_path: "/3.flac" },
        { ...last, rating_key: "k4", title: "Unknown", file_path: "/4.flac" },
        first,
      ].map((track, position) => ({ ...track, position }));
      job.playlist.track_count = job.playlist.tracks.length;
    }
    await route.fulfill({ response, json: job });
  });
  const alternative = { ...sundown, id: "56", title: "Taxi", version: "Live", artist: "Mazzy Star" };
  const rows: TidalPreviewRow[] = [
    { position: 1, track_id: "k0", title: "Sundown", artist: "Acetone", status: "matched", match: sundown },
    { position: 2, track_id: "k9", title: "Fall Like Rain", artist: "Acetone", status: "matched", match: { ...sundown, id: "89", title: "Fall Like Rain" } },
    { position: 3, track_id: "k1", title: "Taxi", artist: "Mazzy Star", status: "ambiguous", local_album: "Local album", local_duration_ms: 200000, candidates: [alternative, { ...alternative, id: "57", version: "Demo" }] },
    { position: 4, track_id: "k3", title: "Outage", artist: "Mazzy Star", status: "unavailable" },
    { position: 5, track_id: "k4", title: "Unknown", artist: "Mazzy Star", status: "ambiguous", candidates: [{ ...alternative, id: "58", title: "Unknown" }] },
    { position: 6, track_id: "k0", title: "Sundown", artist: "Acetone", status: "matched", match: sundown },
  ];
  const confirms: TidalConfirmRequest[] = [];
  const previews: TidalPreviewRequest[] = [];
  await page.route(tidal + "/status", (route) => route.fulfill({ json: { configured: true, connected: true } }));
  await page.route(tidal + "/preview", (route) => {
    const request = route.request().postDataJSON() as TidalPreviewRequest;
    previews.push(request);
    return route.fulfill({ json: {
      preview_id: `preview-${previews.length}`, title: request.title, visibility: "unlisted", can_choose_versions: true, rows,
    } });
  });
  await page.route(tidal + "/confirm", (route) => {
    const request = route.request().postDataJSON() as TidalConfirmRequest;
    confirms.push(request);
    if (confirms.length === 1) return route.abort("connectionreset");
    return route.fulfill({ json: {
      status: "partial", playlist_url: "https://tidal.com/browse/playlist/example",
      message: "TIDAL skipped one confirmed track.",
      rows: rows.map((row) => {
        const choice = request.choices?.find((choice) => choice.position === row.position);
        const match = row.candidates?.find((candidate) => candidate.id === choice?.recording_id);
        return {
          ...row,
          ...(match && { status: "matched", match, chosen_by_user: true }),
          export_status: row.position === 6 ? "skipped" : row.status === "matched" || match ? "added" : "excluded",
        };
      }),
    } });
  });

  await generate(page);
  await page.getByText("Replace me", { exact: true }).click({ button: "right" });
  await page.getByRole("menuitem", { name: "Replace this track…" }).click();
  await page.getByRole("button", { name: "Fall Like Rain", exact: true }).click();
  await page.getByRole("button", { name: "Replace", exact: true }).click();
  await expect(page.getByTestId("track-table")).toContainText("Fall Like Rain");

  await page.getByTestId("export-tidal").click();
  const dialog = page.getByRole("dialog", { name: "Export to TIDAL" });
  await dialog.getByRole("button", { name: "Preview matches" }).click();
  const trackIds = ["k0", "k9", "k1", "k3", "k4", "k0"];
  await expect(dialog.getByText("3 of 6 tracks will be added", { exact: false })).toBeVisible();
  expect(previews[0].track_ids).toEqual(trackIds);
  await expect(dialog.getByRole("listitem").nth(0)).toContainText("Sundown");
  await expect(dialog.getByRole("listitem").nth(1)).toContainText("Fall Like Rain");
  const ambiguous = dialog.getByRole("listitem").nth(2);
  await expect(ambiguous).toContainText("Ambiguous version");
  await expect(dialog.getByRole("listitem").nth(3)).toContainText("Lookup unavailable");
  const singleCandidate = dialog.getByRole("listitem").nth(4);
  await expect(singleCandidate.getByText("Review match", { exact: true })).toBeVisible();
  await expect(singleCandidate.getByText("Review TIDAL match", { exact: true })).toBeVisible();
  await expect(dialog.getByRole("listitem").nth(5)).toContainText("Sundown");
  await expect(dialog.getByText("Anyone with the link", { exact: false })).toBeVisible();
  const attribution = dialog.getByRole("link", { name: "Open TIDAL", exact: true });
  await expect(attribution).toHaveAttribute("href", "https://tidal.com/");
  await expect.poll(() => attribution.getByRole("img").evaluate((logo: HTMLImageElement) => logo.naturalWidth)).toBe(753);
  expect(confirms).toHaveLength(0);

  await page.setViewportSize({ width: 390, height: 844 });
  const create = dialog.getByRole("button", { name: "Create on TIDAL" });
  await ambiguous.getByText("Choose TIDAL version").click();
  await expect(ambiguous.getByText("Local release · Local album · 3:20")).toBeVisible();
  const live = ambiguous.getByRole("radio", { name: /Taxi · Live/ });
  const demo = ambiguous.getByRole("radio", { name: /Taxi · Demo/ });
  const skip = ambiguous.getByRole("radio", { name: "Skip this track" });
  await expect(live).toBeVisible();
  await expect(skip).toBeChecked();
  await demo.check();
  await expect(dialog.getByText("4 of 6 tracks will be added", { exact: false })).toBeVisible();
  await skip.check();
  await expect(dialog.getByText("3 of 6 tracks will be added", { exact: false })).toBeVisible();
  await live.check();
  await expect(ambiguous.getByText("Version chosen", { exact: true })).toBeVisible();
  expect(confirms).toHaveLength(0);
  expect((await live.locator("..").boundingBox())?.height).toBeGreaterThanOrEqual(44);
  await expect(create).toBeInViewport();
  expect((await create.boundingBox())?.height).toBeGreaterThanOrEqual(44);
  expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(1);
  await dialog.screenshot({ path: testInfo.outputPath("tidal-preview-mobile.png") });

  await dialog.getByRole("textbox", { name: "Playlist name" }).fill("Edited mix");
  await expect(dialog.getByRole("button", { name: "Create on TIDAL" })).toHaveCount(0);
  await dialog.getByRole("button", { name: "Preview matches" }).click();
  await ambiguous.getByText("Choose TIDAL version").click();
  await expect(skip).toBeChecked();
  await demo.check();
  await dialog.getByRole("button", { name: "Create on TIDAL" }).evaluate((button: HTMLButtonElement) => {
    button.click();
    button.click();
  });
  await expect(dialog.getByRole("button", { name: "Resume export" })).toBeEnabled();
  expect(confirms).toEqual([{
    preview_id: "preview-2", title: "Edited mix", track_ids: trackIds,
    choices: [{ position: 3, recording_id: "57" }],
  }]);

  await page.reload();
  await page.getByTestId("export-tidal").click();
  await expect(dialog.getByRole("button", { name: "Preview matches" })).toBeEnabled();
  await expect(dialog.getByRole("button", { name: "Resume export" })).toHaveCount(0);
  await dialog.getByText("Previous exports to review", { exact: true }).click();
  await dialog.getByRole("button", { name: "Review export · Edited mix" }).click();
  expect(confirms).toHaveLength(1);
  await dialog.getByRole("button", { name: "Resume export" }).click();
  await expect(dialog.getByText("Export partially completed")).toBeVisible();
  await expect(dialog.getByRole("link", { name: "Open playlist on TIDAL" })).toHaveAttribute("href", "https://tidal.com/browse/playlist/example");
  await expect(ambiguous).toContainText("Version chosen");
  await expect(ambiguous).toContainText("Taxi · Demo");
  await expect(dialog.getByRole("listitem").nth(5)).toContainText("Skipped by TIDAL");
  expect(confirms).toEqual([confirms[0], confirms[0]]);
});

test("a completed receipt does not replace the current playlist export", async ({ page }) => {
  const oldTrack = { position: 1, track_id: "old-track", title: "Need You", artist: "Sam Evian", status: "matched" };
  await page.addInitScript((track) => {
    sessionStorage.setItem("mixarc_tidal_export_attempt", JSON.stringify({
      request: { preview_id: "completed-export", title: "Previous mix", track_ids: [track.track_id] },
      rows: [track], result: { status: "complete", rows: [{ ...track, export_status: "added" }] },
    }));
  }, oldTrack);
  const rows: TidalPreviewRow[] = [
    { position: 1, track_id: "k0", title: "Sundown", artist: "Acetone", status: "matched", match: sundown },
    { position: 2, track_id: "k1", title: "Taxi", artist: "Mazzy Star", status: "missing" },
  ];
  const previews: TidalPreviewRequest[] = [];
  const confirms: TidalConfirmRequest[] = [];
  await page.route(tidal + "/status", (route) => route.fulfill({ json: { configured: true, connected: true } }));
  await page.route(tidal + "/preview", (route) => {
    const body = route.request().postDataJSON() as TidalPreviewRequest;
    previews.push(body);
    return route.fulfill({ json: { preview_id: "current-export", title: body.title, visibility: "unlisted", rows } });
  });
  await page.route(tidal + "/confirm", (route) => {
    confirms.push(route.request().postDataJSON() as TidalConfirmRequest);
    return route.fulfill({ json: { status: "complete", rows: rows.map((row) => ({
      ...row, export_status: row.status === "matched" ? "added" : "excluded",
    })) } });
  });

  await generate(page);
  await page.getByTestId("export-tidal").click();
  const dialog = page.getByRole("dialog", { name: "Export to TIDAL" });
  await expect(dialog.getByRole("textbox", { name: "Playlist name" })).not.toHaveValue("Previous mix");
  await expect(dialog.getByText("Need You", { exact: false })).toHaveCount(0);
  await dialog.getByRole("button", { name: "Preview matches" }).click();
  await expect(dialog.getByRole("listitem").first()).toContainText("Sundown");
  expect(previews[0].track_ids).toEqual(["k0", "k1"]);
  expect(confirms).toHaveLength(0);

  await dialog.getByRole("button", { name: "Create on TIDAL" }).click();
  await expect(dialog.getByText("Export complete", { exact: true })).toBeVisible();
  expect(confirms).toEqual([{ ...previews[0], preview_id: "current-export" }]);
  await dialog.getByRole("button", { name: "Close", exact: true }).click();
  await page.getByTestId("export-tidal").click();
  await expect(dialog.getByRole("button", { name: "Preview matches" })).toBeEnabled();
  await expect(dialog.getByText("Export complete", { exact: true })).toHaveCount(0);
  expect(confirms).toHaveLength(1);
});

test("connects again after authorization expires and keeps M3U8 and Plex available", async ({ page }) => {
  let connected = false;
  let previews = 0;
  await page.route(tidal + "/status", (route) => route.fulfill({ json: { configured: true, connected } }));
  await page.route(tidal + "/connect", (route) => {
    connected = true;
    return route.fulfill({ json: { authorization_url: "/?tidal=connected" } });
  });
  await page.route(tidal + "/preview", (route) => {
    if (++previews === 1) {
      connected = false;
      return route.fulfill({ status: 401, json: { detail: "Authorization expired" } });
    }
    return route.fulfill({ json: { title: "Mix", preview_id: "no-matches", visibility: "unlisted", rows: [
      { position: 1, track_id: "k0", title: "Sundown", artist: "Acetone", status: "missing" },
      { position: 2, track_id: "k1", title: "Taxi", artist: "Mazzy Star", status: "unavailable" },
    ] } });
  });
  let plexBody: { tracks: { rating_key: string }[] } | undefined;
  await page.route("/api/export/plex", async (route) => {
    plexBody = route.request().postDataJSON();
    await route.fulfill({ json: {
      ok: true, playlist_key: "fixture", matched: 2, total: 2, unmatched: [], replaced: false, warnings: [],
    } });
  });

  await generate(page);
  await page.getByTestId("export-m3u8").click();
  const [download] = await Promise.all([page.waitForEvent("download"), page.getByTestId("m3u8-download").click()]);
  expect(await readFile(await download.path(), "utf8")).toMatch(/Sundown[\s\S]+\/0\.flac[\s\S]+Taxi[\s\S]+\/1\.flac/);
  await page.getByTestId("export-plex").click();
  const plex = page.getByRole("dialog", { name: "Export to Plex" });
  await plex.getByRole("button", { name: "Export", exact: true }).click();
  await expect(plex.getByText("Exported all 2 tracks to Plex", { exact: false })).toBeVisible();
  expect(plexBody?.tracks.map((track) => track.rating_key)).toEqual(["k0", "k1"]);
  await plex.getByRole("button", { name: "Close", exact: true }).click();

  await page.getByTestId("export-tidal").click();
  const dialog = page.getByRole("dialog", { name: "Export to TIDAL" });
  await dialog.getByRole("button", { name: "Connect TIDAL" }).click();
  await dialog.getByRole("button", { name: "Preview matches" }).click();
  await expect(dialog.getByText("Reconnect TIDAL to continue.")).toBeVisible();
  await dialog.getByRole("button", { name: "Connect TIDAL" }).click();
  await dialog.getByRole("button", { name: "Preview matches" }).click();
  await expect(dialog.getByText("No confident matches", { exact: false })).toBeVisible();
  await expect(dialog.getByRole("button", { name: "Create on TIDAL" })).toBeDisabled();

  await page.goto("/?tidal=error");
  await expect(dialog.getByRole("alert")).toContainText("Your previous account is still connected.");
  await expect(dialog.getByRole("button", { name: "Reconnect TIDAL" })).toBeEnabled();
});
