import { expect, test } from "@playwright/test";
import type { SeedTrack } from "../src/lib/types";

const browserName = process.env.PW_BROWSER === "webkit" ? "webkit" : "chromium";

test.use({
  browserName,
  viewport: { width: 390, height: 670 },
  hasTouch: true,
  isMobile: browserName === "chromium",
});

function seed(number: number): SeedTrack {
  return {
    track_id: `seed-${number}`,
    title: `Seed ${number} with a long recording title`,
    artist: "Artist with a long name",
    album: "An extended album title reserved for the original release",
    genres: ["dream pop", "psychedelic folk", "indie pop", "slowcore", "country pop", "alternative country"],
    duration_ms: 200000,
    file_path: `/${number}.flac`,
  };
}

test("a long seed list scrolls and Generate stays tappable with the audio player open", async ({ page }, testInfo) => {
  const staged = Array.from({ length: 14 }, (_, index) => seed(index + 1));
  const next = seed(15);
  await page.addInitScript((tracks) => {
    localStorage.setItem("pg_mode", JSON.stringify("seeds"));
    localStorage.setItem("pg_seed_tracks", JSON.stringify(tracks));
  }, staged);
  await page.route("**/api/tracks/search?**", (route) =>
    route.fulfill({ json: { items: [next], has_more: false } }));
  await page.route("**/api/audio/**", (route) => route.fulfill({ status: 404, body: "" }));
  await page.goto("/");

  const generate = page.getByTestId("generate-playlist");
  const editor = page.getByTestId("generate-scroll");
  const rows = page.getByTestId("seed-row");
  const search = page.getByTestId("seed-search-input");
  await expect(rows).toHaveCount(staged.length);
  await expect(generate).toBeInViewport({ ratio: 1 });
  const actionHeight = (await generate.boundingBox())!.height;
  expect(actionHeight).toBeGreaterThanOrEqual(44);
  await expect.poll(() => editor.evaluate((el) => el.scrollHeight - el.clientHeight)).toBeGreaterThan(0);
  expect(await editor.evaluate((el) => getComputedStyle(el).overflowY)).toBe("auto");
  expect(await editor.evaluate((el) => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1);
  expect(await search.evaluate((el) => parseFloat(getComputedStyle(el).fontSize))).toBeGreaterThanOrEqual(16);
  await page.screenshot({ path: testInfo.outputPath("many-seeds.png") });
  await page.setViewportSize({ width: 320, height: 600 });
  await expect(generate).toBeInViewport({ ratio: 1 });
  expect(await editor.evaluate((el) => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1);
  const header = page.getByRole("banner");
  const modeTab = (await header.getByRole("button", { name: "generate", exact: true }).boundingBox())!;
  const restart = (await header.getByRole("button", { name: "Restart MixArc" }).boundingBox())!;
  expect(Math.abs(restart.y - modeTab.y)).toBeLessThanOrEqual(2);

  await editor.evaluate((el) => { el.scrollTop = el.scrollHeight; });
  await expect(rows.last().getByText(staged.at(-1)!.title)).toBeInViewport();
  await expect(search).toBeInViewport({ ratio: 1 });
  await expect(generate).toBeInViewport({ ratio: 1 });
  await rows.last().getByRole("button", { name: /remove seed/i }).tap();
  await expect(rows).toHaveCount(staged.length - 1);

  await search.fill("seed 15");
  await page.getByRole("button", { name: /Seed 15 with a long recording title/ }).tap();
  await expect(rows).toHaveCount(staged.length);
  await editor.evaluate((el) => { el.scrollTop = el.scrollHeight; });
  await rows.last().getByRole("button", { name: /play seed 15/i }).tap();
  const player = page.getByTestId("mini-player");
  await expect(player).toBeInViewport({ ratio: 1 });
  await expect(generate).toBeInViewport({ ratio: 1 });
  expect((await generate.boundingBox())!.y + actionHeight).toBeLessThanOrEqual((await player.boundingBox())!.y);
  await page.screenshot({ path: testInfo.outputPath("seeds-with-player.png") });

  const submission = page.waitForRequest((request) =>
    request.url().endsWith("/api/generate") && request.method() === "POST");
  await generate.tap();
  const body = (await submission).postDataJSON();
  const selected = [...staged.slice(0, -1), next];
  expect(body.seed_track_ids).toEqual(selected.map((track) => track.track_id));
  expect(body.seed_tracks).toEqual(selected.map((track) => `${track.title} - ${track.artist}`));
  await expect(page.getByTestId("track-table")).toBeVisible();
  await expect(generate).toBeHidden();
  await page.getByTestId("controls-summary-open").tap();
  await expect(rows).toHaveCount(staged.length);
  await page.getByRole("button", { name: "Back to playlist" }).tap();
  await expect(page.getByTestId("track-table")).toBeVisible();
});
