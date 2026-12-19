import { expect, test, type Page } from "@playwright/test";

// Desktop centre column: Settings folds to a reminder line (Task 4 of the centre-column panels).

test.use({ viewport: { width: 1400, height: 1000 } });

const ARTISTS = Array.from({ length: 12 }, (_, i) => `Acetone Number ${i + 1}`);

const PLAYLIST = {
  name: "Acetone — mix",
  track_count: 3,
  job_id: "j-panels",
  tracks: ["Sundown", "Taxi", "Cindy"].map((title, position) => ({
    position, rating_key: `t${position}`, artist: "Acetone", title, album: "York Blvd",
    duration_ms: 200000, file_path: `/m/${position}.flac`, genres: ["slowcore"],
  })),
  metrics: {},
};

async function openWithPlaylist(page: Page) {
  await page.addInitScript((playlist) => {
    localStorage.setItem("pg_current_playlist", JSON.stringify(playlist));
    localStorage.setItem("pg_mode", JSON.stringify("artist"));
  }, PLAYLIST);
  await page.route("**/api/autocomplete?**", (route) =>
    route.fulfill({ json: { items: ARTISTS, has_more: false } }));
  await page.goto("/");
  await expect(page.getByTestId("fold-settings")).toBeVisible();
}

// The suggestion list must be on screen and its last visible item must be the topmost thing at
// its own centre, i.e. nothing below (the track list, the stats) paints over it.
async function expectSuggestionsOnTop(page: Page) {
  const input = page.getByTestId("seed-input");
  await input.fill("");
  await input.fill("ace");
  const list = input.locator("xpath=following-sibling::ul");
  await expect(list).toBeVisible();
  await expect(list.getByRole("listitem").first()).toBeVisible();
  const result = await list.evaluate((ul) => {
    const box = ul.getBoundingClientRect();
    const items = [...ul.querySelectorAll("li")];
    const lastVisible = items.filter((li) => {
      const r = li.getBoundingClientRect();
      return r.top >= box.top && r.bottom <= box.bottom + 0.5;
    }).pop();
    if (!lastVisible) return { ok: false, why: "no visible item" };
    const r = lastVisible.getBoundingClientRect();
    const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    return { ok: !!hit && ul.contains(hit), why: hit ? `${hit.tagName}.${hit.className}` : "nothing there" };
  });
  expect(result, result.why).toEqual({ ok: true, why: expect.any(String) });
}

test("the artist suggestions open over the sections below, folded and open", async ({ page }, testInfo) => {
  await openWithPlaylist(page);
  const toggle = page.getByTestId("fold-settings");
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await expect(page.getByTestId("settings-summary")).toBeVisible();
  for (const id of ["settings-row-radio", "settings-row-artist", "settings-row-freshness"]) {
    await expect(page.getByTestId(id)).toBeHidden();
  }
  await expect(page.getByTestId("track-table")).toBeVisible();

  await expectSuggestionsOnTop(page);
  await page.screenshot({ path: testInfo.outputPath("settings-folded-suggestions.png") });
  await page.getByTestId("seed-input").fill("");
  await page.screenshot({ path: testInfo.outputPath("settings-folded.png") });

  await toggle.click();
  await expect(toggle).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByTestId("settings-summary")).toHaveCount(0);
  for (const id of ["settings-row-radio", "settings-row-artist", "settings-row-freshness"]) {
    await expect(page.getByTestId(id)).toBeVisible();
  }
  await page.screenshot({ path: testInfo.outputPath("settings-open.png") });
  await expectSuggestionsOnTop(page);
  await page.screenshot({ path: testInfo.outputPath("settings-open-suggestions.png") });

  // Both fold controls are real targets: at least 24 px tall on a mouse.
  expect((await toggle.boundingBox())!.height).toBeGreaterThanOrEqual(24);
});

test("the changed tag follows the request that made the playlist", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("seed-input").fill("Acetone");
  await page.getByRole("button", { name: /Generate/ }).click();
  await expect(page.getByTestId("track-table")).toBeVisible({ timeout: 15000 });
  // Same controls as the request: nothing to warn about, and the server's filled-in copy of
  // the request must not read as a difference.
  await expect(page.getByTestId("settings-changed")).toHaveCount(0);
  await page.getByRole("button", { name: "Free" }).click();
  await expect(page.getByTestId("settings-changed")).toHaveText("Changed since this playlist");
  await page.getByRole("button", { name: "Natural" }).click();
  await expect(page.getByTestId("settings-changed")).toHaveCount(0);
});
