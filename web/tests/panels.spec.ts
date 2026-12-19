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

// ---- Seeds as a section (Task 5) ------------------------------------------------------------

function seed(number: number) {
  return {
    track_id: `seed-${number}`,
    title: `Seed ${number} with a long recording title that cannot fit on one line`,
    artist: "Artist with a long name",
    album: "An extended album title reserved for the original release",
    genres: ["dream pop", "psychedelic folk", "indie pop", "slowcore", "country pop", "alternative country"],
    duration_ms: 200000,
    file_path: `/${number}.flac`,
  };
}

const LONG_PLAYLIST = {
  ...PLAYLIST,
  name: "Seeds mix",
  track_count: 30,
  job_id: "j-seeds",
  tracks: Array.from({ length: 30 }, (_, position) => ({
    position, rating_key: `s${position}`, artist: `Artist ${position}`, title: `Song ${position}`, album: "Album",
    duration_ms: 200000, file_path: `/m/${position}.flac`, genres: ["slowcore"],
  })),
};

const SEARCH_RESULTS = Array.from({ length: 6 }, (_, i) => ({
  ...seed(100 + i), title: `Result ${i + 1}`, artist: "Searched Artist",
}));

async function openSeedsMode(page: Page, extra: Record<string, unknown> = {}) {
  await page.addInitScript(([playlist, seeds, extras]) => {
    localStorage.setItem("pg_current_playlist", JSON.stringify(playlist));
    localStorage.setItem("pg_mode", JSON.stringify("seeds"));
    localStorage.setItem("pg_seed_tracks", JSON.stringify(seeds));
    for (const [k, v] of Object.entries(extras as Record<string, unknown>)) localStorage.setItem(k, JSON.stringify(v));
  }, [LONG_PLAYLIST, Array.from({ length: 8 }, (_, i) => seed(i + 1)), extra] as const);
  await page.route("**/api/tracks/search?**", (route) =>
    route.fulfill({ json: { items: SEARCH_RESULTS, has_more: false } }));
  await page.route("**/api/audio/**", (route) => route.fulfill({ status: 404, body: "" }));
  await page.goto("/");
  await expect(page.getByTestId("section-seeds")).toBeVisible();
  await expect(page.getByTestId("seed-row")).toHaveCount(8);
}

for (const width of [1024, 1280, 1920]) {
  test(`every seed row is one line, the same height, at ${width} wide`, async ({ page }) => {
    await page.setViewportSize({ width, height: 1000 });
    await openSeedsMode(page);
    const heights = await page.getByTestId("seed-row").evaluateAll((rows) =>
      rows.map((r) => Math.round(r.getBoundingClientRect().height * 10) / 10));
    expect(new Set(heights).size, heights.join(",")).toBe(1);
    expect(heights[0]).toBeLessThanOrEqual(36);
    // Nothing inside a row wrapped onto a second line: every child sits within the row's own height.
    const wrapped = await page.getByTestId("seed-row").evaluateAll((rows) =>
      rows.filter((r) => r.scrollHeight > r.clientHeight + 1).length);
    expect(wrapped).toBe(0);
  });
}

test("Seeds scrolls inside its own body and the track list stays on screen", async ({ page }, testInfo) => {
  await openSeedsMode(page);
  const body = page.getByTestId("body-seeds");
  expect(await body.evaluate((el) => el.scrollHeight > el.clientHeight)).toBe(true);
  expect(await page.getByTestId("centre-stack").evaluate((el) => el.scrollHeight <= el.clientHeight + 1)).toBe(true);
  expect(await page.evaluate(() => document.documentElement.scrollHeight <= window.innerHeight + 1)).toBe(true);
  await expect(page.getByTestId("track-table").locator("tbody tr").first()).toBeInViewport({ ratio: 1 });
  await page.screenshot({ path: testInfo.outputPath("seeds-open.png") });
});

test("folding Seeds hides the rows and hands the height to the track list", async ({ page }, testInfo) => {
  await openSeedsMode(page);
  const tracksBox = () => page.getByTestId("track-table").evaluate((el) => el.closest<HTMLElement>(".overflow-auto")!.clientHeight);
  const before = await tracksBox();
  const seedsBefore = (await page.getByTestId("body-seeds").boundingBox())!.height;
  const toggle = page.getByTestId("fold-seeds");
  await toggle.click();
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await expect(page.getByTestId("seed-row").first()).toBeHidden();
  await expect(page.getByTestId("resize-seeds")).toHaveCount(0);
  await expect(page.getByTestId("seed-search-input")).toBeVisible();
  await expect(page.getByTestId("fold-seeds")).toContainText("8 seeds");
  const after = await tracksBox();
  // The body (about 166 px) and the 8 px bar go to the track list, within a few pixels.
  expect(Math.abs(after - before - (seedsBefore + 8))).toBeLessThanOrEqual(6);
  await page.screenshot({ path: testInfo.outputPath("seeds-folded.png") });
  await toggle.click();
  await expect(page.getByTestId("seed-row").first()).toBeVisible();
});

for (const width of [1400, 1024]) test(`the seed search list opens fully over what is below, Seeds open and folded, at ${width}`, async ({ page }, testInfo) => {
  await page.setViewportSize({ width, height: 1000 });
  await openSeedsMode(page);
  for (const folded of [false, true]) {
    if (folded) await page.getByTestId("fold-seeds").click();
    const input = page.getByTestId("seed-search-input");
    await input.fill("");
    await input.fill("res");
    const list = input.locator("xpath=following-sibling::ul");
    await expect(list).toBeVisible();
    await expect(list.getByRole("listitem").first()).toBeVisible();
    const verdict = await list.evaluate((ul) => {
      const box = ul.getBoundingClientRect();
      const inside = box.left >= 0 && box.right <= window.innerWidth && box.bottom <= window.innerHeight;
      const stack = document.querySelector('[data-testid="centre-stack"]')!.getBoundingClientRect();
      const withinStack = box.left >= stack.left - 0.5 && box.right <= stack.right + 0.5;
      const visible = [...ul.querySelectorAll("li")].filter((li) => {
        const r = li.getBoundingClientRect();
        return r.top >= box.top && r.bottom <= box.bottom + 0.5;
      });
      const covered = visible.filter((li) => {
        const r = li.getBoundingClientRect();
        const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
        return !(hit && ul.contains(hit));
      }).length;
      return { inside, withinStack, visible: visible.length, covered };
    });
    expect(verdict, `folded=${folded}`).toMatchObject({ inside: true, withinStack: true, covered: 0 });
    expect(verdict.visible).toBeGreaterThanOrEqual(3);
    await page.screenshot({ path: testInfo.outputPath(`seed-search-${folded ? "folded" : "open"}-${width}.png`) });
    // Picking a result adds it as a seed even with the section folded.
    if (folded) {
      await list.getByRole("button").first().click();
      await expect(list).toHaveCount(0);
      await expect(page.getByTestId("fold-seeds")).toContainText("9 seeds");
    }
  }
});

test("the drag bar and the arrow keys resize Seeds, and the height is remembered", async ({ page }) => {
  await openSeedsMode(page);
  const body = page.getByTestId("body-seeds");
  const height = async () => Math.round((await body.boundingBox())!.height);
  const start = await height();
  const bar = page.getByTestId("resize-seeds");
  await bar.focus();
  await page.keyboard.press("ArrowDown");
  await expect.poll(height).toBe(start + 16);
  await page.keyboard.press("ArrowUp");
  await page.keyboard.press("ArrowUp");
  await expect.poll(height).toBe(start - 16);
  const box = (await bar.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2 + 40, { steps: 5 });
  await page.mouse.up();
  await expect.poll(height).toBe(start + 24);
  await page.reload();
  await expect(page.getByTestId("section-seeds")).toBeVisible();
  await expect.poll(height).toBe(start + 24);
  // The bar's 16 px target does not swallow a click meant for the fold button above the body.
  await page.getByTestId("fold-seeds").click();
  await expect(page.getByTestId("fold-seeds")).toHaveAttribute("aria-expanded", "false");
});

test("a short window keeps the track list and scrolls the column instead of squeezing it", async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 640 });
  await openSeedsMode(page, { pg_centre_layout: { seedsH: 400, mapH: 224 } });
  const stack = page.getByTestId("centre-stack");
  // Seeds was asked for 400 px but is fitted down; it never goes under its 72 px minimum.
  expect((await page.getByTestId("body-seeds").boundingBox())!.height).toBeGreaterThanOrEqual(72);
  // Whatever the fit, the first track can be brought on screen.
  await page.getByTestId("track-table").locator("tbody tr").first().scrollIntoViewIfNeeded();
  await expect(page.getByTestId("track-table").locator("tbody tr").first()).toBeInViewport();
  expect(await stack.evaluate((el) => getComputedStyle(el).overflowY)).toBe("auto");
});
