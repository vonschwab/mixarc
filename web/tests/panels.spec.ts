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

async function openSeedsMode(page: Page, extra: Record<string, unknown> = {}, stored: unknown = LONG_PLAYLIST) {
  await page.addInitScript(([playlist, seeds, extras]) => {
    localStorage.setItem("pg_current_playlist", JSON.stringify(playlist));
    localStorage.setItem("pg_mode", JSON.stringify("seeds"));
    localStorage.setItem("pg_seed_tracks", JSON.stringify(seeds));
    for (const [k, v] of Object.entries(extras as Record<string, unknown>)) localStorage.setItem(k, JSON.stringify(v));
  }, [stored, Array.from({ length: 8 }, (_, i) => seed(i + 1)), extra] as const);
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

// ---- Tracks as a section, and the short window (Task 6) --------------------------------------

const heightOf = async (page: Page, id: string) => Math.round((await page.getByTestId(id).boundingBox())!.height);

// The centre column is the stack's parent: Settings above, the stack under it.
const column = (page: Page) => page.getByTestId("centre-stack").locator("xpath=..");

const scrollsSideways = (page: Page) =>
  page.evaluate(() => {
    const wide = (el: Element | null) => !!el && el.scrollWidth > el.clientWidth;
    const stack = document.querySelector('[data-testid="centre-stack"]');
    return {
      page: wide(document.documentElement),
      stack: wide(stack),
      column: wide(stack?.parentElement ?? null),
    };
  });

test("everything open: the first track is on screen and each scroll area scrolls alone", async ({ page }, testInfo) => {
  await openSeedsMode(page);
  await expect(page.getByTestId("track-table").locator("tbody tr").first()).toBeInViewport({ ratio: 1 });
  expect(await page.evaluate(() => document.documentElement.scrollHeight <= window.innerHeight + 1), "the page scrolls").toBe(true);
  expect(await column(page).evaluate((el) => el.scrollHeight <= el.clientHeight + 1), "the column scrolls").toBe(true);
  expect(await page.getByTestId("centre-stack").evaluate((el) => el.scrollHeight <= el.clientHeight + 1), "the stack scrolls").toBe(true);

  const seeds = page.getByTestId("body-seeds");
  const tracks = page.getByTestId("tracks-scroll");
  expect(await seeds.evaluate((el) => el.scrollHeight > el.clientHeight), "Seeds has more rows than room").toBe(true);
  expect(await tracks.evaluate((el) => el.scrollHeight > el.clientHeight), "Tracks has more rows than room").toBe(true);
  const top = (id: string) => page.getByTestId(id).evaluate((el) => el.scrollTop);

  await tracks.evaluate((el) => { el.scrollTop = 300; });
  expect(await top("tracks-scroll")).toBeGreaterThan(0);
  expect(await top("body-seeds")).toBe(0);
  await tracks.evaluate((el) => { el.scrollTop = 0; });
  await seeds.evaluate((el) => { el.scrollTop = 60; });
  expect(await top("body-seeds")).toBeGreaterThan(0);
  expect(await top("tracks-scroll")).toBe(0);
  await seeds.evaluate((el) => { el.scrollTop = 0; });

  // Scrolled to the bottom, the column header is still pinned to the top of the scroll area.
  await tracks.evaluate((el) => { el.scrollTop = el.scrollHeight; });
  const pinned = await tracks.evaluate((el) => {
    const th = el.querySelector("thead th");
    return th ? Math.round(th.getBoundingClientRect().top - el.getBoundingClientRect().top) : null;
  });
  expect(pinned).toBe(0);
  await expect(page.getByTestId("track-table").locator("thead th").nth(2)).toBeInViewport({ ratio: 1 });
  await page.screenshot({ path: testInfo.outputPath("tracks-open.png") });
});

test("dragging Seeds down as far as it goes leaves Tracks its 96 px and nothing overflows", async ({ page }) => {
  await openSeedsMode(page);
  const bar = (await page.getByTestId("resize-seeds").boundingBox())!;
  await page.mouse.move(bar.x + bar.width / 2, bar.y + bar.height / 2);
  await page.mouse.down();
  await page.mouse.move(bar.x + bar.width / 2, bar.y + bar.height / 2 + 2000, { steps: 10 });
  await page.mouse.up();
  await expect.poll(() => heightOf(page, "body-tracks")).toBeGreaterThanOrEqual(95);
  expect(await heightOf(page, "body-tracks")).toBeLessThanOrEqual(97);
  expect(await page.getByTestId("centre-stack").evaluate((el) => el.scrollHeight <= el.clientHeight + 1)).toBe(true);
  expect(await page.evaluate(() => document.documentElement.scrollHeight <= window.innerHeight + 1)).toBe(true);
});

test("the keyboard folds Tracks and resizes Seeds", async ({ page }) => {
  await openSeedsMode(page);
  const fold = page.getByTestId("fold-tracks");
  await fold.focus();
  await page.keyboard.press("Enter");
  await expect(fold).toHaveAttribute("aria-expanded", "false");
  await page.keyboard.press("Enter");
  await expect(fold).toHaveAttribute("aria-expanded", "true");

  const start = await heightOf(page, "body-seeds");
  await page.getByTestId("resize-seeds").focus();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("ArrowDown");
  await expect.poll(() => heightOf(page, "body-seeds")).toBe(start + 32);
});

test("a click on the top edge of the Tracks header folds it and does not start a drag", async ({ page }) => {
  await openSeedsMode(page);
  const before = await heightOf(page, "body-seeds");
  // y = 1 sits inside the 4 px the drag bar's target reaches over this header.
  await page.getByTestId("fold-tracks").click({ position: { x: 24, y: 1 } });
  await expect(page.getByTestId("fold-tracks")).toHaveAttribute("aria-expanded", "false");
  expect(await heightOf(page, "body-seeds")).toBe(before);
});

test("folding Tracks leaves empty space under its header and does not stretch Seeds", async ({ page }) => {
  await openSeedsMode(page);
  const before = await heightOf(page, "body-seeds");
  await page.getByTestId("fold-tracks").click();
  await expect(page.getByTestId("body-tracks")).toBeHidden();
  expect(await heightOf(page, "body-seeds")).toBe(before);
  const stack = (await page.getByTestId("centre-stack").boundingBox())!;
  const header = (await page.getByTestId("section-tracks").boundingBox())!;
  expect(header.y + header.height).toBeLessThan(stack.y + stack.height - 100);
  // Seeds may still be dragged down into that space.
  const bar = (await page.getByTestId("resize-seeds").boundingBox())!;
  await page.mouse.move(bar.x + bar.width / 2, bar.y + bar.height / 2);
  await page.mouse.down();
  await page.mouse.move(bar.x + bar.width / 2, bar.y + bar.height / 2 + 2000, { steps: 10 });
  await page.mouse.up();
  await expect.poll(() => heightOf(page, "body-seeds")).toBeGreaterThan(before + 100);
  expect(await page.getByTestId("centre-stack").evaluate((el) => el.scrollHeight <= el.clientHeight + 1)).toBe(true);
});

test("with every section folded the headers stack from the top with no gap", async ({ page }, testInfo) => {
  await openSeedsMode(page);
  await page.getByTestId("fold-seeds").click();
  await page.getByTestId("fold-map").click();
  await page.getByTestId("fold-tracks").click();
  await expect(page.getByTestId("fold-seeds")).toHaveAttribute("aria-expanded", "false");
  await expect(page.getByTestId("fold-map")).toHaveAttribute("aria-expanded", "false");
  await expect(page.getByTestId("fold-tracks")).toHaveAttribute("aria-expanded", "false");
  const stack = (await page.getByTestId("centre-stack").boundingBox())!;
  const seeds = (await page.getByTestId("section-seeds").boundingBox())!;
  const map = (await page.getByTestId("section-map").boundingBox())!;
  const tracks = (await page.getByTestId("section-tracks").boundingBox())!;
  expect(Math.abs(seeds.y - stack.y)).toBeLessThanOrEqual(2);
  expect(Math.abs(map.y - (seeds.y + seeds.height))).toBeLessThanOrEqual(2);
  expect(Math.abs(tracks.y - (map.y + map.height))).toBeLessThanOrEqual(2);
  await page.screenshot({ path: testInfo.outputPath("all-folded.png") });
});

test("after a reload every height and fold is as it was left", async ({ page }) => {
  await openSeedsMode(page);
  const start = await heightOf(page, "body-seeds");
  await page.getByTestId("resize-seeds").focus();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("ArrowDown");
  await expect.poll(() => heightOf(page, "body-seeds")).toBe(start + 32);
  await page.reload();
  await expect(page.getByTestId("section-seeds")).toBeVisible();
  await expect.poll(() => heightOf(page, "body-seeds")).toBe(start + 32);
  await expect(page.getByTestId("fold-tracks")).toHaveAttribute("aria-expanded", "true");

  await page.getByTestId("fold-tracks").click();
  await page.getByTestId("fold-seeds").click();
  await page.reload();
  await expect(page.getByTestId("section-seeds")).toBeVisible();
  await expect(page.getByTestId("fold-tracks")).toHaveAttribute("aria-expanded", "false");
  await expect(page.getByTestId("fold-seeds")).toHaveAttribute("aria-expanded", "false");
  // Opened again, Seeds is the height it was left at.
  await page.getByTestId("fold-seeds").click();
  await expect.poll(() => heightOf(page, "body-seeds")).toBe(start + 32);
});

test("a window too short for everything: Generate stays reachable, every body keeps its minimum, and the stack scrolls to the rest", async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 1024, height: 600 });
  await openSeedsMode(page);
  await page.getByTestId("fold-settings").click();
  await expect(page.getByTestId("fold-settings")).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByTestId("generate-playlist")).toBeInViewport({ ratio: 1 });
  expect(await heightOf(page, "body-tracks")).toBeGreaterThanOrEqual(96);
  // Map gives way first and Seeds next, each never under its minimum (120 and 72 px).
  expect(await heightOf(page, "body-map")).toBeGreaterThanOrEqual(120);
  expect(await heightOf(page, "body-map")).toBeLessThan(224);
  expect(await heightOf(page, "body-seeds")).toBeGreaterThanOrEqual(72);
  expect(await heightOf(page, "body-seeds")).toBeLessThan(166);
  expect(await scrollsSideways(page)).toEqual({ page: false, stack: false, column: false });
  expect(await page.evaluate(() => document.documentElement.scrollHeight <= window.innerHeight + 1), "the page scrolls").toBe(true);
  // What no longer fits scrolls inside the stack, and its end can be reached: Tracks ends at the stack's edge.
  const stack = page.getByTestId("centre-stack");
  await stack.evaluate((el) => { el.scrollTop = el.scrollHeight; });
  const stackBox = (await stack.boundingBox())!;
  const tracksBox = (await page.getByTestId("section-tracks").boundingBox())!;
  expect(tracksBox.y + tracksBox.height).toBeLessThanOrEqual(stackBox.y + stackBox.height + 1);
  await page.screenshot({ path: testInfo.outputPath("short-window.png") });
});

test("a window shorter still: the stack and the column scroll instead of cutting anything off", async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 1024, height: 420 });
  await openSeedsMode(page);
  await page.getByTestId("fold-settings").click();
  await expect(page.getByTestId("generate-playlist")).toBeInViewport({ ratio: 1 });
  expect(await heightOf(page, "body-tracks")).toBeGreaterThanOrEqual(96);
  expect(await heightOf(page, "body-seeds")).toBeGreaterThanOrEqual(72);
  expect(await page.getByTestId("centre-stack").evaluate((el) => el.scrollHeight > el.clientHeight), "the stack scrolls").toBe(true);
  expect(await column(page).evaluate((el) => el.scrollHeight > el.clientHeight), "the column scrolls").toBe(true);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth)).toBe(true);
  expect(await page.evaluate(() => document.documentElement.scrollHeight <= window.innerHeight + 1), "the page scrolls").toBe(true);
  // Everything can be reached: scroll the column, then the stack, then the list to their ends.
  await column(page).evaluate((el) => { el.scrollTop = el.scrollHeight; });
  await page.getByTestId("centre-stack").evaluate((el) => { el.scrollTop = el.scrollHeight; });
  await page.getByTestId("tracks-scroll").evaluate((el) => { el.scrollTop = el.scrollHeight; });
  await expect(page.getByTestId("track-table").locator("tbody tr").last()).toBeInViewport();
  await page.screenshot({ path: testInfo.outputPath("shorter-window.png") });
});

for (const width of [1024, 1280, 1920]) {
  test(`nothing scrolls sideways at ${width} wide`, async ({ page }) => {
    await page.setViewportSize({ width, height: 1000 });
    await openSeedsMode(page);
    expect(await scrollsSideways(page)).toEqual({ page: false, stack: false, column: false });
    await page.getByTestId("fold-tracks").click();
    expect(await scrollsSideways(page)).toEqual({ page: false, stack: false, column: false });
  });
}

test("a playlist with a warning shows the mark on the folded Tracks header", async ({ page }, testInfo) => {
  const warned = { ...LONG_PLAYLIST, job_id: "j-warned", warnings: ["Artist gap broken between 4 and 6"] };
  await openSeedsMode(page, { pg_centre_layout: { seedsH: 166, mapH: 224, folded: { seeds: false, map: false, tracks: true } } }, warned);
  const mark = page.getByTestId("tracks-warnings");
  await expect(mark).toBeVisible();
  await expect(mark).toHaveText("⚠ 1");
  await expect(mark).toHaveAttribute("aria-label", "1 playlist warning");
  await page.screenshot({ path: testInfo.outputPath("tracks-folded-warning.png") });
  // Opened, the notice itself is there and the mark is gone.
  await page.getByTestId("fold-tracks").click();
  await expect(page.getByTestId("degraded-notice")).toBeVisible();
  await expect(mark).toHaveCount(0);
});

// ---- Tall notices above the list (Task 6 fix round 1) ----------------------------------------

const MANY_WARNINGS = Array.from({ length: 40 }, (_, i) =>
  `Warning ${i + 1}: the artist gap rule was broken between tracks ${i + 3} and ${i + 5}, and the per-artist cap was exceeded for an artist whose name is long enough to wrap onto a second line`);
const WARNED_PLAYLIST = { ...LONG_PLAYLIST, job_id: "j-notices", warnings: MANY_WARNINGS };

for (const [width, height, settingsOpen] of [[1400, 1000, false], [1024, 600, true]] as const) {
  test(`notices taller than half the Tracks body are capped and scroll alone, at ${width} x ${height}`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width, height });
    await openSeedsMode(page, {}, WARNED_PLAYLIST);
    if (settingsOpen) await page.getByTestId("fold-settings").click();
    const notices = page.getByTestId("tracks-notices");
    await expect(notices).toBeVisible();
    const body = await heightOf(page, "body-tracks");
    const cap = await heightOf(page, "tracks-notices");
    expect(cap, "the notices take no more than half the body").toBeLessThanOrEqual(Math.floor(body / 2) + 1);
    expect(await notices.evaluate((el) => el.scrollHeight > el.clientHeight), "the notices have their own scroll").toBe(true);
    // The list keeps room: at 96 px the body can give it about half (header plus a sliver of a row);
    // a whole row (69 px) does not fit under notices that are capped at half of 96, so the floor is 40 px.
    const list = await heightOf(page, "tracks-scroll");
    expect(list, "the track list is not squeezed out").toBeGreaterThanOrEqual(settingsOpen ? 40 : 120);
    expect(await page.getByTestId("tracks-scroll").evaluate((el) => el.scrollHeight > el.clientHeight), "the list scrolls").toBe(true);

    // Scrolling the list leaves the notices where they are.
    const before = await notices.evaluate((el) => ({ top: Math.round(el.getBoundingClientRect().top), scroll: el.scrollTop }));
    await page.getByTestId("tracks-scroll").evaluate((el) => { el.scrollTop = el.scrollHeight; });
    const after = await notices.evaluate((el) => ({ top: Math.round(el.getBoundingClientRect().top), scroll: el.scrollTop }));
    expect(after).toEqual(before);

    // Nothing is cut off without a scrollbar: the last warning can be scrolled to inside the wrapper.
    await notices.evaluate((el) => { el.scrollTop = el.scrollHeight; });
    const visible = await notices.evaluate((el) => {
      const last = [...el.querySelectorAll('[data-testid="degraded-notice"] .font-mono')].pop()!.getBoundingClientRect();
      const box = el.getBoundingClientRect();
      return last.top >= box.top - 1 && last.bottom <= box.bottom + 1;
    });
    expect(visible, "the last warning is reachable inside the notices").toBe(true);
    await notices.evaluate((el) => { el.scrollTop = 0; });
    await page.screenshot({ path: testInfo.outputPath(`tall-notices-${width}.png`) });
  });
}

// ---- The Map (Task 7) --------------------------------------------------------------------------

// A playlist as the worker now makes it: seeds flagged, energy per track, a handoff score per track.
function mappedPlaylist(count: number, seedEvery: number, over: { weak?: number[]; noEnergy?: number[]; job?: string; seeds?: number[] } = {}) {
  const seeds = new Set<number>(over.seeds ?? [0, count - 1]);
  if (!over.seeds) for (let p = seedEvery; p < count - 1; p += seedEvery) seeds.add(p);
  return {
    ...PLAYLIST,
    name: "Mapped mix",
    track_count: count,
    job_id: over.job ?? `j-map-${count}`,
    tracks: Array.from({ length: count }, (_, position) => ({
      position, rating_key: `m${position}`,
      artist: seeds.has(position) ? `Seed Artist ${position}` : `Artist ${position}`,
      title: `Song ${position}`, album: "Album", duration_ms: 200000, file_path: `/m/${position}.flac`, genres: ["slowcore"],
      is_seed: seeds.has(position),
      energy: over.noEnergy?.includes(position) ? null : Math.round(Math.sin(position / 3) * 110) / 100,
      transition_score: position === 0 ? null : over.weak?.includes(position) ? 0.35 + (position % 5) / 20 : 0.8 + (position % 7) / 50,
    })),
  };
}

const MAP_30 = mappedPlaylist(30, 5, { weak: [8, 17, 22], noEnergy: [13], seeds: [0, 5, 10, 16, 22, 29] });

const boxOf = (page: Page, testId: string) => page.getByTestId(testId).boundingBox().then((b) => b!);

// Where everything that could scroll sits: every ancestor of the track list up to the document
// (overflow:hidden ones too), the window, the app's top bar and the Map. Choosing a bridge may move
// the list's own scroll box and nothing else.
async function pageScroll(page: Page) {
  return page.evaluate(() => {
    const chain: string[] = [];
    let depth = 0;
    for (let el = document.querySelector('[data-testid="tracks-scroll"]')!.parentElement; el; el = el.parentElement, depth++) {
      chain.push(`${depth}:${el.tagName.toLowerCase()}${el.getAttribute("data-testid") ? `#${el.getAttribute("data-testid")}` : ""}=${el.scrollTop}`);
    }
    return {
      chain,
      scrollY: window.scrollY,
      scrollingElement: document.scrollingElement?.scrollTop ?? 0,
      topBar: document.querySelector("header")!.getBoundingClientRect().top,
      mapPlot: document.querySelector('[data-testid="map-plot"]')?.getBoundingClientRect().top ?? null,
    };
  });
}

// The row is fully visible inside the track list's scroll box and not behind the pinned header.
async function expectRowBelowPinnedHeader(page: Page, index: number) {
  const place = () => page.evaluate((i) => {
    const box = document.querySelector('[data-testid="tracks-scroll"]')!.getBoundingClientRect();
    const header = document.querySelector('[data-testid="track-table"] thead th')!.getBoundingClientRect();
    const row = document.querySelector(`tr[data-index="${i}"]`)!.getBoundingClientRect();
    return { rowTop: row.top, rowBottom: row.bottom, headerTop: header.top, headerBottom: header.bottom, boxBottom: box.bottom, boxTop: box.top };
  }, index);
  // The list scrolls a moment after the click (an effect after the highlight is drawn), so wait for it.
  await expect.poll(async () => { const p = await place(); return p.rowTop - p.headerBottom; }, { message: `row ${index} is not under the pinned header` }).toBeGreaterThanOrEqual(-0.5);
  const final = await place();
  expect(Math.abs(final.headerTop - final.boxTop), "the pinned header sits at the top of the scroll box").toBeLessThanOrEqual(1);
  expect(final.rowBottom, `row ${index} is inside the scroll box`).toBeLessThanOrEqual(final.boxBottom + 0.5);
}

async function expectMapInsideItsSection(page: Page) {
  const verdict = await page.evaluate(() => {
    const section = document.querySelector('[data-testid="section-map"]')!.getBoundingClientRect();
    const plot = document.querySelector('[data-testid="map-plot"]') as HTMLElement;
    const box = plot.getBoundingClientRect();
    const outside = [...plot.querySelectorAll('[data-testid="map-dot"], [data-testid="map-badge"], [data-testid="map-seed-label"], [data-testid="map-band"]')]
      .filter((el) => {
        const r = el.getBoundingClientRect();
        return r.left < box.left - 0.5 || r.right > box.right + 0.5 || r.top < box.top - 0.5 || r.bottom > box.bottom + 0.5;
      }).length;
    return {
      insideSection: box.top >= section.top - 0.5 && box.bottom <= section.bottom + 0.5 && box.left >= section.left - 0.5 && box.right <= section.right + 0.5,
      scrollbar: plot.scrollHeight > plot.clientHeight + 1 || plot.scrollWidth > plot.clientWidth + 1,
      outside,
    };
  });
  expect(verdict).toEqual({ insideSection: true, scrollbar: false, outside: 0 });
}

test("the Map shows the whole 30-track playlist inside its section, and a band brings its rows into view", async ({ page }, testInfo) => {
  await openSeedsMode(page, {}, MAP_30);
  await expect(page.getByTestId("map-plot")).toBeVisible();
  await expect(page.getByTestId("map-dot")).toHaveCount(30);
  await expect(page.getByTestId("map-seed-label")).toHaveCount(6);
  await expect(page.getByTestId("map-badge")).toHaveCount(3);
  await expect(page.getByTestId("fold-map")).toContainText("30 tracks · weakest handoff 0.45");
  await expectMapInsideItsSection(page);
  await page.getByTestId("map-plot").screenshot({ path: testInfo.outputPath("map-30-plot.png") });
  await page.screenshot({ path: testInfo.outputPath("map-30-nothing-selected.png") });
  await testInfo.attach("map-30-nothing-selected", { path: testInfo.outputPath("map-30-nothing-selected.png"), contentType: "image/png" });

  // A band near the end: its first row is far below the top of the list.
  const scroll = page.getByTestId("tracks-scroll");
  expect(await scroll.evaluate((el) => el.scrollTop)).toBe(0);
  const bands = page.getByTestId("map-band");
  const band = bands.nth((await bands.count()) - 2);
  const label = (await band.getAttribute("aria-label"))!; // "Bridge 5, tracks 22 to 24"
  const [, first, last] = label.match(/tracks (\d+) to (\d+)/)!.map(Number);
  // Click the empty strip at the top of the band: a dot sits over its middle.
  const clickBand = async () => band.click({ position: { x: ((await band.boundingBox())!.width) / 2, y: 6 } });
  const around = await pageScroll(page);
  await clickBand();
  await expect(band).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("map-caption")).toHaveText(label);
  const rows = page.getByTestId("track-table").locator("tbody tr");
  await expect(page.locator('tr[data-highlighted="true"]')).toHaveCount(last - first + 1);
  await expect(page.locator(`tr[data-index="${first - 1}"]`)).toHaveAttribute("data-highlighted", "true");
  await expect(rows.nth(first - 2)).not.toHaveAttribute("data-highlighted", "true");
  await expectRowBelowPinnedHeader(page, first - 1);
  expect(await scroll.evaluate((el) => el.scrollTop), "the list itself moved").toBeGreaterThan(0);
  // Nothing around the list moved: no ancestor, not the window, not the top bar, not the Map.
  expect(await pageScroll(page), "choosing a bridge scrolled something besides the track list").toEqual(around);
  await page.screenshot({ path: testInfo.outputPath("map-30-bridge-selected.png") });
  await testInfo.attach("map-30-bridge-selected", { path: testInfo.outputPath("map-30-bridge-selected.png"), contentType: "image/png" });

  // The same band again clears it.
  await clickBand();
  await expect(page.locator('tr[data-highlighted="true"]')).toHaveCount(0);
  await expect(page.getByTestId("map-caption")).toHaveText("");

  // Coming from below, the row has to be scrolled UP into view: it must stop under the pinned
  // header's lower edge, not behind it.
  await scroll.evaluate((el) => { el.scrollTop = el.scrollHeight; });
  const early = bands.nth(1);
  const [, earlyFirst] = (await early.getAttribute("aria-label"))!.match(/tracks (\d+) to (\d+)/)!.map(Number);
  await early.click({ position: { x: ((await early.boundingBox())!.width) / 2, y: 6 } });
  await expect(page.locator(`tr[data-index="${earlyFirst - 1}"]`)).toHaveAttribute("data-highlighted", "true");
  await expectRowBelowPinnedHeader(page, earlyFirst - 1);
});

test("clicking a track row presses its dot, and a dot or a seed reaches its row", async ({ page }) => {
  await openSeedsMode(page, {}, MAP_30);
  await page.locator('tr[data-index="12"]').locator("td").nth(2).click();
  await expect(page.getByTestId("map-dot").nth(12)).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator('tr[data-highlighted="true"]')).toHaveCount(1);
  await expect(page.getByTestId("map-caption")).toContainText("Track 13: Song 12");
  // A seed dot (track 10, index 10) highlights only its own row and moves the mark.
  await page.getByTestId("map-dot").nth(10).click();
  await expect(page.getByTestId("map-dot").nth(10)).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("map-dot").nth(12)).toHaveAttribute("aria-pressed", "false");
  await expect(page.locator('tr[data-index="10"]')).toHaveAttribute("data-highlighted", "true");
});

test("the Map takes two tab stops: Tab reaches a band, then a dot, arrows move within a group, Enter selects, the ring shows", async ({ page }) => {
  await openSeedsMode(page, {}, MAP_30);
  const bands = page.getByTestId("map-band");
  const dots = page.getByTestId("map-dot");
  // Exactly one member of each group is a tab stop.
  await expect(page.locator('[data-testid="map-band"][tabindex="0"]')).toHaveCount(1);
  await expect(page.locator('[data-testid="map-dot"][tabindex="0"]')).toHaveCount(1);
  await expect(page.getByRole("group", { name: "Bridges" })).toBeVisible();
  await expect(page.getByRole("group", { name: "Tracks" })).toBeVisible();

  const first = bands.first();
  await first.focus();
  const ring = await first.evaluate((el) => { const s = getComputedStyle(el); return { style: s.outlineStyle, width: parseFloat(s.outlineWidth) }; });
  expect(ring.style).not.toBe("none");
  expect(ring.width).toBeGreaterThanOrEqual(2);
  await page.keyboard.press("Enter");
  await expect(first).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("map-caption")).toHaveText((await first.getAttribute("aria-label"))!);

  // Arrows walk the bands without selecting another one.
  await page.keyboard.press("ArrowRight");
  await expect(bands.nth(1)).toBeFocused();
  await expect(first).toHaveAttribute("aria-pressed", "true");
  await expect(bands.nth(1)).toHaveAttribute("aria-pressed", "false");
  await page.keyboard.press("Home");
  await expect(first).toBeFocused();

  // One Tab leaves the bands for the dots (all 5 bands are skipped), and the dots are ONE stop.
  await page.keyboard.press("Tab");
  await expect(dots.first()).toBeFocused();
  const dotRing = await dots.first().evaluate((el) => getComputedStyle(el).outlineStyle);
  expect(dotRing).not.toBe("none");
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("ArrowRight");
  await expect(dots.nth(2)).toBeFocused();
  await expect(page.locator('[data-testid="map-dot"][aria-pressed="true"]')).toHaveCount(0);
  await page.keyboard.press("End");
  await expect(dots.nth(29)).toBeFocused();
  await page.keyboard.press("Home");
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Enter");
  await expect(dots.nth(1)).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("map-caption")).toContainText("Track 2: Song 1");
  // Tab again goes straight out of the Map: not onto another dot.
  await page.keyboard.press("Tab");
  expect(await page.evaluate(() => document.activeElement?.getAttribute("data-testid"))).not.toBe("map-dot");
  expect(await page.evaluate(() => !!document.activeElement?.closest('[data-testid="map-plot"]'))).toBe(false);
  // And Shift+Tab comes back to the dot that was last used, not the first.
  await page.keyboard.press("Shift+Tab");
  await expect(dots.nth(1)).toBeFocused();
});

test("the drag bar and the arrow keys resize the Map; folding returns every height", async ({ page }) => {
  await openSeedsMode(page, {}, MAP_30);
  const map = () => heightOf(page, "body-map");
  const seeds = () => heightOf(page, "body-seeds");
  const startMap = await map();
  const startSeeds = await seeds();
  expect(startMap).toBe(224);
  await page.getByTestId("resize-map").focus();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("ArrowDown");
  await expect.poll(map).toBe(startMap + 32);
  expect(await seeds()).toBe(startSeeds);
  await expectMapInsideItsSection(page);

  const afterMap = await map();
  const tracksBefore = await heightOf(page, "body-tracks");
  await page.getByTestId("fold-map").click();
  await expect(page.getByTestId("body-map")).toBeHidden();
  await expect(page.getByTestId("resize-map")).toHaveCount(0);
  await page.getByTestId("fold-seeds").click();
  await page.getByTestId("fold-seeds").click();
  await page.getByTestId("fold-map").click();
  await expect.poll(map).toBe(afterMap);
  expect(await seeds()).toBe(startSeeds);
  expect(Math.abs((await heightOf(page, "body-tracks")) - tracksBefore)).toBeLessThanOrEqual(1);
  await expectMapInsideItsSection(page);
});

test("a wide drag on either bar leaves Tracks its 96 px and nothing overflows", async ({ page }) => {
  await openSeedsMode(page, {}, MAP_30);
  for (const id of ["resize-map", "resize-seeds"]) {
    const bar = (await boxOf(page, id));
    await page.mouse.move(bar.x + bar.width / 2, bar.y + bar.height / 2);
    await page.mouse.down();
    await page.mouse.move(bar.x + bar.width / 2, bar.y + bar.height / 2 + 2000, { steps: 10 });
    await page.mouse.up();
    expect(await heightOf(page, "body-tracks"), id).toBeGreaterThanOrEqual(95);
    expect(await page.getByTestId("centre-stack").evaluate((el) => el.scrollHeight <= el.clientHeight + 1), id).toBe(true);
    expect(await heightOf(page, "body-map"), id).toBeGreaterThanOrEqual(120);
    expect(await heightOf(page, "body-seeds"), id).toBeGreaterThanOrEqual(72);
  }
});

test("a 200-track playlist at 1024 wide: no overlapping seed labels or hit areas, nothing sideways", async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 1024, height: 1000 });
  await openSeedsMode(page, {}, mappedPlaylist(200, 14, { weak: [20, 55, 90, 120, 150, 170, 180], noEnergy: [77] }));
  await expect(page.getByTestId("map-dot")).toHaveCount(200);
  await expect(page.getByTestId("map-badge")).toHaveCount(5);
  await expectMapInsideItsSection(page);
  const verdict = await page.evaluate(() => {
    const els = (id: string) => [...document.querySelectorAll(`[data-testid="${id}"]`)];
    const overlapsNext = (list: Element[]) => list.filter((el, i) => i > 0 && el.getBoundingClientRect().left < list[i - 1].getBoundingClientRect().right - 0.01).length;
    const dots = els("map-dot");
    // A seed's click area is wider than its neighbours' and stacked above them; every other pair of
    // neighbours, and every pair of seeds, must not overlap.
    const plainPairs = dots.filter((d, i) => i > 0 && d.getAttribute("data-seed") !== "true" && dots[i - 1].getAttribute("data-seed") !== "true");
    const plainOverlaps = plainPairs.filter((d) => d.getBoundingClientRect().left < dots[dots.indexOf(d) - 1].getBoundingClientRect().right - 0.01).length;
    // A seed is only ever held under its dot's 12 px by a neighbouring seed closer than that.
    const seeds = dots.filter((d) => d.getAttribute("data-seed") === "true").map((d) => d.getBoundingClientRect());
    const centre = (r: DOMRect) => r.left + r.width / 2;
    const seedShortfalls = seeds.filter((r, i) => {
      const nearest = Math.min(...seeds.filter((_, j) => j !== i).map((o) => Math.abs(centre(o) - centre(r))));
      return r.width < Math.min(12, nearest) - 0.1; // the browser snaps boxes to 1/64 px
    });
    return {
      labels: els("map-seed-label").length,
      labelOverlaps: overlapsNext(els("map-seed-label")),
      dotOverlaps: plainOverlaps + overlapsNext(dots.filter((d) => d.getAttribute("data-seed") === "true")),
      narrowSeeds: seedShortfalls.length,
    };
  });
  expect(verdict.labels).toBeGreaterThanOrEqual(5);
  expect(verdict.labelOverlaps).toBe(0);
  expect(verdict.dotOverlaps).toBe(0);
  expect(verdict.narrowSeeds, "every seed click area is at least as wide as its dot").toBe(0);
  expect(await scrollsSideways(page)).toEqual({ page: false, stack: false, column: false });
  await page.getByTestId("map-plot").screenshot({ path: testInfo.outputPath("map-200-plot.png") });
  await page.screenshot({ path: testInfo.outputPath("map-200-1024.png") });
  await testInfo.attach("map-200-1024", { path: testInfo.outputPath("map-200-1024.png"), contentType: "image/png" });
});

test("the Map at its 120 px minimum still draws everything inside its box", async ({ page }, testInfo) => {
  await openSeedsMode(page, { pg_centre_layout: { seedsH: 166, mapH: 120, folded: { seeds: false, map: false, tracks: false } } }, MAP_30);
  expect(await heightOf(page, "body-map")).toBe(120);
  await expectMapInsideItsSection(page);
  await expect(page.getByTestId("map-badge")).toHaveCount(3);
  await page.getByTestId("map-plot").screenshot({ path: testInfo.outputPath("map-min-height-plot.png") });
  await page.screenshot({ path: testInfo.outputPath("map-min-height.png") });
});

test("a playlist from before the map says so and still lists its tracks", async ({ page }, testInfo) => {
  await openSeedsMode(page, {}, LONG_PLAYLIST);
  await expect(page.getByTestId("map-message")).toContainText("No map for this playlist.");
  await expect(page.getByTestId("map-plot")).toHaveCount(0);
  await expect(page.getByTestId("track-table")).toBeVisible();
  await expectNothingCutOff(page);
  await page.screenshot({ path: testInfo.outputPath("map-before-map.png") });
});

async function expectNothingCutOff(page: Page) {
  expect(await scrollsSideways(page)).toEqual({ page: false, stack: false, column: false });
  expect(await page.getByTestId("centre-stack").evaluate((el) => el.scrollHeight <= el.clientHeight + 1)).toBe(true);
}

// Seeds close together at the start and a short bridge near the end, so a bridge can fit in the list.
const SCROLL_30 = mappedPlaylist(30, 5, { weak: [8, 17, 22], seeds: [0, 4, 9, 15, 20, 25, 29] });

test("a band or row already on screen leaves the list still; one that is not brings the whole bridge up under the header", async ({ page }, testInfo) => {
  await openSeedsMode(page, {}, SCROLL_30);
  // Settings folded (it already is when a playlist is restored; fold it if not) leaves more room for the list.
  if ((await page.getByTestId("fold-settings").getAttribute("aria-expanded")) === "true") await page.getByTestId("fold-settings").click();
  await expect(page.getByTestId("fold-settings")).toHaveAttribute("aria-expanded", "false");
  await page.getByTestId("fold-seeds").click(); // and so does folding Seeds
  await expect(page.getByTestId("fold-seeds")).toHaveAttribute("aria-expanded", "false");
  const scroll = page.getByTestId("tracks-scroll");
  // A list that must NOT move is read after the effects that would move it have had every chance to run.
  const top = async () => {
    await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
    return scroll.evaluate((el) => el.scrollTop);
  };
  const bands = page.getByTestId("map-band");
  const clickBand = async (n: number) => {
    const band = bands.nth(n);
    await band.click({ position: { x: ((await band.boundingBox())!.width) / 2, y: 6 } });
  };
  expect(await top()).toBe(0);

  // A band whose rows are all on screen already: the list does not move.
  await clickBand(0); // tracks 2 to 4
  await expect(page.locator('tr[data-highlighted="true"]')).toHaveCount(3);
  expect(await top()).toBe(0);
  // A click on a table row (always on screen) does not move it either.
  await page.locator('tr[data-index="2"]').locator("td").nth(2).click();
  await expect(page.locator('tr[data-highlighted="true"]')).toHaveCount(1);
  expect(await top()).toBe(0);

  // A bridge further down (tracks 22 to 25, 4 rows): the first row goes directly under the pinned header
  // and, because the bridge fits, its last row is fully inside the box.
  await clickBand(4);
  const label = (await bands.nth(4).getAttribute("aria-label"))!;
  const [, firstTrack, lastTrack] = label.match(/tracks (\d+) to (\d+)/)!.map(Number);
  await expect(page.locator('tr[data-highlighted="true"]')).toHaveCount(lastTrack - firstTrack + 1);
  await expect.poll(top).toBeGreaterThan(0);
  const place = await page.evaluate(([a, b]) => {
    const box = document.querySelector('[data-testid="tracks-scroll"]')!.getBoundingClientRect();
    const header = document.querySelector('[data-testid="track-table"] thead th')!.getBoundingClientRect();
    const first = document.querySelector(`tr[data-index="${a}"]`)!.getBoundingClientRect();
    const last = document.querySelector(`tr[data-index="${b}"]`)!.getBoundingClientRect();
    return { gap: first.top - header.bottom, lastBottom: last.bottom, boxBottom: box.bottom, fits: last.bottom - first.top <= box.bottom - header.bottom };
  }, [firstTrack - 1, lastTrack - 1]);
  expect(place.fits, "the bridge is short enough to fit in the list").toBe(true);
  expect(Math.abs(place.gap), "the first row sits directly under the pinned header").toBeLessThanOrEqual(3);
  expect(place.lastBottom, "the last row is fully inside the box").toBeLessThanOrEqual(place.boxBottom + 0.5);
  await page.screenshot({ path: testInfo.outputPath("map-30-bridge-fits.png") });

  // Rows of the current bridge are on screen: choosing one of them, or the same bridge again, does not scroll.
  const before = await top();
  await page.locator(`tr[data-index="${firstTrack}"]`).locator("td").nth(2).click();
  await expect(page.locator('tr[data-highlighted="true"]')).toHaveCount(1);
  expect(await top()).toBe(before);
});

test("a bridge chosen while Tracks is folded comes into view when Tracks is opened", async ({ page }, testInfo) => {
  await openSeedsMode(page, {}, SCROLL_30);
  if ((await page.getByTestId("fold-settings").getAttribute("aria-expanded")) === "true") await page.getByTestId("fold-settings").click();
  await page.getByTestId("fold-seeds").click();
  await page.getByTestId("fold-tracks").click();
  await expect(page.getByTestId("fold-tracks")).toHaveAttribute("aria-expanded", "false");
  const around = await pageScroll(page);
  // A late bridge, clicked beside its dots (dots sit above the bands and take clicks in the middle).
  const band = page.getByTestId("map-band").nth(4);
  await band.click({ position: { x: 12, y: 30 } });
  await expect(band).toHaveAttribute("aria-pressed", "true");
  const label = (await band.getAttribute("aria-label"))!;
  const [, firstTrack] = label.match(/tracks (\d+) to (\d+)/)!.map(Number);
  // The click does not open Tracks: that fold is the listener's choice.
  await expect(page.getByTestId("fold-tracks")).toHaveAttribute("aria-expanded", "false");
  await page.getByTestId("fold-tracks").click();
  await expect(page.getByTestId("fold-tracks")).toHaveAttribute("aria-expanded", "true");
  await expect(page.locator('tr[data-highlighted="true"]').first()).toBeVisible();
  await expect.poll(() => page.getByTestId("tracks-scroll").evaluate((el) => el.scrollTop), { message: "the list moved to the bridge" }).toBeGreaterThan(0);
  const gap = async () => page.evaluate((index) => {
    const header = document.querySelector('[data-testid="track-table"] thead th')!.getBoundingClientRect();
    return document.querySelector(`tr[data-index="${index}"]`)!.getBoundingClientRect().top - header.bottom;
  }, firstTrack - 1);
  expect(Math.abs(await gap()), "the bridge's first row is directly under the pinned header").toBeLessThanOrEqual(3);
  expect(await pageScroll(page), "nothing around the list moved").toEqual(around);
  await page.screenshot({ path: testInfo.outputPath("map-bridge-chosen-while-folded.png") });
});

test("a short window where the stack scrolls: choosing a bridge moves only the list, not the stack or the Map", async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 1024, height: 600 });
  await openSeedsMode(page, {}, MAP_30);
  await page.getByTestId("fold-settings").click(); // Settings open: the stack has more than fits
  await expect(page.getByTestId("fold-settings")).toHaveAttribute("aria-expanded", "true");
  const stack = page.getByTestId("centre-stack");
  expect(await stack.evaluate((el) => el.scrollHeight > el.clientHeight), "the stack scrolls here").toBe(true);
  // Scroll the stack so the Map's plot starts a little below the stack's top edge.
  await stack.evaluate((el) => {
    const plot = document.querySelector('[data-testid="map-plot"]')!.getBoundingClientRect();
    el.scrollTop += plot.top - el.getBoundingClientRect().top - 20;
  });
  const stackTop = () => stack.evaluate((el) => el.scrollTop);
  expect(await stackTop(), "the stack is scrolled, not at its start").toBeGreaterThan(0);
  const band = page.getByTestId("map-band").nth(1); // tracks 7 to 10: their rows are not in view
  const label = (await band.getAttribute("aria-label"))!;
  const [, firstTrack] = label.match(/tracks (\d+) to (\d+)/)!.map(Number);
  await band.scrollIntoViewIfNeeded();
  const around = await pageScroll(page);
  const stackBefore = await stackTop();
  const list = page.getByTestId("tracks-scroll");
  expect(await list.evaluate((el) => el.scrollTop)).toBe(0);
  await band.click({ position: { x: ((await band.boundingBox())!.width) / 2, y: 6 } });
  await expect(band).toHaveAttribute("aria-pressed", "true");
  await expect.poll(() => list.evaluate((el) => el.scrollTop), { message: "the list moved" }).toBeGreaterThan(0);
  expect(await stackTop(), "the stack did not move").toBe(stackBefore);
  expect(await pageScroll(page), "nothing around the list moved").toEqual(around);
  const gap = await page.evaluate((index) => {
    const header = document.querySelector('[data-testid="track-table"] thead th')!.getBoundingClientRect();
    return document.querySelector(`tr[data-index="${index}"]`)!.getBoundingClientRect().top - header.bottom;
  }, firstTrack - 1);
  expect(Math.abs(gap), "the bridge's first row is directly under the pinned header").toBeLessThanOrEqual(3);
  await page.screenshot({ path: testInfo.outputPath("map-short-window-bridge.png") });
});

test("clicking just beside a seed dot at 200 tracks selects that seed, not a neighbour", async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 1000 });
  await openSeedsMode(page, {}, mappedPlaylist(200, 14));
  const seedIndex = 14;
  const seedDot = page.getByTestId("map-dot").nth(seedIndex);
  await expect(seedDot).toHaveAttribute("data-seed", "true");
  const box = (await seedDot.boundingBox())!;
  expect(box.width, "a seed's click area is at least as wide as its drawn dot").toBeGreaterThanOrEqual(12);
  const cx = box.x + box.width / 2;
  const cy = box.y + box.height / 2;
  for (const dx of [-4, 4]) {
    await page.mouse.click(cx + dx, cy);
    await expect(seedDot).toHaveAttribute("aria-pressed", "true");
    await expect(page.getByTestId("map-caption")).toContainText(`Track ${seedIndex + 1}: Song ${seedIndex}`);
    await page.mouse.click(cx + dx, cy); // clear it again
    await expect(seedDot).toHaveAttribute("aria-pressed", "false");
  }
});

test("the seed search list still opens over the Map, which has seeds stacked above its dots", async ({ page }) => {
  await openSeedsMode(page, {}, MAP_30);
  const input = page.getByTestId("seed-search-input");
  await input.fill("res");
  const list = input.locator("xpath=following-sibling::ul");
  await expect(list).toBeVisible();
  const covered = await list.evaluate((ul) => {
    const box = ul.getBoundingClientRect();
    return [...ul.querySelectorAll("li")].filter((li) => {
      const r = li.getBoundingClientRect();
      if (r.top < box.top || r.bottom > box.bottom + 0.5) return false;
      const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
      return !(hit && ul.contains(hit));
    }).length;
  });
  expect(covered).toBe(0);
});

// ---- The Map on the phone ------------------------------------------------------------------------

test.describe("the Map strip on a phone", () => {
  test.use({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true });

  test("is folded, 44 px tall, display-only, and leaves the first track in the top half", async ({ page }, testInfo) => {
    await page.goto("/");
    await page.getByTestId("seed-input").fill("Acetone");
    await page.getByRole("button", { name: "▸ Generate" }).click();
    await expect(page.getByTestId("track-table")).toBeVisible({ timeout: 15000 });

    const fold = page.getByTestId("fold-map-phone");
    await expect(fold).toBeVisible();
    expect((await fold.boundingBox())!.height).toBeGreaterThanOrEqual(44);
    await expect(fold).toHaveAttribute("aria-expanded", "false");
    await expect(page.getByTestId("map-plot")).toBeHidden();
    const firstRow = (await page.getByTestId("track-table").locator("tbody tr").first().boundingBox())!;
    expect(firstRow.y, "the first track starts in the top half").toBeLessThan(844 / 2);
    await page.screenshot({ path: testInfo.outputPath("phone-map-folded.png") });
    await testInfo.attach("phone-map-folded", { path: testInfo.outputPath("phone-map-folded.png"), contentType: "image/png" });

    await fold.tap();
    await expect(page.getByTestId("map-plot")).toBeVisible();
    expect(await page.getByTestId("body-map-phone").evaluate((el) => el.getBoundingClientRect().height)).toBe(160);
    await expect(page.getByTestId("map-dot")).toHaveCount(2);
    expect(await page.getByTestId("map-plot").locator("button").count(), "display-only: no buttons in the plot").toBe(0);
    await expect(page.getByTestId("map-caption")).toHaveCount(0);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth)).toBe(true);
    await page.screenshot({ path: testInfo.outputPath("phone-map-open.png") });
    await testInfo.attach("phone-map-open", { path: testInfo.outputPath("phone-map-open.png"), contentType: "image/png" });

    await fold.tap();
    await expect(page.getByTestId("map-plot")).toBeHidden();
  });
});
