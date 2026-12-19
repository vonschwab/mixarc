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
  await page.getByTestId("fold-tracks").click();
  await expect(page.getByTestId("fold-seeds")).toHaveAttribute("aria-expanded", "false");
  await expect(page.getByTestId("fold-tracks")).toHaveAttribute("aria-expanded", "false");
  const stack = (await page.getByTestId("centre-stack").boundingBox())!;
  const seeds = (await page.getByTestId("section-seeds").boundingBox())!;
  const tracks = (await page.getByTestId("section-tracks").boundingBox())!;
  expect(Math.abs(seeds.y - stack.y)).toBeLessThanOrEqual(2);
  expect(Math.abs(tracks.y - (seeds.y + seeds.height))).toBeLessThanOrEqual(2);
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

test("a window too short for everything: Generate stays reachable and Tracks keeps 96 px", async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 1024, height: 600 });
  await openSeedsMode(page);
  await page.getByTestId("fold-settings").click();
  await expect(page.getByTestId("fold-settings")).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByTestId("generate-playlist")).toBeInViewport({ ratio: 1 });
  expect(await heightOf(page, "body-tracks")).toBeGreaterThanOrEqual(96);
  // Seeds is squeezed to fit (never under its 72 px minimum), so the stack has nothing to scroll here.
  expect(await heightOf(page, "body-seeds")).toBeGreaterThanOrEqual(72);
  expect(await heightOf(page, "body-seeds")).toBeLessThan(166);
  expect(await page.getByTestId("centre-stack").evaluate((el) => el.scrollHeight <= el.clientHeight + 1)).toBe(true);
  expect(await scrollsSideways(page)).toEqual({ page: false, stack: false, column: false });
  expect(await page.evaluate(() => document.documentElement.scrollHeight <= window.innerHeight + 1), "the page scrolls").toBe(true);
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
