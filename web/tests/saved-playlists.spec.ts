import { test, expect, type Page } from "@playwright/test";
import { mkdirSync } from "fs";
import { resolve } from "path";
import { fileURLToPath } from "url";

// Replacing a track saves it with its job: it survives generating another
// playlist, restoring from the Jobs list, and a page reload. The server writes
// to the scratch MixArc home set up in playwright.config.ts.

const SHOTS = resolve(fileURLToPath(new URL(".", import.meta.url)), "..", "test-results", "saved-playlists");
mkdirSync(SHOTS, { recursive: true });

const isSave = (r: { url(): string; request(): { method(): string } }) =>
  r.request().method() === "PUT" && /\/api\/jobs\/[^/]+\/playlist$/.test(r.url());

async function generate(page: Page, mobile = false) {
  // On a phone the controls fold away behind "New playlist" once a playlist is showing.
  const reopen = page.getByTestId("controls-summary-open");
  if (await reopen.isVisible()) await reopen.click();
  await page.getByTestId("seed-input").fill("Acetone");
  await page.getByRole("button", { name: /Generate/ }).click();
  await expect(page.getByTestId("track-table")).toBeVisible({ timeout: 15000 });
  if (mobile) await expect(page.getByTestId("generating-indicator")).toHaveCount(0);
}

/** Open the menu for the row titled `title`, replace it with "Fall Like Rain". */
async function replaceWithFallLikeRain(page: Page, title: string, opts: { touch?: boolean } = {}) {
  const row = page.getByRole("row").filter({ hasText: title });
  if (opts.touch) await row.getByTestId("kebab-btn").tap();
  else await row.click({ button: "right" });
  await page.getByRole("menuitem", { name: "Replace this track…" }).click();
  const dialog = page.getByTestId("replace-dialog");
  await dialog.getByRole("button", { name: "Fall Like Rain", exact: true }).click();
  await dialog.getByRole("button", { name: "Replace", exact: true }).click();
}

const jobRows = (page: Page) => page.getByTestId("job-row");
const editedRow = (page: Page) => jobRows(page).filter({ has: page.getByText("edited", { exact: true }) }).first();

test("a replacement survives generating another playlist, restoring, and a reload", async ({ page }) => {
  // Nothing here may need a confirmation: every edit was saved.
  const dialogs: string[] = [];
  page.on("dialog", (d) => { dialogs.push(d.message()); void d.dismiss(); });
  await page.goto("/");
  await generate(page);
  await expect(page.getByText("Song 2", { exact: true })).toBeVisible();

  const saved = page.waitForResponse(isSave);
  await replaceWithFallLikeRain(page, "Song 2");
  expect((await saved).status()).toBe(200);
  await expect(page.getByText("Fall Like Rain")).toBeVisible();
  await expect(page.getByText("Song 2", { exact: true })).toHaveCount(0);

  // Generate another playlist: the first one leaves the screen.
  await generate(page);
  await expect(page.getByText("Song 2", { exact: true })).toBeVisible();
  await expect(page.getByText("Fall Like Rain")).toHaveCount(0);

  // The first is in the list, marked edited; restoring brings the replacement back.
  await expect(editedRow(page)).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/desktop-jobs-list.png` });
  await editedRow(page).getByRole("button", { name: "restore" }).click();
  await expect(page.getByText("Fall Like Rain")).toBeVisible();
  await expect(page.getByText("Song 2", { exact: true })).toHaveCount(0);

  // A reload keeps showing the same playlist...
  await page.reload();
  await expect(page.getByTestId("track-table")).toBeVisible();
  await expect(page.getByText("Fall Like Rain")).toBeVisible();

  // ...and the list now comes only from the server: restore the other one, then this one again.
  await expect(editedRow(page)).toBeVisible();
  await jobRows(page).first().getByRole("button", { name: "restore" }).click();
  await expect(page.getByText("Song 2", { exact: true })).toBeVisible();
  await editedRow(page).getByRole("button", { name: "restore" }).click();
  await expect(page.getByText("Fall Like Rain")).toBeVisible();
  await expect(page.getByText("Song 2", { exact: true })).toHaveCount(0);
  expect(dialogs).toEqual([]);
});

test("a failed save keeps the change on screen and says so", async ({ page }) => {
  await page.route(/\/api\/jobs\/[^/]+\/playlist$/, (route) => route.abort());
  await page.goto("/");
  await generate(page);
  await replaceWithFallLikeRain(page, "Song 3");
  await expect(page.getByText("Fall Like Rain")).toBeVisible();
  const alert = page.getByRole("alert").filter({ hasText: /couldn.t save your replacement/i });
  await expect(alert).toBeVisible();
  await expect(alert).toContainText("still on screen");
  await page.screenshot({ path: `${SHOTS}/desktop-save-problem.png` });
  // Reload: the unsaved edit is still shown, and restoring over it asks first.
  await page.reload();
  await expect(page.getByText("Fall Like Rain")).toBeVisible();
  const asked: string[] = [];
  page.on("dialog", (d) => { asked.push(d.message()); void d.dismiss(); });
  await jobRows(page).first().getByRole("button", { name: "restore" }).click();
  await expect.poll(() => asked.length).toBe(1);
  expect(asked[0]).toMatch(/haven.t been saved/);
  await expect(page.getByText("Fall Like Rain")).toBeVisible();
});

test("a row can be removed, and Clear says what it keeps", async ({ page }) => {
  await page.goto("/");
  await generate(page);
  await replaceWithFallLikeRain(page, "Song 4");
  await expect(editedRow(page)).toBeVisible();
  await generate(page);
  await expect(jobRows(page).first()).toBeVisible();

  const messages: string[] = [];
  page.on("dialog", (d) => { messages.push(d.message()); void d.dismiss(); });
  const before = await jobRows(page).count();
  await jobRows(page).first().getByTestId("job-remove").click();
  await expect(jobRows(page)).toHaveCount(before - 1);
  expect(messages).toHaveLength(0); // an unedited playlist goes without asking

  await page.getByTestId("jobs-clear").click();
  await expect.poll(() => messages.length).toBe(1);
  expect(messages[0]).toMatch(/edited playlists? (is|are) kept/);
  await expect(jobRows(page)).toHaveCount(before - 1); // declined: nothing went

  page.removeAllListeners("dialog");
  page.on("dialog", (d) => { void d.accept(); });
  await page.getByTestId("jobs-clear").click();
  await expect(jobRows(page).filter({ hasNot: page.getByText("edited", { exact: true }) })).toHaveCount(0);
  await expect(editedRow(page)).toBeVisible();
  await page.reload();
  await expect(editedRow(page)).toBeVisible();
});

test.describe("on a phone", () => {
  test.use({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });

  test("the Jobs list and the save notice fit, and every control is thumb-sized", async ({ page }) => {
    // Make every row but the newest look three days old, to see the date in the list.
    await page.route(/\/api\/jobs\?summary=true$/, async (route) => {
      const response = await route.fetch();
      const jobs = await response.json() as Array<{ created_at: number }>;
      jobs.forEach((job, i) => { if (i > 0) job.created_at -= 3 * 24 * 3600; });
      await route.fulfill({ response, json: jobs });
    });
    await page.goto("/");
    await generate(page, true);
    const saved = page.waitForResponse(isSave);
    await replaceWithFallLikeRain(page, "Song 2", { touch: true });
    expect((await saved).status()).toBe(200);
    await expect(page.getByText("Fall Like Rain")).toBeVisible();
    await generate(page, true);
    await page.getByTestId("tab-mobile-jobs").tap();
    await expect(editedRow(page)).toBeVisible();
    const olderDate = new Date(Date.now() - 3 * 24 * 3600 * 1000).toLocaleDateString("en-US", { month: "short", day: "numeric" });
    await expect(jobRows(page).nth(1)).toContainText(olderDate);
    await page.screenshot({ path: `${SHOTS}/phone-jobs-list.png` });

    const small = await page.getByTestId("jobs-panel").evaluate((panel) =>
      [...panel.querySelectorAll("button")].map((b) => ({ text: b.textContent, h: b.getBoundingClientRect().height }))
        .filter((b) => b.h > 0 && b.h < 44));
    expect(small).toEqual([]);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow).toBeLessThanOrEqual(1);

    // Restore, then break saving and replace again to see the notice at phone width.
    await editedRow(page).getByRole("button", { name: "restore" }).tap();
    await page.getByTestId("tab-mobile-playlist").tap();
    await page.route(/\/api\/jobs\/[^/]+\/playlist$/, (route) => route.abort());
    await replaceWithFallLikeRain(page, "Song 3", { touch: true });
    await expect(page.getByRole("alert").filter({ hasText: /couldn.t save/i })).toBeVisible();
    await page.screenshot({ path: `${SHOTS}/phone-save-problem.png` });
    expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(1);
    // A list refresh can still be inside the date-shifting route when the test ends.
    await page.unrouteAll({ behavior: "ignoreErrors" });
  });
});
