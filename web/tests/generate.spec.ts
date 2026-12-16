import { test, expect } from "@playwright/test";

test("generate loop renders tracks, stats, and logs", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("MixArc")).toBeVisible();

  // Fill seed input and click Generate
  await page.getByTestId("seed-input").fill("Acetone");
  await page.getByRole("button", { name: /Generate/ }).click();

  // Fake worker returns a 2-track playlist
  await expect(page.getByTestId("track-table")).toBeVisible({ timeout: 15000 });
  await expect(page.getByText("Sundown")).toBeVisible();
  await expect(page.getByText("Taxi")).toBeVisible();

  // Quality stats rendered
  await expect(page.getByText("artists", { exact: true })).toBeVisible();

  // The panel starts collapsed so the playlist gets the available height.
  await page.getByRole("button", { name: "Show logs" }).click();
  // Finished logs also cover fast jobs whose initial WebSocket frames arrived
  // before the generation request returned its job ID.
  await expect(page.getByTestId("log-panel")).toContainText("fake: starting", { timeout: 5000 });
});
