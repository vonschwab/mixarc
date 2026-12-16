import { expect, test } from "@playwright/test";

test("explains why an older MixArc process refused the restart", async ({ page }) => {
  await page.route("/api/system/restart", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    await route.fulfill({ status: 405, json: { detail: "Method Not Allowed" } });
  });
  await page.goto("/");
  await page.getByRole("button", { name: "Restart MixArc", exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Restart MixArc" });
  await dialog.getByRole("button", { name: "Restart", exact: true }).click();
  await expect(dialog.getByRole("alert")).toContainText("This MixArc server was started before GUI restart was available.");
});

test("restarts the launched app twice in this tab and restores the playlist", async ({ page }, testInfo) => {
  test.setTimeout(60_000);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await page.getByTestId("seed-input").fill("Acetone");
  await page.getByRole("button", { name: /Generate/ }).click();
  await expect(page.getByTestId("track-table")).toContainText("Sundown");
  const restartButton = page.getByRole("button", { name: "Restart MixArc", exact: true });

  await restartButton.click();
  await page.screenshot({ path: testInfo.outputPath("mobile-restart.png") });
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  await expect(page.getByRole("dialog", { name: "Restart MixArc" })).toBeHidden();

  const restartPath = "/api/system/restart";
  let instance = (await (await page.request.get(restartPath)).json()).instance_id;
  for (let count = 0; count < 2; count += 1) {
    await restartButton.click();
    const accepted = page.waitForResponse((response) =>
      response.url().endsWith(restartPath) && response.request().method() === "POST");
    const reloaded = page.waitForEvent("framenavigated", (frame) => frame === page.mainFrame());
    await page.getByRole("dialog", { name: "Restart MixArc" }).getByRole("button", { name: "Restart", exact: true }).click();
    expect((await accepted).status()).toBe(202);
    await reloaded;
    await expect(page.getByTestId("track-table")).toContainText("Sundown");
    const current = (await (await page.request.get(restartPath)).json()).instance_id;
    expect(current).not.toBe(instance);
    instance = current;
  }

  expect(page.context().pages()).toHaveLength(1);
  await page.getByRole("button", { name: "New playlist", exact: true }).click();
  const generated = page.waitForResponse((response) => response.url().endsWith("/api/generate"));
  await page.getByRole("button", { name: /Generate/ }).click();
  expect((await generated).status()).toBe(200);
});
