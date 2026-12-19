import { test, expect } from "@playwright/test";

// Staged seeds fetch graph-canonical genres (POST /api/tracks/genres) and render
// them most-specific first. The desktop Seeds section shows three chips, then a "+N"
// overflow pill whose title tooltip lists the rest. (The phone's seed table keeps its own
// cap; this spec runs only at the default desktop width.) The search dropdown is
// intentionally untouched by this feature.
test("staged seeds show canonical genres with +N overflow", async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem("pg_mode", JSON.stringify("seeds"));
    localStorage.setItem(
      "pg_seed_tracks",
      JSON.stringify([
        { track_id: "k0", title: "Sundown", artist: "Acetone", album: "Cindy", genres: ["rock"], duration_ms: 200000, file_path: "/0.flac" },
      ]),
    );
  });

  // 7 ordered genres -> 3 chips + "+4"
  await page.route("**/api/tracks/genres", (route) =>
    route.fulfill({
      json: {
        k0: ["slowcore", "sadcore", "dream pop", "noise pop", "indie rock", "alternative rock", "rock"],
      },
    }),
  );

  await page.goto("/");

  // Everything below is scoped to the seed row, so a genre name elsewhere on the page
  // cannot satisfy it.
  const row = page.getByTestId("seed-row");
  await expect(row).toHaveCount(1);

  // Canonical genres replaced the "rock" placeholder, most-specific first: the first three.
  const chips = ["slowcore", "sadcore", "dream pop"];
  for (const g of chips) await expect(row.getByText(g, { exact: true })).toBeVisible();
  const xs: number[] = [];
  for (const g of chips) xs.push((await row.getByText(g, { exact: true }).boundingBox())!.x);
  expect(xs[0]).toBeLessThan(xs[1]);
  expect(xs[1]).toBeLessThan(xs[2]);
  // The fourth genre is not a chip; it is behind the overflow pill with the other three.
  await expect(row.getByText("noise pop", { exact: true })).toHaveCount(0);
  const overflow = row.getByTestId("genre-overflow");
  await expect(overflow).toHaveText("+4");
  await expect(overflow).toHaveAttribute("title", "noise pop, indie rock, alternative rock, rock");
});

test("staged seeds keep placeholder genres when the genres API fails", async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem("pg_mode", JSON.stringify("seeds"));
    localStorage.setItem(
      "pg_seed_tracks",
      JSON.stringify([
        { track_id: "k0", title: "Sundown", artist: "Acetone", album: "Cindy", genres: ["slowcore"], duration_ms: 200000, file_path: "/0.flac" },
      ]),
    );
  });
  await page.route("**/api/tracks/genres", (route) => route.abort());

  await page.goto("/");
  // Fallback: the metadata genres carried from the dropdown still render.
  await expect(page.getByText("slowcore")).toBeVisible();
});
