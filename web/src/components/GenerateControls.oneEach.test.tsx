import { describe, it, expect, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup, within } from "@testing-library/react";
import { GenerateControls } from "./GenerateControls";
import type { GenerateRequestBody } from "../lib/types";

afterEach(() => { cleanup(); localStorage.clear(); vi.restoreAllMocks(); });

function mount(onSubmit = vi.fn(), mode: "artist" | "seeds" = "artist") {
  render(
    <GenerateControls
      mode={mode}
      onModeChange={() => {}}
      seedTrackIds={mode === "seeds" ? ["t1", "t2"] : []}
      seedDisplays={mode === "seeds" ? ["A - X", "B - Y"] : []}
      onSubmit={onSubmit}
      busy={false}
    />,
  );
  return onSubmit;
}

function submitted(onSubmit: ReturnType<typeof vi.fn>): GenerateRequestBody {
  fireEvent.click(screen.getByTestId("generate-playlist"));
  return onSubmit.mock.lastCall![0] as GenerateRequestBody;
}

describe("One Each checkbox", () => {
  it("is a single checkbox with a tooltip that says what it does, replacing the level dropdown", () => {
    mount();
    const box = screen.getByRole("checkbox", { name: /one each/i }) as HTMLInputElement;
    expect(box.checked).toBe(false);
    const tip = box.closest("label")?.getAttribute("title") ?? "";
    expect(tip).toMatch(/one track per artist/i);
    expect(tip).toMatch(/seed artists count/i);
    expect(screen.queryByText("artist diversity")).toBeNull();
    expect(screen.queryByRole("option", { name: "one each" })).toBeNull();
  });

  it("sends weighted when off and one_per_artist when on, and no gamma", () => {
    const onSubmit = mount();
    const off = submitted(onSubmit);
    expect(off.artist_diversity_mode).toBe("weighted");
    fireEvent.click(screen.getByRole("checkbox", { name: /one each/i }));
    const on = submitted(onSubmit);
    expect(on.artist_diversity_mode).toBe("one_per_artist");
    for (const body of [off, on]) {
      expect(body).not.toHaveProperty("diversity_gamma");
      expect(body).not.toHaveProperty("artist_variety");
    }
    expect(localStorage.getItem("pg_one_each")).toBe("true");
  });

  it("keeps One Each for a user whose saved dropdown level was 'one each'", () => {
    localStorage.setItem("pg_diversity_level", "5");
    const onSubmit = mount();
    expect((screen.getByRole("checkbox", { name: /one each/i }) as HTMLInputElement).checked).toBe(true);
    expect(submitted(onSubmit).artist_diversity_mode).toBe("one_per_artist");
    expect(localStorage.getItem("pg_diversity_level")).toBeNull();
  });

  it.each(["0", "2", "4"])("starts unchecked for a saved dropdown level of %s", (level) => {
    localStorage.setItem("pg_diversity_level", level);
    const onSubmit = mount();
    expect((screen.getByRole("checkbox", { name: /one each/i }) as HTMLInputElement).checked).toBe(false);
    expect(submitted(onSubmit).artist_diversity_mode).toBe("weighted");
  });

  it("is available in seeds mode as well", () => {
    const onSubmit = mount(vi.fn(), "seeds");
    fireEvent.click(screen.getByRole("checkbox", { name: /one each/i }));
    expect(submitted(onSubmit).artist_diversity_mode).toBe("one_per_artist");
  });
});

describe("Style popover", () => {
  it("no longer offers a Spread selector", () => {
    localStorage.setItem("pg_artist_variety", JSON.stringify("sprawling"));
    // jsdom has no layout, and the popover closes itself when its trigger has no box.
    vi.spyOn(HTMLElement.prototype, "getClientRects").mockReturnValue([{}] as unknown as DOMRectList);
    mount();
    fireEvent.click(screen.getAllByRole("button", { name: /^style/i })[0]);
    const card = document.getElementById("style-popover-card")!;
    expect(card).not.toBeNull();
    expect(within(card).queryByText(/spread/i)).toBeNull();
    expect(within(card).queryByRole("combobox")).toBeNull();
    expect(within(card).getByText(/lean toward genres/i)).toBeTruthy();
    expect(localStorage.getItem("pg_artist_variety")).toBeNull();
  });
});
