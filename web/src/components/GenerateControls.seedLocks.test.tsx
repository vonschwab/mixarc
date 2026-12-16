import { describe, it, expect, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup } from "@testing-library/react";
import { GenerateControls } from "./GenerateControls";
import type { GenerateRequestBody } from "../lib/types";

afterEach(() => { cleanup(); localStorage.clear(); vi.restoreAllMocks(); });

const SEEDS = { seedTrackIds: ["t1", "t2", "t3"], seedDisplays: ["A - X", "B - Y", "C - Z"] };

function generate(props: Partial<Parameters<typeof GenerateControls>[0]>): GenerateRequestBody {
  const onSubmit = vi.fn();
  render(
    <GenerateControls
      mode="seeds"
      onModeChange={() => {}}
      seedTrackIds={[]}
      seedDisplays={[]}
      onSubmit={onSubmit}
      busy={false}
      {...props}
    />,
  );
  fireEvent.click(screen.getByTestId("generate-playlist"));
  expect(onSubmit).toHaveBeenCalledTimes(1);
  return onSubmit.mock.calls[0][0];
}

describe("GenerateControls seed_positions", () => {
  it("sends First as 0 and Last as -1 in seeds mode", () => {
    const body = generate({ ...SEEDS, seedPositions: { t1: 0, t3: -1 } });
    expect(body.seed_positions).toEqual({ t1: 0, t3: -1 });
    expect(body.seed_track_ids).toEqual(["t1", "t2", "t3"]);
  });

  it("sends a single lock on its own", () => {
    expect(generate({ ...SEEDS, seedPositions: { t2: -1 } }).seed_positions).toEqual({ t2: -1 });
  });

  it("omits the field when nothing is locked", () => {
    expect(generate({ ...SEEDS, seedPositions: {} })).not.toHaveProperty("seed_positions");
    cleanup();
    expect(generate({ ...SEEDS })).not.toHaveProperty("seed_positions");
  });

  it("omits the field outside seeds mode, even if locks are left over", () => {
    for (const mode of ["artist", "genre", "history"] as const) {
      cleanup();
      const body = generate({ mode, ...SEEDS, seedPositions: { t1: 0 } });
      expect(body).not.toHaveProperty("seed_positions");
    }
  });

  it("never sends a lock for a seed that is no longer in the list", () => {
    const body = generate({ ...SEEDS, seedPositions: { t1: 0, gone: -1 } });
    expect(body.seed_positions).toEqual({ t1: 0 });
    cleanup();
    expect(generate({ ...SEEDS, seedPositions: { gone: -1 } })).not.toHaveProperty("seed_positions");
  });

  it("omits the field with a single seed", () => {
    const body = generate({ seedTrackIds: ["t1"], seedDisplays: ["A - X"], seedPositions: { t1: 0 } });
    expect(body).not.toHaveProperty("seed_positions");
  });
});
