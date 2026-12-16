import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../lib/api";
import { QuitMixarc } from "./QuitMixarc";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

async function confirmQuit() {
  fireEvent.click(screen.getByRole("button", { name: "Quit MixArc" }));
  const dialog = await screen.findByRole("dialog", { name: "Quit MixArc" });
  fireEvent.click(screen.getByRole("button", { name: "Quit", exact: true } as never));
  return dialog;
}

describe("Quit MixArc", () => {
  it("asks first, then stops the server and says how to start it again", async () => {
    const quit = vi.spyOn(api, "quitMixarc").mockResolvedValue({ instance_id: "a" });
    vi.spyOn(api, "mixarcInstance").mockRejectedValue(new TypeError("Failed to fetch"));
    render(<QuitMixarc pollMs={10} />);
    expect(quit).not.toHaveBeenCalled();
    const dialog = await confirmQuit();
    expect(quit).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(dialog.textContent).toContain("MixArc has stopped"));
    expect(dialog.textContent).toContain("MixArc shortcut");
    expect(screen.queryByRole("button", { name: "Quit", exact: true } as never)).toBeNull();
  });

  it("shows why it could not quit and leaves MixArc running", async () => {
    vi.spyOn(api, "quitMixarc").mockRejectedValue(Object.assign(
      new Error("Wait for the current MixArc operation to finish, then quit."), { status: 409 }));
    const poll = vi.spyOn(api, "mixarcInstance");
    render(<QuitMixarc pollMs={10} />);
    await confirmQuit();
    expect((await screen.findByRole("alert")).textContent).toContain("Wait for the current MixArc operation");
    expect(poll).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Quit", exact: true } as never)).toBeTruthy();
  });

  it("is offered only in a tab opened on the host computer", () => {
    const { container } = render(<QuitMixarc host="192.168.1.120" />);
    expect(container.innerHTML).toBe("");
  });
});
