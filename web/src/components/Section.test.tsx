import { describe, it, expect, afterEach, vi } from "vitest";
import { render, screen, fireEvent, cleanup } from "@testing-library/react";
import { computeAccessibleDescription, computeAccessibleName } from "dom-accessibility-api";
import { Section } from "./Section";

afterEach(() => cleanup());

function renderSection(over: Partial<React.ComponentProps<typeof Section>> = {}) {
  const onToggle = vi.fn();
  render(
    <Section id="x" title="Things" folded={false} onToggle={onToggle} bodyMin={72} {...over}>
      <p>inside</p>
    </Section>,
  );
  return { onToggle };
}

describe("Section", () => {
  it("reports open and folded through aria-expanded", () => {
    renderSection();
    expect(screen.getByTestId("fold-x").getAttribute("aria-expanded")).toBe("true");
    cleanup();
    renderSection({ folded: true });
    expect(screen.getByTestId("fold-x").getAttribute("aria-expanded")).toBe("false");
  });

  it("wires the button to its body", () => {
    renderSection();
    const btn = screen.getByTestId("fold-x");
    expect(btn.getAttribute("aria-controls")).toBe("x-body");
    expect(screen.getByTestId("body-x").id).toBe("x-body");
    expect(btn.getAttribute("type")).toBe("button");
  });

  it("calls onToggle once per click", () => {
    const { onToggle } = renderSection();
    fireEvent.click(screen.getByTestId("fold-x"));
    expect(onToggle).toHaveBeenCalledTimes(1);
  });

  it("keeps the body mounted but hidden when folded", () => {
    renderSection({ folded: true });
    const body = screen.getByTestId("body-x");
    expect(body.hasAttribute("hidden")).toBe(true);
    expect(screen.getByText("inside")).toBeTruthy();
    expect(screen.getByTestId("section-x").hasAttribute("data-folded")).toBe(true);
  });

  it("shows the body when open", () => {
    renderSection();
    expect(screen.getByTestId("body-x").hasAttribute("hidden")).toBe(false);
    expect(screen.getByTestId("section-x").hasAttribute("data-folded")).toBe(false);
  });

  it("keeps the right slot outside the fold button", () => {
    renderSection({ right: <button type="button">Clear</button> });
    const clear = screen.getByRole("button", { name: "Clear" });
    expect(screen.getByTestId("fold-x").contains(clear)).toBe(false);
    fireEvent.click(clear);
  });

  it("clicking the right slot does not fold the section", () => {
    const { onToggle } = renderSection({ right: <button type="button">Clear</button> });
    fireEvent.click(screen.getByRole("button", { name: "Clear" }));
    expect(onToggle).not.toHaveBeenCalled();
  });

  it("shows title and summary inside the fold button", () => {
    renderSection({ summary: "8 seeds" });
    const btn = screen.getByTestId("fold-x");
    expect(btn.textContent).toContain("Things");
    expect(btn.textContent).toContain("8 seeds");
  });

  it("names the fold button by its title alone and describes it with the summary", () => {
    renderSection({ summary: "8 seeds" });
    const btn = screen.getByTestId("fold-x");
    expect(computeAccessibleName(btn)).toBe("Things");
    expect(computeAccessibleDescription(btn)).toBe("8 seeds");
    expect(screen.getByRole("button", { name: "Things" })).toBe(btn);
  });

  it("reads a summary made of several nodes as one description", () => {
    renderSection({ summary: <><span>30 tracks</span> <span>mean T 0.79</span></> });
    const btn = screen.getByTestId("fold-x");
    expect(computeAccessibleName(btn)).toBe("Things");
    expect(computeAccessibleDescription(btn)).toContain("30 tracks");
    expect(computeAccessibleDescription(btn)).toContain("mean T 0.79");
  });

  it("has no description reference when there is no summary", () => {
    renderSection();
    const btn = screen.getByTestId("fold-x");
    expect(btn.hasAttribute("aria-describedby")).toBe(false);
    expect(computeAccessibleName(btn)).toBe("Things");
  });

  it("gives each section its own title and summary ids", () => {
    render(
      <>
        <Section id="a" title="A" summary="one" folded={false} onToggle={() => {}} bodyMin={72}><p /></Section>
        <Section id="b" title="B" summary="two" folded={false} onToggle={() => {}} bodyMin={72}><p /></Section>
      </>,
    );
    expect(computeAccessibleName(screen.getByTestId("fold-a"))).toBe("A");
    expect(computeAccessibleName(screen.getByTestId("fold-b"))).toBe("B");
    expect(computeAccessibleDescription(screen.getByTestId("fold-a"))).toBe("one");
    expect(computeAccessibleDescription(screen.getByTestId("fold-b"))).toBe("two");
  });

  it("is a native focusable button, so Enter and Space operate it in a browser", () => {
    // jsdom does not turn Enter on a button into a click and there is no
    // user-event here, so pin the facts that make the native behaviour work.
    renderSection();
    const btn = screen.getByTestId("fold-x");
    btn.focus();
    expect(document.activeElement).toBe(btn);
    expect(btn.tagName).toBe("BUTTON");
    expect((btn as HTMLButtonElement).disabled).toBe(false);
    expect(btn.getAttribute("tabindex")).not.toBe("-1");
  });

  it("sizes a fixed body in px with its minimum, and hands out the body ref", () => {
    const ref = { current: null as HTMLDivElement | null };
    renderSection({ bodyHeight: 166, bodyRef: ref });
    const body = screen.getByTestId("body-x");
    expect(body.style.height).toBe("166px");
    expect(body.style.minHeight).toBe("72px");
    expect(ref.current).toBe(body);
  });

  it("lets a growing body take what is left instead of a fixed height", () => {
    renderSection({ grow: true, bodyHeight: 166 });
    const body = screen.getByTestId("body-x");
    expect(body.style.height).toBe("");
    expect(body.className).toContain("flex-1");
  });

  it("scrolls the body by default, containing the overscroll, and can opt out", () => {
    renderSection();
    expect(screen.getByTestId("body-x").className).toContain("overflow-y-auto");
    expect(screen.getByTestId("body-x").className).toContain("overscroll-contain");
    cleanup();
    renderSection({ bodyScrolls: false });
    expect(screen.getByTestId("body-x").className).not.toContain("overflow-y-auto");
  });

  it("never clips its header or makes a stacking context", () => {
    renderSection();
    const cls = screen.getByTestId("section-x").className;
    expect(cls).not.toContain("overflow-hidden");
    expect(cls).not.toMatch(/\bz-\d|\bisolate\b|\bopacity-|\btransform\b/);
  });

  it("keeps the fold button 44 px tall on any pointer when asked, and leaves other sections alone", () => {
    renderSection({ tallHeader: true });
    const tall = screen.getByTestId("fold-x").className.split(/\s+/);
    expect(tall).toContain("min-h-11");
    expect(tall).not.toContain("min-h-9");
    cleanup();
    renderSection();
    const plain = screen.getByTestId("fold-x").className.split(/\s+/);
    expect(plain).toContain("min-h-9");
    expect(plain).toContain("pointer-coarse:min-h-11");
    expect(plain).not.toContain("min-h-11");
  });
});
