import { describe, expect, it } from "vitest";
import { rangeOf } from "./FileDialog";
import { SAVE_SETTINGS, extensionOf, joinPath, matches, sizeText, withExtension } from "./files";
import { completeLayout, paneShortcut, PANELS, recordingKey, type KeyStroke } from "./layout";
import { runText, testText } from "./TopBar";

const key = (name: string, held: Partial<KeyStroke> = {}): KeyStroke => ({ key: name, ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, ...held });

describe("the files", () => {
  it("join with the folder's separator", () => {
    expect(joinPath("/data/run", "a.tif")).toBe("/data/run/a.tif");
    expect(joinPath("/", "a.tif")).toBe("/a.tif");
    expect(joinPath("C:\\data", "a.tif")).toBe("C:\\data\\a.tif");
    expect(joinPath("C:\\", "a.tif")).toBe("C:\\a.tif");
  });

  it("match a filter's extensions in any case", () => {
    const filter = { name: "Images", extensions: ["tif"] };
    const file = (name: string, folder = false) => ({ name, folder, size: 1 });
    expect([matches(file("A.TIF"), filter), matches(file("a.png"), filter), matches(file("sub", true), filter), matches(file("a.png"), { name: "All", extensions: [] })]).toEqual([true, false, true, true]);
    expect(extensionOf("/a.b/c")).toBe("");
  });

  it("get the filter's extension when they have none of it", () => {
    const [toml] = SAVE_SETTINGS.filters;
    expect([withExtension("run", toml), withExtension("run.toml", toml), withExtension("run.1", toml)]).toEqual(["run.toml", "run.toml", "run.1.toml"]);
  });

  it("have short sizes", () => {
    expect([sizeText(12), sizeText(524_300), sizeText(1_638_000), sizeText(999_960)]).toEqual(["12 B", "524 kB", "1.6 MB", "1.0 MB"]);
  });

  it("are chosen as a range from the last clicked one", () => {
    expect(rangeOf(["a", "b", "c", "d"], "c", "a")).toEqual(["a", "b", "c"]);
    expect(rangeOf(["a", "b"], null, "b")).toEqual(["b"]);
  });
});

describe("the keys", () => {
  it("toggle the panes with Ctrl", () => {
    expect([paneShortcut(key("b", { ctrlKey: true })), paneShortcut(key("I", { metaKey: true })), paneShortcut(key("b")), paneShortcut(key("j", { ctrlKey: true, shiftKey: true }))]).toEqual(["left", "right", null, null]);
  });

  it("step through the recording without a modifier", () => {
    expect(recordingKey(key("ArrowRight"))).toEqual({ pair: 1 });
    expect(recordingKey(key("ArrowLeft", { shiftKey: true }))).toEqual({ frame: "a" });
    expect(recordingKey(key("B"))).toEqual({ frame: "b" });
    expect(recordingKey(key("b", { ctrlKey: true }))).toBeNull();
  });
});

describe("the commands' texts", () => {
  it("name what they process", () => {
    expect([testText("sequence", 3), testText("tracking", 2), testText("ensemble", 1)]).toEqual(["Test pair 3", "Test tracking from pair 2", "Test ensemble"]);
    expect([runText("sequence", 1, 2), runText("ensemble", 6, 12), runText("tracking", 6, 12)]).toEqual(["Run 1 pair", "Run ensemble of 6 pairs", "Track through 12 frames"]);
  });
});

describe("a saved layout", () => {
  it("fits only with every panel of this version", () => {
    const panels = Object.fromEntries(PANELS.map(({ id }) => [id, {}]));
    expect(completeLayout(JSON.stringify({ panels }))).toBe(true);
    const { reading: _, ...earlier } = panels;
    expect(completeLayout(JSON.stringify({ panels: { ...earlier, profile: {} } }))).toBe(false);
    expect(completeLayout("{}")).toBe(false);
    expect(completeLayout("not JSON")).toBe(false);
  });
});
