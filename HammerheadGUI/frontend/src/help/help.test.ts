import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { closeHelp, hasTopic, helpStore, hint, openHelp, pageOf, searchHelp } from "./help";
import { parseMarkdown, parseSpans } from "./markdown";
import { pages } from "./topics";

const items = pages.flatMap((page) => page.items);

/** The page's sources without comments, by path. The generated protocol, the Help topics, and the tests are left out. */
function sources(): Map<string, string> {
  const root = fileURLToPath(new URL("..", import.meta.url));
  const found = new Map<string, string>();
  const walk = (dir: string): void => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) walk(path);
      else if (/\.tsx?$/.test(entry.name) && !/\.test\.ts$|^protocol\.ts$|^topics\.ts$/.test(entry.name)) {
        found.set(path.slice(root.length), readFileSync(path, "utf8").replace(/\/\*[\s\S]*?\*\//g, "").replace(/(^|\s)\/\/.*$/gm, "$1"));
      }
    }
  };
  walk(root);
  return found;
}

const code = sources();
const matches = (pattern: RegExp): string[] => [...code.values()].flatMap((text) => [...text.matchAll(pattern)].map((match) => match[1]));
/** Whether a text contains more than one sentence. */
const sentences = (text: string): boolean => /[.!?:] [A-Z]/.test(text);

describe("the Help topics", () => {
  it("have distinct keys that start with the page's key", () => {
    expect(new Set(items.map((item) => item.key)).size).toBe(items.length);
    expect(pages.flatMap((page) => page.items.filter((item) => !item.key.startsWith(`${page.key}.`)))).toEqual([]);
    expect(pageOf("prepare.mask")).toBe(pages.findIndex((page) => page.key === "prepare"));
  });

  it("cover every topic that the window names, and are all reachable", () => {
    const named = new Set(matches(/(?:help=|openHelp\()"([\w.]+)"/g));
    expect(named.size).toBeGreaterThan(15);
    expect([...named].filter((key) => !hasTopic(key))).toEqual([]);
    // The Help menu's first entry opens the remaining topic.
    expect(items.map((item) => item.key).filter((key) => !named.has(key))).toEqual(["start.steps"]);
  });

  it("have a hint of one short line and no long paragraph", () => {
    expect(items.filter((item) => item.tip === "" || item.tip.length > 64).map((item) => item.key)).toEqual([]);
    expect(items.filter((item) => item.text.split(/\n\s*\n/).some((paragraph) => !/^\s*(-|\d+\.) /.test(paragraph) && paragraph.length > 420)).map((item) => item.key)).toEqual([]);
  });

  it("use only the Markdown that the panel draws", () => {
    expect(items.flatMap((item) => item.text.split("\n")).filter((line) => /^#|\]\(|^\s+[-\d]/.test(line))).toEqual([]);
  });
});

describe("the text of the window", () => {
  // An explanation belongs in Help, a tooltip is one line, and the pages show states only.
  it("has tooltips of one short line, with a second line for another gesture", () => {
    const tips = matches(/\b(?:tip|title)(?:=|: )\{?"([^"\n]*)"/g).flatMap((tip) => tip.split("\\n"));
    expect(tips.length).toBeGreaterThan(40);
    expect(tips.filter((tip) => tip.length > 64)).toEqual([]);
  });

  it("has no instructions on the settings pages", () => {
    const notes = [...matches(/<Note[^>]*? text="([^"]*)"/g), ...matches(/<p className="note[^"]*">([^<{]+)<\/p>/g)];
    expect(notes.length).toBeGreaterThan(5);
    expect(notes.filter((note) => note.length > 48 || sentences(note) || /^(Click|Choose|Draw|Enter|Add|Start) /.test(note))).toEqual([]);
  });

  it("has bare unit columns", () => {
    expect(matches(/ unit="([^"]*)"/g).filter((unit) => /[=,(]|\d/.test(unit))).toEqual([]);
  });

  it("has no middle dot", () => {
    expect([...code].filter(([, text]) => text.includes("·")).map(([path]) => path)).toEqual([]);
    expect(items.filter((item) => `${item.title}${item.tip}${item.text}`.includes("·"))).toEqual([]);
  });
});

describe("the Help panel's state", () => {
  it("opens at a topic, and at the first page for an unknown one", () => {
    const { request } = helpStore.getState();
    openHelp("prepare.mask");
    expect(helpStore.getState()).toEqual({ open: true, topic: "prepare.mask", request: request + 1 });
    openHelp("no.such.topic");
    expect(helpStore.getState()).toEqual({ open: true, topic: "", request: request + 2 });
    closeHelp();
    expect(helpStore.getState().open).toBe(false);
    expect([hint("prepare.mask") !== "", hint("no.such.topic")]).toEqual([true, ""]);
  });

  it("finds the topics that contain every word", () => {
    expect(searchHelp("  ")).toEqual([]);
    expect(searchHelp("ZERO padding").map(({ item }) => item.key)).toContain("passes.correlation");
    expect(searchHelp("zzzznotaword")).toEqual([]);
  });
});

describe("the Markdown of a topic", () => {
  it("splits a line into spans", () => {
    expect(parseSpans("Press **F** or *Enter* with `x`.").map((span) => [span.text, span.style])).toEqual([
      ["Press ", "plain"],
      ["F", "bold"],
      [" or ", "plain"],
      ["Enter", "italic"],
      [" with ", "plain"],
      ["x", "code"],
      [".", "plain"],
    ]);
  });

  it("splits a text into paragraphs and lists", () => {
    const blocks = parseMarkdown("One line\nof a paragraph.\n\n- first\n- second\n\n1. step\nThen text.");
    expect(blocks.map((block) => block.kind)).toEqual(["paragraph", "bullets", "numbers", "paragraph"]);
  });
});
