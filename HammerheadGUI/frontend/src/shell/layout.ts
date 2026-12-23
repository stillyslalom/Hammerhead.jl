// The window's pane layout: the viewers in the center, and the session outline, the
// settings, and the output in collapsible groups at the left, right, and bottom edges. The
// layout stays on the user's machine and never enters a settings or results file.

import type { DockviewApi } from "dockview-react";

/** The collapsible panes at the window's edges. */
export type Pane = "left" | "right" | "bottom";
export const PANES: readonly Pane[] = ["left", "right", "bottom"];

/** Every panel, with the pane or the center that it opens in. No panel can be closed. */
export const PANELS = [
  { id: "image", title: "Image", place: "center" },
  { id: "results", title: "Results", place: "center" },
  { id: "outline", title: "Session", place: "left" },
  { id: "inspector", title: "Settings", place: "right" },
  { id: "test", title: "Pair test", place: "bottom" },
  { id: "run", title: "Run", place: "bottom" },
  { id: "reading", title: "Reading", place: "bottom" },
  { id: "messages", title: "Messages", place: "bottom" },
] as const;

export interface KeyStroke {
  key: string;
  ctrlKey: boolean;
  metaKey: boolean;
  shiftKey: boolean;
  altKey: boolean;
}

/** The pane that a keyboard shortcut toggles: Ctrl+B, Ctrl+I, and Ctrl+J for the left, right, and bottom. */
export function paneShortcut(stroke: KeyStroke): Pane | null {
  if (stroke.altKey || stroke.shiftKey || !(stroke.ctrlKey || stroke.metaKey)) return null;
  return ({ b: "left", i: "right", j: "bottom" } as Record<string, Pane>)[stroke.key.toLowerCase()] ?? null;
}

/** The height of the tab strips in pixels (`styles.css`), and the size of a collapsed pane. */
const HEADER = 28;

/** The step through the recording that a key makes: a pair back or forward, or frame A or B. */
export function recordingKey(stroke: KeyStroke): { pair: -1 | 1 } | { frame: "a" | "b" } | null {
  if (stroke.altKey || stroke.ctrlKey || stroke.metaKey) return null;
  if (stroke.key === "ArrowLeft") return stroke.shiftKey ? { frame: "a" } : { pair: -1 };
  if (stroke.key === "ArrowRight") return stroke.shiftKey ? { frame: "b" } : { pair: 1 };
  const key = stroke.key.toLowerCase();
  return key === "a" || key === "b" ? { frame: key } : null;
}

/** Whether a key event's target uses the keys itself: a text box, a list, or a slider. */
export function editingText(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName) || target.getAttribute("role") === "listbox";
}

/** Where the layout is kept between visits. */
export interface LayoutStore {
  load(): string | null;
  save(text: string): void;
}

const LAYOUT_KEY = "hammerhead.layout.1";

/** The browser's local storage. A browser that blocks storage saves no layout. */
export const browserLayoutStore: LayoutStore = {
  load() {
    try {
      return window.localStorage.getItem(LAYOUT_KEY);
    } catch {
      return null;
    }
  },
  save(text) {
    try {
      window.localStorage.setItem(LAYOUT_KEY, text);
    } catch {
      // The layout is a convenience, so a full or disabled store is not an error.
    }
  },
};

/** Build the default layout in an empty dock. */
export function buildDefaultLayout(api: DockviewApi): void {
  // The viewers keep their canvas while another tab covers them.
  api.addPanel({ id: "image", component: "image", title: "Image", renderer: "always" });
  api.addPanel({ id: "results", component: "results", title: "Results", renderer: "always", inactive: true, position: { referencePanel: "image", direction: "within" } });
  const groups = {
    left: api.addEdgeGroup("left", { id: "left", initialSize: 215, minimumSize: 170, collapsedSize: HEADER }),
    right: api.addEdgeGroup("right", { id: "right", initialSize: 365, minimumSize: 320, collapsedSize: HEADER }),
    bottom: api.addEdgeGroup("bottom", { id: "bottom", initialSize: 200, minimumSize: 110, collapsedSize: HEADER, collapsed: true }),
  };
  for (const { id, title, place } of PANELS) {
    if (place === "center") continue;
    api.addPanel({ id, component: id, title, inactive: true, position: { referenceGroup: groups[place].id } });
  }
  for (const id of ["outline", "inspector", "test", "image"]) api.getPanel(id)?.api.setActive();
  for (const pane of PANES) placeHeader(api, pane);
}

/** Put the tabs along the top of an open pane, and down the narrow strip of a collapsed side pane. */
export function placeHeader(api: DockviewApi, pane: Pane): void {
  const group = api.getEdgeGroup(pane);
  if (group === undefined) return;
  const position = pane !== "bottom" && group.isCollapsed() ? pane : "top";
  if (group.getHeaderPosition() !== position) group.setHeaderPosition(position);
}

/** Whether `text` is a saved layout with every panel of `PANELS`. A layout of an earlier version may lack one. */
export function completeLayout(text: string): boolean {
  try {
    const { panels } = JSON.parse(text) as { panels?: Record<string, unknown> };
    return panels !== undefined && PANELS.every(({ id }) => id in panels);
  } catch {
    return false;
  }
}

/** Restore a saved layout. Returns `false`, with the dock left empty, when there is none that fits. */
export function restoreLayout(api: DockviewApi, text: string | null): boolean {
  if (text === null || !completeLayout(text)) return false;
  try {
    api.fromJSON(JSON.parse(text));
    if (PANES.every((pane) => api.getEdgeGroup(pane) !== undefined)) return true;
  } catch {
    // An unreadable layout is discarded like an incomplete one.
  }
  api.clear();
  for (const pane of PANES) if (api.getEdgeGroup(pane) !== undefined) api.removeEdgeGroup(pane);
  return false;
}

export function togglePane(api: DockviewApi, pane: Pane): void {
  const group = api.getEdgeGroup(pane);
  if (group === undefined) return;
  if (group.isCollapsed()) group.expand();
  else group.collapse();
}

/** Bring a panel to the front, and expand its pane if it is collapsed. */
export function showPanel(api: DockviewApi, id: string): void {
  const panel = api.getPanel(id);
  if (panel === undefined) return;
  for (const pane of PANES) {
    const group = api.getEdgeGroup(pane);
    if (group?.isCollapsed() === true && group.id === panel.group.id) group.expand();
  }
  panel.api.setActive();
}
