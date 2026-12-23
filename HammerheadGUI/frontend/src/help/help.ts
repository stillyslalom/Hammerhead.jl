// Lookups into the Help topics of `topics.ts`, and the topic that the Help panel shows.

import { createStore } from "zustand/vanilla";
import { pages, type HelpItem } from "./topics";

const items = new Map(pages.flatMap((page) => page.items.map((item) => [item.key, item] as const)));
const pageIndex = new Map(pages.flatMap((page, k) => page.items.map((item) => [item.key, k] as const)));

export const hasTopic = (key: string): boolean => items.has(key);

/** A topic's one-line hint, or `""` for an unknown topic. */
export const hint = (key: string): string => items.get(key)?.tip ?? "";

/** The index into `pages` of a topic's page, or 0 for an unknown topic. */
export const pageOf = (key: string): number => pageIndex.get(key) ?? 0;

export interface HelpState {
  open: boolean;
  /** The topic to show, or "" for the first page. */
  topic: string;
  /** Counts the requests, so a second request for the same topic scrolls to it again. */
  request: number;
}

export const helpStore = createStore<HelpState>(() => ({ open: false, topic: "", request: 0 }));

/** Open the Help panel at `topic`. An unknown topic opens the first page. */
export function openHelp(topic = ""): void {
  helpStore.setState((state) => ({ open: true, topic: hasTopic(topic) ? topic : "", request: state.request + 1 }));
}

export function closeHelp(): void {
  helpStore.setState({ open: false });
}

export interface FoundTopic {
  item: HelpItem;
  /** The title of the topic's page. */
  page: string;
}

/** The topics whose title, hint, or text contains each word of `query`. An empty query finds nothing. */
export function searchHelp(query: string): FoundTopic[] {
  const words = query.toLowerCase().split(/\s+/).filter((word) => word !== "");
  if (words.length === 0) return [];
  return pages.flatMap((page) =>
    page.items
      .filter((item) => {
        const text = `${item.title} ${item.tip} ${item.text}`.toLowerCase();
        return words.every((word) => text.includes(word));
      })
      .map((item) => ({ item, page: page.title })),
  );
}
