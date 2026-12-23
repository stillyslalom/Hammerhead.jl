// Small view preferences, such as which sections of a page are collapsed. They stay in the
// browser's storage on the user's machine and never enter a session file.

import { useCallback, useSyncExternalStore } from "react";

const PREFIX = "hammerhead.pref.";

const listeners = new Set<() => void>();
// The values for a page whose storage is unavailable, and the cache of every value read.
const memory = new Map<string, string>();

function read(key: string): string | null {
  const cached = memory.get(key);
  if (cached !== undefined) return cached;
  try {
    const stored = globalThis.localStorage?.getItem(PREFIX + key) ?? null;
    if (stored !== null) memory.set(key, stored);
    return stored;
  } catch {
    return null;
  }
}

/** The stored flag `key`, or `fallback` when none is stored. */
export function getFlag(key: string, fallback: boolean): boolean {
  const text = read(key);
  return text === null ? fallback : text === "1";
}

export function setFlag(key: string, on: boolean): void {
  setText(key, on ? "1" : "0");
}

/** The stored text `key`, or `fallback` when none is stored. */
export function getText(key: string, fallback: string): string {
  return read(key) ?? fallback;
}

export function setText(key: string, text: string): void {
  memory.set(key, text);
  try {
    globalThis.localStorage?.setItem(PREFIX + key, text);
  } catch {
    // A preference is a convenience, so a full or disabled store is not an error.
  }
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** A stored flag and the function that sets it. Every component that reads the flag follows a change. */
export function useFlag(key: string, fallback: boolean): [boolean, (on: boolean) => void] {
  const value = useSyncExternalStore(subscribe, () => getFlag(key, fallback));
  const set = useCallback((on: boolean) => setFlag(key, on), [key]);
  return [value, set];
}
