// The session's recent status lines, for the Messages panel. The
// status bar shows only the newest line, cut at the window's edge, so the list keeps each line
// in full. The page collects the lines from the presenter's `status` property.

/** One status line, with whether it reports an error and the time it arrived. */
export interface StatusMessage {
  text: string;
  error: boolean;
  /** Milliseconds since the epoch. */
  time: number;
}

/** The most lines that the Messages panel keeps. */
export const MESSAGE_LIMIT = 50;

/**
 * Return whether a status line reports an error. The presenter starts a failed command's
 * line with "error:", and a failed job says so after its subject.
 */
export function isErrorStatus(text: string): boolean {
  return /^(error:|cannot )/i.test(text) || /\bfailed:/.test(text);
}

/**
 * Return the list with `text` added first. An empty line, or a repeat of the newest line,
 * leaves the list unchanged. The list keeps the newest `MESSAGE_LIMIT` lines.
 */
export function addMessage(list: readonly StatusMessage[], text: string, time: number): readonly StatusMessage[] {
  if (text === "" || list[0]?.text === text) return list;
  return [{ text, error: isErrorStatus(text), time }, ...list.slice(0, MESSAGE_LIMIT - 1)];
}

/** The clock time of a message, as hours, minutes, and seconds. */
export function messageTime(time: number): string {
  const d = new Date(time);
  const two = (n: number) => String(n).padStart(2, "0");
  return `${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}`;
}
