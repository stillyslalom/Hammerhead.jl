import { describe, expect, it } from "vitest";
import { MESSAGE_LIMIT, addMessage, isErrorStatus, messageTime, type StatusMessage } from "./messages";

describe("status messages", () => {
  it("lists the newest line first and skips empty lines and repeats", () => {
    let list: readonly StatusMessage[] = [];
    list = addMessage(list, "saved settings to run.toml", 1);
    list = addMessage(list, "", 2);
    list = addMessage(list, "error: no such pass", 3);
    list = addMessage(list, "error: no such pass", 4);
    expect(list.map((m) => [m.text, m.error, m.time])).toEqual([
      ["error: no such pass", true, 3],
      ["saved settings to run.toml", false, 1],
    ]);
  });

  it("keeps the newest lines up to the limit", () => {
    let list: readonly StatusMessage[] = [];
    for (let k = 0; k < MESSAGE_LIMIT + 5; k++) list = addMessage(list, `line ${k}`, k);
    expect(list.length).toBe(MESSAGE_LIMIT);
    expect(list[0].text).toBe(`line ${MESSAGE_LIMIT + 4}`);
    expect(list[MESSAGE_LIMIT - 1].text).toBe("line 5");
  });

  it("marks the presenter's error lines", () => {
    expect(isErrorStatus("error: the window must be at least 4 px")).toBe(true);
    expect(isErrorStatus("cannot open results: no such file")).toBe(true);
    expect(isErrorStatus("background failed: the frames differ in size")).toBe(true);
    expect(isErrorStatus("saved settings to run.toml")).toBe(false);
  });

  it("formats the clock time", () => {
    expect(messageTime(new Date(2026, 0, 2, 3, 4, 5).getTime())).toBe("03:04:05");
  });
});
