import { useEffect, useState } from "react";
import { useStore } from "zustand";
import { useSession } from "../session/session";

/**
 * A text box for a value that the presenter formats and parses, so the box stores only the
 * text in progress. An edit is committed on Enter or when the box loses the keyboard, and
 * Escape restores the value. The presenter rejects an edit by showing the value again,
 * which resets the text here.
 */
export function EditBox({ value, onCommit, className, disabled, placeholder, ...aria }: { value: string; onCommit: (text: string) => void; className?: string; disabled?: boolean; placeholder?: string; "aria-label"?: string }) {
  const session = useSession();
  const reshow = useStore(session.store, (s) => s.reshow);
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value, reshow]);
  const commit = () => {
    if (draft === value) return;
    onCommit(draft);
  };
  return (
    <input
      className={className}
      value={draft}
      disabled={disabled}
      placeholder={placeholder}
      spellCheck={false}
      {...aria}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === "Enter") commit();
        else if (event.key === "Escape") setDraft(value);
      }}
    />
  );
}
