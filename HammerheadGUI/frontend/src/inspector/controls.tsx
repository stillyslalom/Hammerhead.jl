// The parts of a Properties page: collapsible sections, and rows that each contain a
// label, control, and unit. A row is a two-column grid, and a unit that does not fit beside its box
// wraps under it, so no text and no box is clipped at the pane's smallest width.

import { createContext, useContext, useEffect, useId, useMemo, useState, type Dispatch, type ReactNode, type SetStateAction, type SyntheticEvent } from "react";
import { hasTopic, hint, openHelp } from "../help/help";
import { isErrorStatus } from "../shell/messages";
import { EditBox } from "./EditBox";
import { useFlag } from "../prefs";

/** An ⓘ beside a heading or a control. A hover shows the topic's one-line hint, and a click opens Help at the topic. */
export function Info({ topic }: { topic: string }) {
  if (!hasTopic(topic)) return null;
  return (
    <button type="button" className="info" title={`${hint(topic)}\nClick for Help`} aria-label={`Help: ${hint(topic)}`} onClick={() => openHelp(topic)}>
      ⓘ
    </button>
  );
}

/** The heading of a page, with an ⓘ for the topic `help`. */
export function Heading({ title, help }: { title: string; help?: string }) {
  return (
    <h2>
      {title}
      {help !== undefined && <Info topic={help} />}
    </h2>
  );
}

/**
 * A collapsible section of a page. `help` is the topic of an ⓘ beside the title. `id` identifies the section's stored state, so a section
 * stays collapsed between visits. `actions` contains the compact
 * heading buttons. With `collapsed`, the section is closed until it is first opened.
 */
export function Section({ id, title, help, actions, collapsed, children }: { id: string; title: string; help?: string; actions?: ReactNode; collapsed?: boolean; children: ReactNode }) {
  const [open, setOpen] = useFlag(`section.${id}`, collapsed !== true);
  const body = useId();
  return (
    <section className="inspector-section">
      <header>
        <button type="button" className="section-toggle" aria-expanded={open} aria-controls={body} onClick={() => setOpen(!open)}>
          <svg viewBox="0 0 12 12" width="10" height="10" aria-hidden="true" style={{ transform: open ? "rotate(90deg)" : undefined }}>
            <path d="M4.5 2.5 8 6 4.5 9.5" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          {title}
        </button>
        {help !== undefined && <Info topic={help} />}
        {actions !== undefined && <span className="section-actions">{actions}</span>}
      </header>
      {open && (
        <div className="section-body" id={body}>
          {children}
        </div>
      )}
    </section>
  );
}

/**
 * A row with the label, then the control with its unit. With `fit`, the control retains the
 * width of its content, and it moves under the label when the two do not fit on one
 * line. A list uses this, so the pane never cuts the chosen entry short.
 */
export function Row({ label, tip, help, unit, fit, children }: { label: ReactNode; tip?: string; help?: string; unit?: string; fit?: boolean; children: ReactNode }) {
  return (
    <div className="row" title={tip}>
      <span className="row-label">
        {label}
        {help !== undefined && <Info topic={help} />}
      </span>
      <span className={fit === true ? "row-value fit" : "row-value"}>
        {children}
        {unit !== undefined && unit !== "" && <span className="row-unit">{unit}</span>}
      </span>
    </div>
  );
}

/**
 * This context stores the page's error and the last edited text row. Each page passes its
 * error to `ErrorText`. The error is drawn under the edited row, or at the bottom of the
 * pane when no row has been edited since the last click on another control.
 */
export interface EditedField {
  /** This field is the last edited text row's `useId`, or `null` when no row is claimed. */
  row: string | null;
  setRow: (row: string | null) => void;
  error: string;
  setError: Dispatch<SetStateAction<string>>;
}

export const EditedFieldContext = createContext<EditedField | null>(null);

/**
 * Track the edited text row and the page's error for the rows in `children`. The claim is
 * released after a click or a change on any control other than a text box, so an error
 * caused by a button is shown at the bottom of the pane. The claim is also released when
 * `page`, the selection, changes.
 */
export function EditedFieldScope({ page, children }: { page: string; children: ReactNode }) {
  const [row, setRow] = useState<string | null>(null);
  const [error, setError] = useState("");
  useEffect(() => setRow(null), [page]);
  const release = (event: SyntheticEvent) => {
    const target = event.target as HTMLElement;
    if (!(target instanceof HTMLInputElement && target.type === "text")) setRow(null);
  };
  const value = useMemo(() => ({ row, setRow, error, setError }), [row, error]);
  return (
    <EditedFieldContext.Provider value={value}>
      <div className="edited-field-scope" onClickCapture={release} onChangeCapture={release}>
        {children}
      </div>
    </EditedFieldContext.Provider>
  );
}

/**
 * A row with a text box for a value that the presenter formats and parses. A rejected edit's
 * error is shown under the row. An empty box shows `placeholder` in gray.
 */
export function TextRow({ label, value, unit, tip, disabled, placeholder, onCommit }: { label: ReactNode; value: string; unit?: string; tip?: string; disabled?: boolean; placeholder?: string; onCommit: (text: string) => void }) {
  const id = useId();
  const edited = useContext(EditedFieldContext);
  const commit = (text: string) => {
    edited?.setRow(id);
    onCommit(text);
  };
  const error = edited !== null && edited.row === id ? edited.error : "";
  return (
    <>
      <Row label={label} tip={tip} unit={unit}>
        <EditBox value={value} onCommit={commit} disabled={disabled} placeholder={placeholder === "" ? undefined : placeholder} />
      </Row>
      {error !== "" && (
        <p className="note error-text field-error" role="alert">
          {error}
        </p>
      )}
    </>
  );
}

export interface Option {
  value: string;
  text: string;
  disabled?: boolean;
}

/** A drop-down list. A `value` that is not among the options shows `placeholder`. */
export function Choice({ options, value, placeholder, tip, disabled, className, onPick }: { options: readonly Option[]; value: string; placeholder?: string; tip?: string; disabled?: boolean; className?: string; onPick: (value: string, index: number) => void }) {
  const known = options.some((option) => option.value === value);
  return (
    <select
      className={className}
      value={known ? value : ""}
      title={tip}
      disabled={disabled}
      onChange={(event) => {
        const index = options.findIndex((option) => option.value === event.target.value);
        if (index >= 0) onPick(options[index].value, index);
      }}
    >
      {!known && (
        <option value="" disabled>
          {placeholder ?? ""}
        </option>
      )}
      {options.map((option) => (
        <option key={option.value} value={option.value} disabled={option.disabled}>
          {option.text}
        </option>
      ))}
    </select>
  );
}

export function ChoiceRow({ label, tip, help, ...choice }: { label: ReactNode; tip?: string; help?: string; options: readonly Option[]; value: string; placeholder?: string; disabled?: boolean; onPick: (value: string, index: number) => void }) {
  return (
    <Row label={label} tip={tip} help={help} fit>
      <Choice {...choice} tip={tip} />
    </Row>
  );
}

/** A check box whose label wraps to the pane's width. */
export function CheckRow({ label, checked, tip, disabled, onToggle }: { label: ReactNode; checked: boolean; tip?: string; disabled?: boolean; onToggle: (on: boolean) => void }) {
  return (
    <div className="check-row" title={tip}>
      <label>
        <input type="checkbox" checked={checked} disabled={disabled} onChange={(event) => onToggle(event.target.checked)} />
        <span>{label}</span>
      </label>
    </div>
  );
}

/** A short status line, such as a summary or an outcome. An empty text shows nothing. */
export function Note({ text, tip, tone }: { text: string; tip?: string; tone?: "warning" }) {
  if (text === "") return null;
  return (
    <p className={tone === "warning" ? "note warning-text" : "note"} title={tip}>
      {text}
    </p>
  );
}

/**
 * Show a page's error. Inside an `EditedFieldScope`, the error is shown under the edited
 * text row when a row is claimed. Otherwise, it is shown on a line that remains visible at
 * the bottom of the pane.
 */
/** The outcome of a job: an error when the text reports one, and a note otherwise. */
export function StatusNote({ text }: { text: string }) {
  return isErrorStatus(text) ? <ErrorText text={text} /> : <Note text={text} />;
}

export function ErrorText({ text }: { text: string }) {
  const edited = useContext(EditedFieldContext);
  const setError = edited?.setError;
  // On a page with two error lines, the nonempty one is reported.
  useEffect(() => {
    if (setError === undefined || text === "") return;
    setError(text);
    return () => setError((shown) => (shown === text ? "" : shown));
  }, [setError, text]);
  if (text === "" || (edited !== null && edited.row !== null)) return null;
  return (
    <p className={edited === null ? "note error-text" : "note error-text sticky-error"} role="alert">
      {text}
    </p>
  );
}

/** A strip of buttons that wraps to the pane's width. */
export function Buttons({ children }: { children: ReactNode }) {
  return <div className="buttons">{children}</div>;
}

export function Button({ text, tip, disabled, primary, onClick }: { text: string; tip?: string; disabled?: boolean; primary?: boolean; onClick: () => void }) {
  return (
    <button type="button" className={primary === true ? "primary" : undefined} title={tip} disabled={disabled} onClick={onClick}>
      {text}
    </button>
  );
}

/** A row of buttons of which one is chosen. */
export function Pages({ label, pages, value, onPick }: { label: string; pages: readonly { key: string; text: string }[]; value: string; onPick: (key: string) => void }) {
  return (
    <span className="segmented" role="tablist" aria-label={label}>
      {pages.map((page) => (
        <button key={page.key} type="button" role="tab" aria-selected={page.key === value} className={page.key === value ? "pressed" : undefined} onClick={() => onPick(page.key)}>
          {page.text}
        </button>
      ))}
    </span>
  );
}

/** A row with a whole number, which the up and down keys change by `step`. */
export function NumberRow({ label, unit, tip, ...box }: { label: ReactNode; unit?: string; tip?: string } & NumberBoxProps) {
  return (
    <Row label={label} unit={unit} tip={tip}>
      <NumberBox {...box} />
    </Row>
  );
}

interface NumberBoxProps {
  value: number;
  min: number;
  max: number;
  step?: number;
  disabled?: boolean;
  tip?: string;
  label?: string;
  onPick: (value: number) => void;
}

/** A box for a whole number. An edit is committed on Enter, with the up and down keys, or when the box loses the keyboard. */
export function NumberBox({ value, min, max, step, disabled, tip, label, onPick }: NumberBoxProps) {
  const [draft, setDraft] = useState(String(value));
  useEffect(() => setDraft(String(value)), [value]);
  const commit = (text: string) => {
    const next = Math.min(Math.max(Math.round(Number(text)), min), max);
    if (text.trim() === "" || !Number.isFinite(next)) return setDraft(String(value));
    setDraft(String(next));
    if (next !== value) onPick(next);
  };
  const move = (by: number) => commit(String((Number(draft) || value) + by * (step ?? 1)));
  return (
    <input
      className="number-box"
      inputMode="numeric"
      role="spinbutton"
      aria-label={label}
      aria-valuenow={value}
      aria-valuemin={min}
      aria-valuemax={max}
      title={tip}
      value={draft}
      disabled={disabled}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={() => commit(draft)}
      onKeyDown={(event) => {
        if (event.key === "Enter") commit(draft);
        else if (event.key === "Escape") setDraft(String(value));
        else if (event.key === "ArrowUp") move(1);
        else if (event.key === "ArrowDown") move(-1);
        else return;
        event.preventDefault();
      }}
    />
  );
}
