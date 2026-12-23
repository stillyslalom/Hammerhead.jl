import { useCallback, useEffect, useRef, useState, type KeyboardEvent, type MouseEvent } from "react";
import type { FolderEntry, FolderListing } from "../protocol";
import { getText, setText } from "../prefs";
import { useSession } from "../session/session";
import { joinPath, matches, sizeText, withExtension, type FileRequest } from "./files";

export interface FilePrompt {
  request: FileRequest;
  accept: (paths: string[]) => void;
}

const LAST_FOLDER = "files.folder";
const VERBS: Record<FileRequest["kind"], string> = { open: "Open", openMany: "Open", folder: "Choose this folder", save: "Save" };

/** The names from `from` to `to` in the list, for a click with Shift held. */
export function rangeOf(names: readonly string[], from: string | null, to: string): string[] {
  const a = from === null ? -1 : names.indexOf(from);
  const b = names.indexOf(to);
  if (a < 0 || b < 0) return [to];
  return names.slice(Math.min(a, b), Math.max(a, b) + 1);
}

/** A file dialog over the folders of the session server's machine. */
export function FileDialog({ prompt, close }: { prompt: FilePrompt; close: () => void }) {
  const { request, accept } = prompt;
  const { client } = useSession();
  const dialog = useRef<HTMLDialogElement>(null);
  const [listing, setListing] = useState<FolderListing | null>(null);
  const [path, setPath] = useState("");
  const [error, setError] = useState("");
  const [filter, setFilter] = useState(0);
  const [chosen, setChosen] = useState<readonly string[]>([]);
  const [anchor, setAnchor] = useState<string | null>(null);
  const [name, setName] = useState(request.name ?? "");
  const [overwrite, setOverwrite] = useState("");

  const go = useCallback(
    (folder: string, fallback = false) => {
      client.files(folder).then(
        (next) => {
          setListing(next);
          setPath(next.path);
          setError("");
          setChosen([]);
          setAnchor(null);
          setText(LAST_FOLDER, next.path);
        },
        (reason: Error) => (fallback ? go("") : setError(reason.message)),
      );
    },
    [client],
  );
  useEffect(() => {
    dialog.current?.showModal();
    go(getText(LAST_FOLDER, ""), true);
  }, [go]);

  const shown = (listing?.entries ?? []).filter((entry) => (request.kind === "folder" ? entry.folder : matches(entry, request.filters[filter])));
  const files = shown.filter((entry) => !entry.folder).map((entry) => entry.name);
  const saved = withExtension(name.trim(), request.filters[filter]);
  const ready = listing !== null && (request.kind === "folder" || (request.kind === "save" ? name.trim() !== "" : chosen.length > 0));

  const finish = (names: readonly string[]) => {
    if (listing === null) return;
    accept(request.kind === "folder" ? [listing.path] : names.map((file) => joinPath(listing.path, file)));
    close();
  };
  const submit = () => {
    if (path !== listing?.path) return go(path);
    if (!ready) return;
    if (request.kind !== "save") return finish(files.filter((file) => chosen.includes(file)));
    // Writing over a file asks once: the second click on Save, now named Replace, writes it.
    if (listing.entries.some((entry) => entry.name === saved) && overwrite !== saved) return setOverwrite(saved);
    finish([saved]);
  };
  const pick = (entry: FolderEntry, event: MouseEvent) => {
    if (entry.folder) return;
    if (request.kind === "save") setName(entry.name);
    if (request.kind !== "openMany") return setChosen([entry.name]);
    if (event.shiftKey) return setChosen(rangeOf(files, anchor, entry.name));
    setAnchor(entry.name);
    if (event.ctrlKey || event.metaKey) setChosen(chosen.includes(entry.name) ? chosen.filter((x) => x !== entry.name) : [...chosen, entry.name]);
    else setChosen([entry.name]);
  };
  const open = (entry: FolderEntry) => {
    if (listing === null) return;
    if (entry.folder) go(joinPath(listing.path, entry.name));
    else if (request.kind !== "save") finish([entry.name]);
  };
  const onListKey = (event: KeyboardEvent) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "a" && request.kind === "openMany") {
      event.preventDefault();
      setChosen(files);
    } else if (event.key === "Backspace" && listing !== null && listing.parent !== "") go(listing.parent);
  };

  return (
    <dialog className="dialog file-dialog" ref={dialog} onClose={close}>
      <form
        method="dialog"
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
      >
        <h2>{request.title}</h2>
        <div className="file-path">
          <button type="button" title="Open the folder above" disabled={(listing?.parent ?? "") === ""} onClick={() => go(listing?.parent ?? "")}>
            ↑
          </button>
          <input aria-label="Folder" value={path} spellCheck={false} onChange={(event) => setPath(event.target.value)} />
        </div>
        {error !== "" && (
          <p className="error-text" role="alert">
            {error}
          </p>
        )}
        <div className="file-body">
          <ul className="file-places" aria-label="Places">
            {(listing?.places ?? []).map((place) => (
              <li key={place}>
                <button type="button" title={place} onClick={() => go(place)}>
                  {place}
                </button>
              </li>
            ))}
          </ul>
          <ul className="file-list" role="listbox" aria-label="Files" aria-multiselectable={request.kind === "openMany"} tabIndex={0} onKeyDown={onListKey}>
            {shown.map((entry) => (
              <li key={entry.name} role="option" aria-selected={chosen.includes(entry.name)} className={chosen.includes(entry.name) ? "chosen" : undefined} onClick={(event) => pick(entry, event)} onDoubleClick={() => open(entry)}>
                <span className="file-name">{entry.folder ? `${entry.name}/` : entry.name}</span>
                {!entry.folder && <span className="file-size">{sizeText(entry.size)}</span>}
              </li>
            ))}
            {listing !== null && shown.length === 0 && <li className="muted">Nothing to choose in this folder</li>}
          </ul>
        </div>
        <div className="file-foot">
          {request.kind === "save" && <input aria-label="File name" value={name} spellCheck={false} onChange={(event) => setName(event.target.value)} />}
          {request.kind === "openMany" && <span className="muted">{chosen.length === 0 ? "Ctrl or Shift selects several files" : `${chosen.length} selected`}</span>}
          {request.filters.length > 1 && (
            <select aria-label="File type" value={filter} onChange={(event) => setFilter(Number(event.target.value))}>
              {request.filters.map((f, k) => (
                <option key={f.name} value={k}>
                  {f.name}
                </option>
              ))}
            </select>
          )}
        </div>
        {overwrite !== "" && overwrite === saved && <p className="warning-text">{saved} exists. Replace it?</p>}
        <div className="dialog-buttons">
          <button type="button" onClick={close}>
            Cancel
          </button>
          <button type="submit" className="primary" disabled={!ready && path === listing?.path}>
            {overwrite !== "" && overwrite === saved ? "Replace" : VERBS[request.kind]}
          </button>
        </div>
      </form>
    </dialog>
  );
}
