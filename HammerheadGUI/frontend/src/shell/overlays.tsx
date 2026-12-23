// This file contains the window's transient layers, which are the context menu and the
// small dialogs that menu commands open. A single provider manages them, so every
// pane opens the same menu.

import { createContext, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { FileDialog, type FilePrompt } from "./FileDialog";

/** One line of a menu. `null` is a separator. */
export type MenuItem = null | {
  text: string;
  /** The command. A line with `items` opens its submenu instead. */
  run?: () => void;
  /** A check mark, for a line that switches a state. Leave it out for a plain command. */
  checked?: boolean;
  enabled?: boolean;
  /** The keyboard shortcut, shown at the right of the line. */
  shortcut?: string;
  /** The lines of a submenu, which opens beside this line. */
  items?: readonly MenuItem[];
};

/** A dialog that offers two answers, such as whether to discard the session. */
export interface ConfirmPrompt {
  title: string;
  text: string;
  acceptText: string;
  /** The second button. A dialog that only tells something has none. */
  rejectText?: string;
  accept?: () => void;
  /** Runs for the second button, and also when the dialog closes with Escape. */
  reject?: () => void;
}

export interface Overlays {
  /** Open a menu at a point. `onClose` runs when the menu closes for any reason. */
  openMenu(x: number, y: number, items: readonly MenuItem[], onClose?: () => void): void;
  confirm(prompt: ConfirmPrompt): void;
  /** Browse the folders of the server's machine. */
  chooseFile(prompt: FilePrompt): void;
}

const OverlayContext = createContext<Overlays | null>(null);

export function useOverlays(): Overlays {
  const overlays = useContext(OverlayContext);
  if (overlays === null) throw new Error("no overlay provider");
  return overlays;
}

/**
 * Drop the separators that separate nothing, which are leading separators, trailing
 * separators, and separators that follow another separator.
 */
export function trimSeparators<T>(items: readonly (T | null)[]): (T | null)[] {
  const out: (T | null)[] = [];
  for (const item of items) {
    if (item === null && (out.length === 0 || out[out.length - 1] === null)) continue;
    out.push(item);
  }
  if (out.length > 0 && out[out.length - 1] === null) out.pop();
  return out;
}

interface OpenMenu {
  x: number;
  y: number;
  items: (MenuItem | null)[];
  onClose?: () => void;
}

/**
 * The lines of one menu level, at a point. A submenu opens at the right of its line, or
 * at the left when the window has no room on the right. `close` closes every level.
 */
function MenuLevel({ x, y, items, close, from }: { x: number; y: number; items: readonly MenuItem[]; close: () => void; from?: number }) {
  const box = useRef<HTMLDivElement>(null);
  const [position, setPosition] = useState({ left: x, top: y });
  const [sub, setSub] = useState<{ index: number; x: number; y: number; left: number } | null>(null);
  // Keep the menu inside the window: a menu opened near the right or bottom edge moves in.
  // A submenu without room at the right of its line opens at the left of the parent menu.
  useLayoutEffect(() => {
    const size = box.current?.getBoundingClientRect();
    if (size === undefined) return;
    const right = x + size.width > window.innerWidth - 4 && from !== undefined ? from - size.width : x;
    setPosition({
      left: Math.max(0, Math.min(right, window.innerWidth - size.width - 4)),
      top: Math.max(0, Math.min(y, window.innerHeight - size.height - 4)),
    });
  }, [x, y, from]);
  const openSub = (index: number, line: HTMLElement) => {
    const rect = line.getBoundingClientRect();
    const menu = box.current?.getBoundingClientRect();
    setSub({ index, x: (menu?.right ?? rect.right) - 2, y: rect.top - 4, left: (menu?.left ?? rect.left) + 2 });
  };
  const open = sub === null ? null : items[sub.index];
  return (
    <div className="menu" role="menu" ref={box} style={position} onContextMenu={(event) => event.preventDefault()}>
      {items.map((item, index) =>
        item === null ? (
          <div key={index} className="menu-separator" role="separator" />
        ) : (
          <button
            key={index}
            role={item.checked === undefined ? "menuitem" : "menuitemcheckbox"}
            aria-checked={item.checked}
            aria-haspopup={item.items === undefined ? undefined : "menu"}
            aria-expanded={item.items === undefined ? undefined : sub?.index === index}
            className={sub?.index === index ? "open" : undefined}
            disabled={item.enabled === false}
            onPointerEnter={(event) => (item.items !== undefined && item.enabled !== false ? openSub(index, event.currentTarget) : setSub(null))}
            onClick={(event) => {
              if (item.items !== undefined) {
                openSub(index, event.currentTarget);
                return;
              }
              close();
              item.run?.();
            }}
          >
            <span className="menu-check">{item.checked === true ? "✓" : ""}</span>
            <span className="menu-text">{item.text}</span>
            {item.shortcut !== undefined && <span className="menu-shortcut">{item.shortcut}</span>}
            {item.items !== undefined && <span className="menu-arrow">▸</span>}
          </button>
        ),
      )}
      {sub !== null && open !== null && open?.items !== undefined && <MenuLevel x={sub.x} y={sub.y} from={sub.left} items={trimSeparators(open.items)} close={close} />}
    </div>
  );
}

function Menu({ menu, close }: { menu: OpenMenu; close: () => void }) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const onDown = (event: PointerEvent) => {
      if (box.current !== null && !box.current.contains(event.target as Node)) close();
    };
    // Escape closes the menu and goes no further, so it does not also clear the selection.
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.stopPropagation();
      event.preventDefault();
      close();
    };
    window.addEventListener("pointerdown", onDown, true);
    window.addEventListener("keydown", onKey, true);
    window.addEventListener("blur", close);
    window.addEventListener("resize", close);
    return () => {
      window.removeEventListener("pointerdown", onDown, true);
      window.removeEventListener("keydown", onKey, true);
      window.removeEventListener("blur", close);
      window.removeEventListener("resize", close);
    };
  }, [close]);
  // The levels sit in one box, so a click in a submenu counts as a click inside the menu.
  return (
    <div ref={box} className="menu-root">
      <MenuLevel x={menu.x} y={menu.y} items={menu.items} close={close} />
    </div>
  );
}

function Dialog({
  title,
  children,
  accept,
  close,
  acceptText = "OK",
  cancelText = "Cancel",
}: {
  title: string;
  children: ReactNode;
  accept: () => void;
  close: () => void;
  acceptText?: string;
  /** The second button, or `null` for none. */
  cancelText?: string | null;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    dialog.current?.showModal();
  }, []);
  return (
    <dialog className="dialog" ref={dialog} onClose={close}>
      <form
        method="dialog"
        onSubmit={(event) => {
          event.preventDefault();
          accept();
          close();
        }}
      >
        <h2>{title}</h2>
        {children}
        <div className="dialog-buttons">
          {cancelText !== null && (
            <button type="button" onClick={close}>
              {cancelText}
            </button>
          )}
          <button type="submit" className="primary">
            {acceptText}
          </button>
        </div>
      </form>
    </dialog>
  );
}

// The dialog answers with the first button or the second. Closing it in any other way,
// such as with Escape, counts as the second answer.
function ConfirmDialog({ prompt, close }: { prompt: ConfirmPrompt; close: () => void }) {
  const answered = useRef(false);
  const finish = () => {
    if (!answered.current) prompt.reject?.();
    close();
  };
  return (
    <Dialog
      title={prompt.title}
      acceptText={prompt.acceptText}
      cancelText={prompt.rejectText ?? null}
      accept={() => {
        answered.current = true;
        prompt.accept?.();
      }}
      close={finish}
    >
      <p className="dialog-text">{prompt.text}</p>
    </Dialog>
  );
}

export function OverlayProvider({ children }: { children: ReactNode }) {
  const [menu, setMenu] = useState<OpenMenu | null>(null);
  const [confirm, setConfirm] = useState<ConfirmPrompt | null>(null);
  const [file, setFile] = useState<FilePrompt | null>(null);
  // The open menu's close callback runs once, whether the menu closes or a new one replaces it.
  const closing = useRef<(() => void) | undefined>(undefined);
  const finishMenu = () => {
    const onClose = closing.current;
    closing.current = undefined;
    onClose?.();
  };
  const closeMenu = useCallback(() => {
    finishMenu();
    setMenu(null);
  }, []);
  const overlays = useMemo<Overlays>(
    () => ({
      openMenu(x, y, items, onClose) {
        finishMenu();
        const trimmed = trimSeparators(items);
        closing.current = trimmed.length === 0 ? undefined : onClose;
        setMenu(trimmed.length === 0 ? null : { x, y, items: trimmed, onClose });
      },
      confirm: setConfirm,
      chooseFile: setFile,
    }),
    [],
  );
  return (
    <OverlayContext.Provider value={overlays}>
      {children}
      {menu !== null && <Menu menu={menu} close={closeMenu} />}
      {confirm !== null && <ConfirmDialog prompt={confirm} close={() => setConfirm(null)} />}
      {file !== null && <FileDialog prompt={file} close={() => setFile(null)} />}
    </OverlayContext.Provider>
  );
}
