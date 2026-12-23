// The services that the page needs from its surrounding program. In a browser, the page
// reads the session server's endpoint from its address, keeps the pane layout in the
// browser's storage, and offers pictures as downloads. In the desktop window
// (`src-tauri/`), the shell process starts the session server, keeps the layout in the
// application's configuration folder, and opens native file dialogs.

import { createContext, useContext } from "react";
import { endpointFromQuery, type Endpoint } from "./session/client";
import type { FileRequest } from "./shell/files";
import { browserLayoutStore, type LayoutStore } from "./shell/layout";

export interface Host {
  /** The session server to connect to, or `null` for a page without one. */
  endpoint: Endpoint | null;
  layout: LayoutStore;
  /** Show the session's title on the window or the browser tab. */
  setTitle(title: string): void;
  /** Save a picture made by the page, with `name` as the suggested file name. */
  savePicture(picture: Blob, name: string): Promise<void>;
  /**
   * Ask for the paths of files or a folder on the server's machine. The list is empty
   * when the user cancels. The browser host has no such dialog, and the page opens its
   * file dialog instead.
   */
  chooseFile?(request: FileRequest): Promise<string[]>;
}

/** The host of a page in a browser, with the page's query string. */
export function browserHost(query: string): Host {
  return {
    endpoint: endpointFromQuery(query),
    layout: browserLayoutStore,
    setTitle(title) {
      document.title = title;
    },
    async savePicture(picture, name) {
      const link = document.createElement("a");
      link.href = URL.createObjectURL(picture);
      link.download = name;
      link.click();
      URL.revokeObjectURL(link.href);
    },
  };
}

/** The shell's commands (`src-tauri/src/lib.rs`) and the window's title. */
export interface DesktopApi {
  invoke(command: string, args?: Record<string, unknown> | Uint8Array, options?: { headers: Record<string, string> }): Promise<unknown>;
  setTitle(title: string): Promise<void>;
}

/**
 * The host of the desktop window. The promise resolves once the session server listens,
 * and it rejects with the shell's message when the server does not start. The layout is
 * read here once, because the dock reads it synchronously.
 */
export async function desktopHost(api: DesktopApi): Promise<Host> {
  const [endpoint, saved] = await Promise.all([
    api.invoke("session_endpoint") as Promise<{ port: number; token: string }>,
    api.invoke("load_layout").catch(() => null) as Promise<string | null>,
  ]);
  let layout = saved;
  return {
    endpoint: { host: "127.0.0.1", port: endpoint.port, token: endpoint.token },
    layout: {
      load: () => layout,
      save(text) {
        layout = text;
        // The layout is a convenience, so a failed write is not an error.
        void api.invoke("save_layout", { text }).catch(() => undefined);
      },
    },
    setTitle(title) {
      void api.setTitle(title).catch(() => undefined);
    },
    async savePicture(picture, name) {
      // The request body holds the image, so the suggested name goes in a header.
      await api.invoke("save_picture", new Uint8Array(await picture.arrayBuffer()), { headers: { "file-name": name } });
    },
    async chooseFile({ kind, title, filters, name }) {
      return (await api.invoke("choose_file", { kind, title, filters, name: name ?? "" })) as string[];
    },
  };
}

/** Whether the page runs in the desktop window. */
export function inDesktopWindow(): boolean {
  return "__TAURI_INTERNALS__" in globalThis;
}

/** The desktop window's API. The Tauri modules load only in the desktop window. */
export async function tauriApi(): Promise<DesktopApi> {
  const [{ invoke }, { getCurrentWindow }] = await Promise.all([import("@tauri-apps/api/core"), import("@tauri-apps/api/window")]);
  const current = getCurrentWindow();
  return { invoke: (command, args, options) => invoke(command, args, options), setTitle: (title) => current.setTitle(title) };
}

/** Keep the webview's page menu (reload, print, and inspect) out of the desktop window, except in text boxes. */
export function suppressPageMenu(): void {
  document.addEventListener("contextmenu", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLElement && (target.isContentEditable || target.tagName === "INPUT" || target.tagName === "TEXTAREA"))) event.preventDefault();
  });
}

export const HostContext = createContext<Host | null>(null);

export function useHost(): Host {
  const host = useContext(HostContext);
  if (host === null) throw new Error("no host in this component tree");
  return host;
}
