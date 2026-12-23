// The client of a Hammerhead session server (`hammerhead serve`). It opens the WebSocket,
// passes the server's messages to its listener, and sends requests that resolve with the
// server's reply.

import {
  PROTOCOL_VERSION,
  type ChangesMessage,
  type CommandName,
  type Commands,
  type FolderListing,
  type LayerName,
  type ServerMessage,
  type ServerMethod,
  type StateMessage,
  type ViewMessage,
} from "../protocol";

/** The address of a session server and the token that every request carries. */
export interface Endpoint {
  host: string;
  port: number;
  token: string;
}

export interface SessionListener {
  state?(message: StateMessage): void;
  changes?(message: ChangesMessage): void;
  view?(message: ViewMessage): void;
  /** The connection closed. `reason` is empty after `close()`. */
  closed?(reason: string): void;
}

/** Parse the endpoint from a query string with `port` and `token`, and optionally `host`. */
export function endpointFromQuery(query: string): Endpoint | null {
  const q = new URLSearchParams(query);
  const port = Number(q.get("port"));
  const token = q.get("token") ?? "";
  if (!Number.isInteger(port) || port <= 0 || token === "") return null;
  return { host: q.get("host") ?? "127.0.0.1", port, token };
}

interface Pending {
  resolve(value: unknown): void;
  reject(error: Error): void;
}

export class SessionClient {
  readonly endpoint: Endpoint;
  private readonly listener: SessionListener;
  private readonly socket: WebSocket;
  private readonly pending = new Map<number, Pending>();
  private nextId = 1;
  private closing = false;
  private failure: string | null = null;
  /** Resolves with the state message, or rejects when the connection fails first. */
  readonly ready: Promise<StateMessage>;

  constructor(endpoint: Endpoint, listener: SessionListener = {}) {
    this.endpoint = endpoint;
    this.listener = listener;
    const { host, port, token } = endpoint;
    this.socket = new WebSocket(`ws://${host}:${port}/session?token=${encodeURIComponent(token)}`);
    this.ready = new Promise((resolve, reject) => {
      this.socket.addEventListener("message", (event) => {
        const message = JSON.parse(String(event.data)) as ServerMessage;
        if (message.type === "state") {
          if (message.protocol !== PROTOCOL_VERSION) {
            const error = new Error(`the server has protocol ${message.protocol}, and this page has ${PROTOCOL_VERSION}`);
            reject(error);
            this.fail(error.message);
            return;
          }
          this.listener.state?.(message);
          resolve(message);
        } else if (message.type === "changes") {
          this.listener.changes?.(message);
        } else if (message.type === "view") {
          this.listener.view?.(message);
        } else if (message.type === "reply") {
          this.settle(message.id, message.ok, message.result, message.error);
        }
      });
      this.socket.addEventListener("close", () => {
        const reason = this.failure ?? (this.closing ? "" : "the session server closed the connection");
        reject(new Error(reason || "the client closed the connection"));
        this.rejectPending(reason || "the client closed the connection");
        this.listener.closed?.(reason);
      });
    });
    // A caller that only listens for messages does not have to handle a failed start.
    this.ready.catch(() => undefined);
  }

  /** Run an `hh_*` command. The server sends the resulting changes before the reply. */
  call<K extends CommandName>(name: K, ...args: Commands[K]): Promise<unknown> {
    return this.request(name, args);
  }

  /** The text about a point in a viewer, such as the pixel value there. */
  readout(pane: "image" | "results", x: number, y: number): Promise<string> {
    return this.request("readout", [pane, x, y]) as Promise<string>;
  }

  /** The content of a folder on the server's machine. An empty path lists its working folder. */
  files(folder: string): Promise<FolderListing> {
    return this.request("files", [folder]) as Promise<FolderListing>;
  }

  /** Stop the server. */
  shutdown(): Promise<unknown> {
    this.closing = true;
    return this.request("shutdown", []);
  }

  layerUrl(name: LayerName): string {
    return this.url(`layer/${name}`);
  }

  tileUrl(id: number, level: number, row: number, col: number): string {
    return this.url(`tile/${id}/${level}/${row}/${col}`);
  }

  close(): void {
    this.closing = true;
    this.socket.close();
  }

  private url(path: string): string {
    const { host, port, token } = this.endpoint;
    return `http://${host}:${port}/${path}?token=${encodeURIComponent(token)}`;
  }

  private request(call: CommandName | ServerMethod, args: readonly unknown[]): Promise<unknown> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const send = () => {
        this.pending.set(id, { resolve, reject });
        this.socket.send(JSON.stringify({ id, call, args }));
      };
      if (this.socket.readyState === WebSocket.OPEN) send();
      else if (this.socket.readyState === WebSocket.CONNECTING) this.socket.addEventListener("open", send, { once: true });
      else reject(new Error("the connection is closed"));
    });
  }

  private settle(id: number | string | null, ok: boolean, result: unknown, error: string | undefined): void {
    const pending = typeof id === "number" ? this.pending.get(id) : undefined;
    if (pending === undefined) return;
    this.pending.delete(id as number);
    if (ok) pending.resolve(result ?? null);
    else pending.reject(new Error(error ?? "the request failed"));
  }

  private rejectPending(reason: string): void {
    for (const pending of this.pending.values()) pending.reject(new Error(reason));
    this.pending.clear();
  }

  private fail(reason: string): void {
    this.failure = reason;
    this.socket.close();
  }
}
