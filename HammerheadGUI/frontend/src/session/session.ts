// A session: the client of one session server together with the store that mirrors the
// presenter's state and the viewer layers. The panels read the store and send commands
// through the client.

import { createContext, useCallback, useContext, useSyncExternalStore } from "react";
import { useStore } from "zustand";
import type { CommandName, Commands, LayerName, ModelName, Properties, PropertyKey, RowModels, ViewMessage } from "../protocol";
import { SessionClient, type Endpoint } from "./client";
import { LayerCache, type Layer } from "./layers";
import { applyChanges, applyState, createSessionStore, type SessionStore } from "./store";

/** How long a command may go unanswered before the page says that the server is working (ms). */
const PATIENCE = 300;

type ViewListener = (message: ViewMessage) => void;

export class Session {
  readonly store: SessionStore = createSessionStore();
  readonly client: SessionClient;
  readonly layers: LayerCache;
  private readonly viewListeners = new Set<ViewListener>();
  private unanswered = 0;
  private patience: ReturnType<typeof setTimeout> | undefined;

  constructor(endpoint: Endpoint) {
    this.client = new SessionClient(endpoint, {
      state: (message) => {
        this.store.setState((s) => applyState(s, message));
        this.layers.updateAll();
      },
      changes: (message) => {
        this.store.setState((s) => applyChanges(s, message));
        this.layers.updateAll();
      },
      view: (message) => this.viewListeners.forEach((listener) => listener(message)),
      closed: (reason) => this.store.setState({ connection: "closed", closedReason: reason }),
    });
    this.layers = new LayerCache((name) => this.client.layerUrl(name), (name) => this.store.getState().layers[name] ?? 0);
  }

  /** Run a command without waiting for its reply. */
  readonly call = <K extends CommandName>(name: K, ...args: Commands[K]): void => {
    if (this.unanswered++ === 0) this.patience = setTimeout(() => this.store.setState({ waiting: true }), PATIENCE);
    this.client
      .call(name, ...args)
      .catch((error: unknown) => console.warn(`${name}:`, error))
      .finally(() => {
        if (--this.unanswered > 0) return;
        clearTimeout(this.patience);
        if (this.store.getState().waiting) this.store.setState({ waiting: false });
      });
  };

  /** Listen for the server's commands to the viewers. Returns the function that stops listening. */
  onView(listener: ViewListener): () => void {
    this.viewListeners.add(listener);
    return () => this.viewListeners.delete(listener);
  }

  close(): void {
    this.client.close();
  }
}

export const SessionContext = createContext<Session | null>(null);

export function useSession(): Session {
  const session = useContext(SessionContext);
  if (session === null) throw new Error("no session is open");
  return session;
}

/** Run a command without waiting for its reply. */
export function useCall(): Session["call"] {
  return useSession().call;
}

/** Every property of the presenter. The workspace is shown once the state message has arrived. */
export function useApp(): Properties {
  return useStore(useSession().store, (s) => s.properties) as Properties;
}

/** One property of the presenter. */
export function useProperty<K extends PropertyKey>(key: K): Properties[K] {
  return useStore(useSession().store, (s) => s.properties[key]) as Properties[K];
}

const NO_ROWS: readonly never[] = [];

/** The rows of a presenter model. */
export function useRows<M extends ModelName>(model: M): readonly RowModels[M][] {
  return useStore(useSession().store, (s) => (s.rows[model] as RowModels[M][] | undefined) ?? NO_ROWS);
}

/** The newest content of a viewer layer, or `undefined` before it arrives. */
export function useLayer(name: LayerName): Layer | undefined {
  const { layers } = useSession();
  const subscribe = useCallback((listener: () => void) => layers.subscribe(name, listener), [layers, name]);
  return useSyncExternalStore(subscribe, () => layers.get(name));
}
