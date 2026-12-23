// The client's copy of the presenter's state: its properties, the rows of every model, and
// a revision number for every viewer layer. The server's messages are the only source of
// this state, so no panel edits it directly.

import { createStore, type StoreApi } from "zustand/vanilla";
import type { ChangesMessage, LayerName, ModelName, Properties, RowModels, StateMessage } from "../protocol";

export type ConnectionStatus = "connecting" | "open" | "closed";

export type Rows = { [M in ModelName]: RowModels[M][] };

export interface SessionState {
  connection: ConnectionStatus;
  /** Why the connection closed, or "". */
  closedReason: string;
  properties: Partial<Properties>;
  rows: Partial<Rows>;
  layers: Partial<Record<LayerName, number>>;
  /** Counts the server's requests to show a row again after a rejected edit. */
  reshow: number;
  /** Whether a command has gone unanswered long enough to tell the user that the server is working. */
  waiting: boolean;
}

export const initialState: SessionState = {
  connection: "connecting",
  closedReason: "",
  properties: {},
  rows: {},
  layers: {},
  reshow: 0,
  waiting: false,
};

/** The state after the message that a client receives on connection. */
export function applyState(state: SessionState, message: StateMessage): SessionState {
  return { ...state, connection: "open", closedReason: "", properties: message.properties, rows: message.rows, layers: message.layers };
}

const isEmpty = (object: object) => Object.keys(object).length === 0;

/** The state after the changes of one tick. Unchanged members keep their identity. */
export function applyChanges(state: SessionState, message: ChangesMessage): SessionState {
  return {
    ...state,
    properties: isEmpty(message.properties) ? state.properties : { ...state.properties, ...message.properties },
    rows: isEmpty(message.rows) ? state.rows : { ...state.rows, ...message.rows },
    layers: isEmpty(message.layers) ? state.layers : { ...state.layers, ...message.layers },
    reshow: message.reshow.length > 0 ? state.reshow + 1 : state.reshow,
  };
}

export type SessionStore = StoreApi<SessionState>;

export function createSessionStore(): SessionStore {
  return createStore<SessionState>(() => initialState);
}
