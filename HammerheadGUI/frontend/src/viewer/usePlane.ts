import { useEffect, useRef, useState, type RefObject } from "react";
import type { Session } from "../session/session";
import { useSession } from "../session/session";
import { fetchLayer, number } from "../session/layers";
import type { Point } from "./view2d";
import { Plane } from "./plane";
import type { TileSource } from "./renderer";

/** The open viewers, for the menu, the keyboard, and the frame-rate check. */
export const planes: { image?: Plane; results?: Plane } = {};

function tileSource(session: Session): TileSource {
  return async (id, tile, signal) => {
    const layer = await fetchLayer(session.client.tileUrl(id, tile.level, tile.row, tile.col), signal);
    return { rows: number(layer, "rows"), cols: number(layer, "cols"), cells: layer.arrays.cells as Uint16Array<ArrayBuffer> };
  };
}

/** A viewer in the returned element, for as long as the component is mounted. */
export function usePlane(name: "image" | "results"): [RefObject<HTMLDivElement | null>, Plane | null] {
  const session = useSession();
  const host = useRef<HTMLDivElement>(null);
  const [plane, setPlane] = useState<Plane | null>(null);
  useEffect(() => {
    if (host.current === null) return;
    const opened = new Plane(host.current, tileSource(session));
    planes[name] = opened;
    setPlane(opened);
    const stop = session.onView((message) => message.command === "reset_view" && (message.args[0] ?? name) === name && opened.fit());
    return () => {
      stop();
      planes[name] = undefined;
      opened.dispose();
    };
  }, [session, name]);
  return [host, plane];
}

/** The server's text about the point under the pointer. The newest point waits while a request runs. */
export function useReadout(pane: "image" | "results"): [string, (at: Point | null) => void] {
  const session = useSession();
  const [text, setText] = useState("");
  const state = useRef<{ busy: boolean; next: Point | null }>({ busy: false, next: null });
  const hover = useRef((at: Point | null) => {
    const s = state.current;
    s.next = at;
    if (at === null) setText("");
    else if (!s.busy) ask();
  });
  const ask = () => {
    const s = state.current;
    const at = s.next;
    if (at === null) return;
    s.busy = true;
    s.next = null;
    session.client
      .readout(pane, at[0], at[1])
      .then((reply) => setText(reply), () => undefined)
      .finally(() => {
        s.busy = false;
        if (s.next !== null) ask();
      });
  };
  return [text, hover.current];
}
