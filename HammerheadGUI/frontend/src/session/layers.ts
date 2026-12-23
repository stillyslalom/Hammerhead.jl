// Viewer layers as typed arrays. The server encodes a layer as a single buffer
// (`encode_layer` in `src/server/buffers.jl`) with four magic bytes, the header byte count,
// a JSON header, and little-endian arrays. `decodeLayer` returns views into that buffer
// without a copy.

import { LAYER_MAGIC, type ArrayDescriptor, type LayerHeader, type LayerName } from "../protocol";

export type NumberArray = Float32Array<ArrayBuffer> | Int32Array<ArrayBuffer> | Uint8Array<ArrayBuffer> | Uint16Array<ArrayBuffer>;

export interface Layer {
  name: LayerName | "tile";
  revision: number;
  /** The fields that hold a number, a text, or a short list. */
  values: Record<string, unknown>;
  arrays: Record<string, NumberArray>;
}

function view(buffer: ArrayBuffer, start: number, d: ArrayDescriptor): NumberArray {
  const count = d.length * d.size;
  const offset = start + d.offset;
  if (d.dtype === "float32") return new Float32Array(buffer, offset, count);
  if (d.dtype === "int32") return new Int32Array(buffer, offset, count);
  // Half-precision numbers keep their bits: the graphics card reads them.
  if (d.dtype === "float16") return new Uint16Array(buffer, offset, count);
  return new Uint8Array(buffer, offset, count);
}

/** Decode a layer buffer. The typed arrays are views into `buffer`. */
export function decodeLayer(buffer: ArrayBuffer): Layer {
  const bytes = new Uint8Array(buffer);
  const magic = String.fromCharCode(...bytes.subarray(0, 4));
  if (bytes.length < 8 || magic !== LAYER_MAGIC) throw new Error("the buffer is not a viewer layer");
  const headerLength = new DataView(buffer).getUint32(4, true);
  const start = 8 + headerLength;
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, start))) as LayerHeader;
  const arrays: Record<string, NumberArray> = {};
  for (const [key, d] of Object.entries(header.arrays)) arrays[key] = view(buffer, start, d);
  return { name: header.layer, revision: header.revision, values: header.values, arrays };
}

/** Request a layer or a tile from the server and decode it. */
export async function fetchLayer(url: string, signal?: AbortSignal): Promise<Layer> {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`the layer request failed with status ${response.status}`);
  return decodeLayer(await response.arrayBuffer());
}

const NO_FLOATS = new Float32Array(0);
const NO_BYTES = new Uint8Array(0);

export const floats = (layer: Layer | undefined, key: string): Float32Array<ArrayBuffer> =>
  (layer?.arrays[key] as Float32Array<ArrayBuffer> | undefined) ?? NO_FLOATS;
export const bytes = (layer: Layer | undefined, key: string): Uint8Array<ArrayBuffer> =>
  (layer?.arrays[key] as Uint8Array<ArrayBuffer> | undefined) ?? NO_BYTES;
export function number(layer: Layer | undefined, key: string, fallback = 0): number {
  const value = layer?.values[key];
  return typeof value === "number" ? value : fallback;
}
export function text(layer: Layer | undefined, key: string): string {
  const value = layer?.values[key];
  return typeof value === "string" ? value : "";
}

/**
 * The newest content of each layer that something shows. A layer is requested when it gets
 * its first listener and after each new revision. While a request runs, later revisions
 * wait, so a fast change (a scrubbed pair) requests only the newest one.
 */
export class LayerCache {
  private readonly layers = new Map<LayerName, Layer>();
  private readonly listeners = new Map<LayerName, Set<() => void>>();
  private readonly loading = new Set<LayerName>();
  private readonly url: (name: LayerName) => string;
  private readonly revision: (name: LayerName) => number;
  private readonly request: (url: string) => Promise<Layer>;

  constructor(url: (name: LayerName) => string, revision: (name: LayerName) => number, request: (url: string) => Promise<Layer> = fetchLayer) {
    this.url = url;
    this.revision = revision;
    this.request = request;
  }

  get(name: LayerName): Layer | undefined {
    return this.layers.get(name);
  }

  subscribe(name: LayerName, listener: () => void): () => void {
    const set = this.listeners.get(name) ?? new Set();
    this.listeners.set(name, set.add(listener));
    this.update(name);
    return () => set.delete(listener);
  }

  /** Request each shown layer whose revision changed. The session calls this after every message. */
  updateAll(): void {
    for (const name of this.listeners.keys()) this.update(name);
  }

  private update(name: LayerName): void {
    const wanted = this.revision(name);
    if (this.loading.has(name) || wanted === 0 || (this.listeners.get(name)?.size ?? 0) === 0) return;
    if (this.layers.get(name)?.revision === wanted) return;
    this.loading.add(name);
    this.request(this.url(name)).then(
      (layer) => {
        this.loading.delete(name);
        this.layers.set(name, layer);
        this.listeners.get(name)?.forEach((listener) => listener());
        // The reply can be newer than the revision asked for, and never older.
        if (layer.revision < this.revision(name)) this.update(name);
      },
      () => this.loading.delete(name),
    );
  }
}
