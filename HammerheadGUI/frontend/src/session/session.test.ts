import { describe, expect, it } from "vitest";
import type { ChangesMessage, LayerName, StateMessage } from "../protocol";
import { endpointFromQuery } from "./client";
import { LayerCache, decodeLayer, type Layer } from "./layers";
import { applyChanges, applyState, initialState } from "./store";

function encoded(values: Record<string, unknown>, arrays: Record<string, unknown>, data: ArrayBuffer): ArrayBuffer {
  let header = JSON.stringify({ layer: "vectors", revision: 7, values, arrays });
  header += " ".repeat((4 - ((8 + header.length) % 4)) % 4);
  const out = new Uint8Array(8 + header.length + data.byteLength);
  out.set(new TextEncoder().encode("HHL1"));
  new DataView(out.buffer).setUint32(4, header.length, true);
  out.set(new TextEncoder().encode(header), 8);
  out.set(new Uint8Array(data), 8 + header.length);
  return out.buffer;
}

describe("the endpoint", () => {
  it("comes from the page's query", () => {
    expect(endpointFromQuery("?port=8123&token=abc")).toMatchObject({ port: 8123, token: "abc" });
    expect(endpointFromQuery("?port=8123")).toBeNull();
    expect(endpointFromQuery("")).toBeNull();
  });
});

describe("the state", () => {
  it("keeps the parts that a message does not change", () => {
    const state = applyState(initialState, { type: "state", properties: { title: "a", step: "images" }, rows: {}, layers: { image: 1 } } as unknown as StateMessage);
    const next = applyChanges(state, { type: "changes", properties: { step: "run" }, rows: {}, layers: {}, reshow: [] } as unknown as ChangesMessage);
    expect(next.properties).toMatchObject({ title: "a", step: "run" });
    expect(next.layers.image).toBe(1);
  });
});

describe("a layer's buffer", () => {
  it("decodes into views of its numbers", () => {
    const data = new ArrayBuffer(12);
    new Float32Array(data, 0, 2).set([1.5, -2]);
    new Uint8Array(data, 8, 3).set([1, 0, 1]);
    const layer = decodeLayer(encoded({ scale: 2 }, { x: { dtype: "float32", offset: 0, length: 1, size: 2 }, flag: { dtype: "uint8", offset: 8, length: 3, size: 1 } }, data));
    expect(layer).toMatchObject({ name: "vectors", revision: 7, values: { scale: 2 } });
    expect([...layer.arrays.x]).toEqual([1.5, -2]);
    expect([...layer.arrays.flag]).toEqual([1, 0, 1]);
    expect(() => decodeLayer(new ArrayBuffer(4))).toThrow("not a viewer layer");
  });
});

describe("the layer cache", () => {
  it("requests shown layers only, one request at a time, until it has the newest revision", async () => {
    const revisions: Partial<Record<LayerName, number>> = { image: 1, vectors: 1 };
    const asked: string[] = [];
    const answers: ((layer: Layer) => void)[] = [];
    const cache = new LayerCache(
      (name) => name,
      (name) => revisions[name] ?? 0,
      (url) => new Promise((resolve) => (asked.push(url), answers.push(resolve))),
    );
    let shown = 0;
    const stop = cache.subscribe("image", () => (shown += 1));
    expect(asked).toEqual(["image"]);
    revisions.image = 3;
    cache.updateAll();
    expect(asked.length).toBe(1);
    answers[0]({ name: "image", revision: 2, values: {}, arrays: {} });
    await new Promise((resolve) => setTimeout(resolve));
    expect(shown).toBe(1);
    expect(asked.length).toBe(2);
    answers[1]({ name: "image", revision: 3, values: {}, arrays: {} });
    await new Promise((resolve) => setTimeout(resolve));
    expect(cache.get("image")?.revision).toBe(3);
    stop();
    revisions.image = 4;
    cache.updateAll();
    expect(asked.length).toBe(2);
  });
});
