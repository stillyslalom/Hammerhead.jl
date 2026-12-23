// The TypeScript client against a session server that this test starts. It checks what the
// page relies on: the state message, changes before a reply, layers, tiles, and folders.
// The server's own behavior is tested in `HammerheadGUI/test/test_server.jl`.

import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { fileURLToPath } from "node:url";
import { startServer } from "../scripts/serve.mjs";
import { SessionClient } from "../src/session/client";
import { fetchLayer, number } from "../src/session/layers";
import { applyChanges, applyState, initialState, type SessionState } from "../src/session/store";

const FRAMES = fileURLToPath(new URL("../../../test/reference_images/A/", import.meta.url));

let server: Awaited<ReturnType<typeof startServer>>;
let client: SessionClient;
let state: SessionState = initialState;

async function until(done: () => boolean, seconds = 60): Promise<void> {
  const end = Date.now() + 1000 * seconds;
  while (!done()) {
    if (Date.now() > end) throw new Error("the expected change did not arrive");
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
}

beforeAll(async () => {
  server = await startServer();
  client = new SessionClient(
    { host: "127.0.0.1", port: server.port, token: server.token },
    { state: (message) => (state = applyState(state, message)), changes: (message) => (state = applyChanges(state, message)) },
  );
  await client.ready;
}, 600_000);

afterAll(() => server?.stop());

describe("the client and the server", () => {
  it("start with the whole state", () => {
    expect(state.properties.modality).toBe("planar");
    expect(state.rows.stepModel?.map((step) => step.key)).toEqual(["images", "prepare", "passes", "run", "results"]);
  });

  it("apply a command's changes before its reply", async () => {
    await client.call("hh_set_step", "passes");
    expect(state.properties.step).toBe("passes");
    await client.call("hh_fill_preset", "low");
    expect(state.properties.preset).toBe("low");
  });

  it("list folders and draw a recording's frames", async () => {
    const listing = await client.files(FRAMES);
    const names = listing.entries.filter((entry) => /\.tiff?$/i.test(entry.name)).map((entry) => entry.name);
    expect(names.length).toBeGreaterThanOrEqual(2);
    await client.call("hh_add_files", names.slice(0, 2).map((name) => `${listing.path}/${name}`).join("\n"));
    expect(state.properties.pairCount).toBe(1);
    const revision = state.layers.image ?? 0;
    await until(() => (state.layers.image ?? 0) > revision);
    const image = await fetchLayer(client.layerUrl("image"));
    expect(number(image, "id")).toBeGreaterThan(0);
    const tile = await fetchLayer(client.tileUrl(number(image, "id"), 0, 0, 0));
    expect(tile.arrays.cells.length).toBe(number(tile, "rows") * number(tile, "cols"));
    expect(await client.readout("image", 10, 10)).toMatch(/intensity/);
  }, 120_000);
});
