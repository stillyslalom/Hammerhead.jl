import { describe, expect, it } from "vitest";
import { fitView, gridExtent, levelFor, panBy, tickText, ticks, tileSpan, toData, toScreen, visibleExtent, visibleTiles, zoomAt, zoomToBox, type Plot } from "./view2d";

const plot: Plot = { left: 50, top: 20, width: 400, height: 200 };
const picture = { rows: 1000, cols: 2600, levels: 4, x0: 1, dx: 1, y0: 1, dy: 1 };

describe("the view", () => {
  it("fits the whole extent with equal scales, centered", () => {
    const view = fitView({ x0: 0, x1: 100, y0: 0, y1: 100 }, plot, false);
    expect(view).toEqual({ cx: 50, cy: 50, zoom: 2, up: false });
    expect(toScreen(view, plot, 50, 50)).toEqual([250, 120]);
    expect(toScreen(view, plot, 0, 0)).toEqual([150, 20]);
  });

  it("points +y up for world axes", () => {
    const view = fitView({ x0: 0, x1: 100, y0: 0, y1: 100 }, plot, true);
    expect(toScreen(view, plot, 0, 0)).toEqual([150, 220]);
  });

  it("maps screen points back to data points", () => {
    for (const up of [false, true]) {
      const view = { cx: 3, cy: -4, zoom: 7.5, up };
      const [x, y] = toData(view, plot, ...(toScreen(view, plot, 1.25, 2.5) as [number, number]));
      expect(x).toBeCloseTo(1.25, 10);
      expect(y).toBeCloseTo(2.5, 10);
    }
  });

  it("keeps the point under the pointer when it zooms, and stops at the limits", () => {
    for (const up of [false, true]) {
      const view = { cx: 3, cy: -4, zoom: 7.5, up };
      const before = toData(view, plot, 90, 180);
      const zoomed = zoomAt(view, plot, 90, 180, 1.5, [0.1, 100]);
      const after = toData(zoomed, plot, 90, 180);
      expect(after[0]).toBeCloseTo(before[0], 10);
      expect(after[1]).toBeCloseTo(before[1], 10);
      expect(zoomAt(view, plot, 90, 180, 1000, [0.1, 100]).zoom).toBe(100);
    }
  });

  it("moves with a drag and zooms to a box", () => {
    expect(panBy({ cx: 0, cy: 0, zoom: 2, up: false }, 10, 10)).toEqual({ cx: -5, cy: -5, zoom: 2, up: false });
    expect(panBy({ cx: 0, cy: 0, zoom: 2, up: true }, 10, 10)).toEqual({ cx: -5, cy: 5, zoom: 2, up: true });
    expect(zoomToBox([30, 40], [10, 30], plot, false)).toEqual({ cx: 20, cy: 35, zoom: 20, up: false });
    expect(visibleExtent({ cx: 20, cy: 35, zoom: 20, up: false }, plot)).toEqual({ x0: 10, x1: 30, y0: 30, y1: 40 });
  });
});

describe("the ticks", () => {
  it("are round numbers inside the range", () => {
    expect(ticks(0, 1000, 8)).toEqual({ values: [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000], step: 100 });
    expect(ticks(-1.1, 1.1, 5).values).toEqual([-1, -0.5, 0, 0.5, 1]);
    expect(ticks(2, 2, 5).values).toEqual([]);
  });

  it("have the digits that their step needs", () => {
    expect([tickText(0.30000000000000004, 0.1), tickText(250, 50), tickText(0, 0.01), tickText(0.02, 0.005)]).toEqual(["0.3", "250", "0", "0.020"]);
    expect(tickText(2e7, 1e6)).toBe("2.0e+7");
  });
});

describe("the tiles", () => {
  it("place pixel centers on whole coordinates", () => {
    expect(gridExtent(picture)).toEqual({ x0: 0.5, x1: 2600.5, y0: 0.5, y1: 1000.5 });
    expect(gridExtent({ rows: 3, cols: 2, x0: -1, dx: 2, y0: 4, dy: -2 })).toEqual({ x0: -2, x1: 2, y0: -1, y1: 5 });
  });

  it("use a level whose cells cover at least one device pixel", () => {
    expect([0.2, 1, 1.01, 2, 2.1, 1000].map((density) => levelFor(density, 4))).toEqual([0, 0, 1, 1, 2, 3]);
  });

  it("cover the view, nearest the center first", () => {
    const all = visibleTiles(picture, gridExtent(picture), 0, 512);
    expect(all.length).toBe(2 * 6);
    const some = visibleTiles(picture, { x0: 600, x1: 900, y0: 10, y1: 700 }, 0, 512);
    expect(some.map((t) => [t.row, t.col]).sort()).toEqual([
      [0, 1],
      [1, 1],
    ]);
    expect(visibleTiles(picture, { x0: 3000, x1: 4000, y0: 0, y1: 10 }, 0, 512)).toEqual([]);
    expect(visibleTiles(picture, { x0: 1000, x1: 1040, y0: 200, y1: 260 }, 0, 512)[0]).toEqual({ level: 0, row: 0, col: 1 });
  });

  it("cover rows that run upward", () => {
    const up = { ...picture, y0: 1000, dy: -1 };
    expect(visibleTiles(up, { x0: 1, x1: 100, y0: 950, y1: 1000 }, 0, 512)).toEqual([{ level: 0, row: 0, col: 0 }]);
  });

  it("end at the picture's edge", () => {
    expect(tileSpan(picture, { level: 1, row: 0, col: 2 }, 512)).toEqual({ r0: 0, r1: 1000, c0: 2048, c1: 2600 });
  });
});
