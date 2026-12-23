import { describe, expect, it } from "vitest";
import type { Layer } from "../session/layers";
import { colorAt, colorTable, isColormap } from "./colormaps";
import { arrows, imagePicture, pointsExtent, shadeRaster, trackLines } from "./content";
import { frameRateText, frameTimes } from "./frameRate";
import { profilePath } from "./ProfilePane";

const layer = (values: Record<string, unknown>, arrays: Layer["arrays"] = {}): Layer => ({ name: "image", revision: 1, values, arrays });

describe("the layers' content", () => {
  it("scales the contrast limits to the tiles' range", () => {
    const image = layer({ id: 3, rows: 4, cols: 5, levels: 2, low: 100, high: 300, auto_low: 150, auto_high: 200 });
    expect(imagePicture(image, false)).toMatchObject({ id: 3, rows: 4, cols: 5, levels: 2, low: 0, high: 1 });
    expect(imagePicture(image, true)).toMatchObject({ low: 0.25, high: 0.5 });
    expect(imagePicture(layer({ id: 0 }), false)).toBeNull();
    expect(imagePicture(undefined, false)).toBeNull();
  });

  it("draws nothing for layers that have not arrived", () => {
    expect(arrows(undefined)).toBeNull();
    expect(shadeRaster(undefined)).toBeNull();
    expect(trackLines(undefined)?.segments.length ?? 0).toBe(0);
  });

  it("bounds points and skips the gaps between them", () => {
    const box = pointsExtent(new Float32Array([1, 2, NaN, NaN, 5, 10]));
    expect(box.x0).toBeLessThanOrEqual(1);
    expect(box.x1).toBeGreaterThanOrEqual(5);
    expect(box.y0).toBeLessThanOrEqual(2);
    expect(box.y1).toBeGreaterThanOrEqual(10);
  });
});

describe("the colors", () => {
  it("run from the first to the last stop and clamp outside", () => {
    expect([...colorAt("grays", 0)]).toEqual([0, 0, 0]);
    expect([...colorAt("grays", 1)]).toEqual([255, 255, 255]);
    expect(colorAt("viridis", -1)).toEqual(colorAt("viridis", 0));
    expect(colorAt("viridis", 2)).toEqual(colorAt("viridis", 1));
    expect(colorTable("viridis").length).toBe(4 * 256);
    expect([isColormap("diverging"), isColormap("jet")]).toEqual([true, false]);
  });
});

describe("the profile's path", () => {
  it("lifts the pen over missing samples", () => {
    const same = (v: number) => v;
    expect(profilePath([0, 1, 2, 3, 4], [1, 2, NaN, 4, 5], same, same)).toBe("M0.0 1.0L1.0 2.0M3.0 4.0L4.0 5.0");
  });
});

describe("the frame rate", () => {
  it("summarizes the intervals between frames", () => {
    const times = [0, ...Array.from({ length: 99 }, (_, k) => 10 * (k + 1)), 1040];
    expect(frameTimes(times)).toEqual({ rate: 100_000 / 1040, median: 10, slow: 50, longest: 50 });
    expect(frameTimes([5]).rate).toBe(0);
    expect(frameRateText(frameTimes([0, 10, 20]), "a viewer", "")).toBe("100 frames per second\nBetween frames: 10.0 ms median, 10.0 ms for the slowest 1%, 10.0 ms at most\na viewer");
  });
});
