// Turns the server's viewer layers into what the renderer draws.

import { EMPTY_VALUE } from "../protocol";
import { bytes, floats, number, text, type Layer } from "../session/layers";
import { colorAt, isColormap, type ColormapName } from "./colormaps";
import type { PlaneLabel } from "./plane";
import type { Arrows, Lines, Markers, Picture, Raster } from "./renderer";
import type { Extent, Point } from "./view2d";

/** The picture of the image layer, with its own limits or the percentile limits of `auto`. */
export function imagePicture(layer: Layer | undefined, auto: boolean): Picture | null {
  const id = number(layer, "id");
  if (id === 0) return null;
  const low = number(layer, "low");
  const span = number(layer, "high", 1) - low || 1;
  const shown = (key: string) => (number(layer, key) - low) / span;
  return {
    id,
    rows: number(layer, "rows"),
    cols: number(layer, "cols"),
    levels: number(layer, "levels", 1),
    x0: 1,
    dx: 1,
    y0: 1,
    dy: 1,
    low: auto ? shown("auto_low") : 0,
    high: auto ? shown("auto_high") : 1,
  };
}

/** The place of the results layer's raster. */
export function resultsGrid(layer: Layer | undefined): Omit<Raster<never>, "cells"> {
  return { rows: number(layer, "rows"), cols: number(layer, "cols"), x0: number(layer, "x0", 1), dx: number(layer, "dx", 1), y0: number(layer, "y0", 1), dy: number(layer, "dy", 1) };
}

/** The picture of a results layer whose field is the image, at the shown color limits. */
export function resultsPicture(layer: Layer | undefined): Picture | null {
  if (text(layer, "kind") !== "image" || number(layer, "id") === 0) return null;
  const low = number(layer, "picture_low");
  const span = number(layer, "picture_high", 1) - low || 1;
  return { ...resultsGrid(layer), id: number(layer, "id"), levels: number(layer, "levels", 1), low: (number(layer, "low") - low) / span, high: (number(layer, "high") - low) / span };
}

export function shadeRaster(layer: Layer | undefined): Raster<Uint8Array<ArrayBuffer>> | null {
  const rows = number(layer, "rows");
  return rows === 0 ? null : { rows, cols: number(layer, "cols"), x0: 1, dx: 1, y0: 1, dy: 1, cells: bytes(layer, "cells") };
}

const rgba = (layer: Layer | undefined, key: string): ArrayLike<number> => (layer?.values[key] as number[] | undefined) ?? [0, 0, 0, 255];

export function arrows(layer: Layer | undefined): Arrows | null {
  if (layer === undefined) return null;
  return {
    x: floats(layer, "x"),
    y: floats(layer, "y"),
    u: floats(layer, "u"),
    v: floats(layer, "v"),
    outlier: bytes(layer, "outlier"),
    scale: number(layer, "scale", 1),
    valid: rgba(layer, "valid"),
    flagged: rgba(layer, "flagged"),
  };
}

/** The trajectories of a vector layer in its color for valid vectors. */
export function trackLines(layer: Layer | undefined): Lines | null {
  const segments = floats(layer, "tracks");
  const count = segments.length / 4;
  if (count === 0) return null;
  const colors = new Uint8Array(4 * count);
  for (let k = 0; k < count; k++) colors.set(Array.from(rgba(layer, "valid")), 4 * k);
  return { segments, colors, dashed: new Uint8Array(count) };
}

/** The values as colors of the map between the layer's color limits. */
function valueColors(layer: Layer, colormap: ColormapName): Uint8Array {
  const values = floats(layer, "values");
  const low = number(layer, "low");
  const span = number(layer, "high", 1) - low || 1;
  const colors = new Uint8Array(4 * values.length);
  values.forEach((v, k) => colors.set([...colorAt(colormap, (v - low) / span), v >= EMPTY_VALUE || Number.isNaN(v) ? 0 : 255], 4 * k));
  return colors;
}

/** The tracks of a results layer, colored by value. */
export function coloredTracks(layer: Layer | undefined): Lines | null {
  if (layer === undefined || text(layer, "kind") !== "tracks") return null;
  const segments = floats(layer, "tracks");
  return { segments, colors: valueColors(layer, colormapOf(layer)), dashed: new Uint8Array(segments.length / 4) };
}

/** The particles of a results layer, colored by value. */
export function coloredPoints(layer: Layer | undefined): Markers | null {
  if (layer === undefined || text(layer, "kind") !== "points") return null;
  const points = floats(layer, "points");
  const count = points.length / 2;
  return { points, colors: valueColors(layer, colormapOf(layer)), sizes: new Float32Array(count).fill(6), shapes: new Uint8Array(count) };
}

export function colormapOf(layer: Layer | undefined): ColormapName {
  const name = text(layer, "colormap");
  return isColormap(name) ? name : "viridis";
}

export function overlayLines(layer: Layer | undefined): Lines {
  return { segments: floats(layer, "segments"), colors: bytes(layer, "segment_colors"), dashed: bytes(layer, "dashed") };
}

export function overlayMarkers(layer: Layer | undefined): Markers {
  return { points: floats(layer, "points"), colors: bytes(layer, "point_colors"), sizes: floats(layer, "point_sizes"), shapes: bytes(layer, "point_shapes") };
}

export function overlayLabels(layer: Layer | undefined): PlaneLabel[] {
  const labels = (layer?.values.labels as string[] | undefined) ?? [];
  const at = floats(layer, "label_points");
  const colors = bytes(layer, "label_colors");
  return labels.map((label, k) => ({ at: [at[2 * k], at[2 * k + 1]], text: label, color: `rgb(${colors.slice(4 * k, 4 * k + 3).join(",")})` }));
}

export function overlayBand(layer: Layer | undefined): { band: "none" | "line" | "box"; bandPoint: Point } {
  const band = text(layer, "band");
  const point = (layer?.values.band_point as number[] | undefined) ?? [0, 0];
  return { band: band === "line" || band === "box" ? band : "none", bandPoint: [point[0], point[1]] };
}

/** The extent of a set of points with a margin, for results without a raster. */
export function pointsExtent(points: Float32Array): Extent {
  let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity];
  for (let k = 0; k + 1 < points.length; k += 2) {
    if (Number.isNaN(points[k] + points[k + 1])) continue;
    x0 = Math.min(x0, points[k]);
    x1 = Math.max(x1, points[k]);
    y0 = Math.min(y0, points[k + 1]);
    y1 = Math.max(y1, points[k + 1]);
  }
  if (!(x1 >= x0)) return { x0: 0, x1: 1, y0: 0, y1: 1 };
  const pad = 0.03 * Math.max(x1 - x0, y1 - y0) || 1;
  return { x0: x0 - pad, x1: x1 + pad, y0: y0 - pad, y1: y1 + pad };
}
