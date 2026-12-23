// The geometry of a 2D viewer: which part of the picture shows, the axis ticks, and the
// tiles that cover the view. Everything here is plain arithmetic, without a canvas.

/** The rectangle that the picture fills in data coordinates. */
export interface Extent {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

/** The plot area in CSS pixels, from the pane's top left corner. */
export interface Plot {
  left: number;
  top: number;
  width: number;
  height: number;
}

/**
 * The view: the data point at the center of the plot, and the CSS pixels per data unit,
 * which are equal along x and y. `up` is true when +y points up.
 */
export interface View {
  cx: number;
  cy: number;
  zoom: number;
  up: boolean;
}

export type Point = readonly [number, number];

export const sameExtent = (a: Extent, b: Extent): boolean => a.x0 === b.x0 && a.x1 === b.x1 && a.y0 === b.y0 && a.y1 === b.y1;

/** The view that shows the whole extent, centered. */
export function fitView(extent: Extent, plot: Plot, up: boolean): View {
  const width = Math.max(extent.x1 - extent.x0, 1e-12);
  const height = Math.max(extent.y1 - extent.y0, 1e-12);
  const zoom = Math.max(Math.min(plot.width / width, plot.height / height), 1e-9);
  return { cx: (extent.x0 + extent.x1) / 2, cy: (extent.y0 + extent.y1) / 2, zoom, up };
}

export function toScreen(view: View, plot: Plot, x: number, y: number): Point {
  const s = view.up ? -1 : 1;
  return [plot.left + plot.width / 2 + (x - view.cx) * view.zoom, plot.top + plot.height / 2 + s * (y - view.cy) * view.zoom];
}

export function toData(view: View, plot: Plot, px: number, py: number): Point {
  const s = view.up ? -1 : 1;
  return [view.cx + (px - plot.left - plot.width / 2) / view.zoom, view.cy + (s * (py - plot.top - plot.height / 2)) / view.zoom];
}

/** Zoom by `factor` and keep the data point under the pointer in place. */
export function zoomAt(view: View, plot: Plot, px: number, py: number, factor: number, limits: Point): View {
  const zoom = Math.min(Math.max(view.zoom * factor, limits[0]), limits[1]);
  const [x, y] = toData(view, plot, px, py);
  const k = view.zoom / zoom;
  return { ...view, zoom, cx: x + (view.cx - x) * k, cy: y + (view.cy - y) * k };
}

/** Move the view by a drag of `dx`, `dy` CSS pixels. */
export function panBy(view: View, dx: number, dy: number): View {
  const s = view.up ? -1 : 1;
  return { ...view, cx: view.cx - dx / view.zoom, cy: view.cy - (s * dy) / view.zoom };
}

/** The view that shows the box between two data points. */
export function zoomToBox(a: Point, b: Point, plot: Plot, up: boolean): View {
  return fitView({ x0: Math.min(a[0], b[0]), x1: Math.max(a[0], b[0]), y0: Math.min(a[1], b[1]), y1: Math.max(a[1], b[1]) }, plot, up);
}

/** The data rectangle that the plot shows. */
export function visibleExtent(view: View, plot: Plot): Extent {
  const w = plot.width / 2 / view.zoom;
  const h = plot.height / 2 / view.zoom;
  return { x0: view.cx - w, x1: view.cx + w, y0: view.cy - h, y1: view.cy + h };
}

/** Round tick values between `lo` and `hi`, about `count` of them, with the step between them. */
export function ticks(lo: number, hi: number, count: number): { values: number[]; step: number } {
  const span = hi - lo;
  if (!(span > 0) || !Number.isFinite(span) || count < 1) return { values: [], step: 1 };
  const raw = span / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = power * (raw / power >= 7.1 ? 10 : raw / power >= 3.2 ? 5 : raw / power >= 1.5 ? 2 : 1);
  const values: number[] = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + 1e-9 * span; k++) values.push(k * step + 0); // + 0 turns -0 into 0
  return { values, step };
}

/** A tick label with the digits that its step needs. */
export function tickText(value: number, step: number): string {
  if (value === 0) return "0";
  const size = Math.max(Math.abs(value), step);
  if (size >= 1e6 || step < 1e-5) return value.toExponential(Math.max(0, Math.min(6, Math.round(Math.log10(size / step)))));
  return value.toFixed(Math.max(0, -Math.floor(Math.log10(step) + 1e-9)));
}

/** A picture in the tile pyramid and its place in data coordinates. */
export interface PictureGrid {
  rows: number;
  cols: number;
  levels: number;
  /** The center of the first pixel, and the signed pixel steps. */
  x0: number;
  dx: number;
  y0: number;
  dy: number;
}

/** The extent of the raster's cells, whose centers lie at (x0 + c dx, y0 + r dy). */
export function gridExtent(g: Omit<PictureGrid, "levels">): Extent {
  const xa = g.x0 - g.dx / 2;
  const xb = g.x0 + (g.cols - 0.5) * g.dx;
  const ya = g.y0 - g.dy / 2;
  const yb = g.y0 + (g.rows - 0.5) * g.dy;
  return { x0: Math.min(xa, xb), x1: Math.max(xa, xb), y0: Math.min(ya, yb), y1: Math.max(ya, yb) };
}

/**
 * The pyramid level to draw at `density` picture pixels per device pixel. A cell of the level
 * covers at least one device pixel, so no cell (which holds the brightest pixel of its
 * block) falls between two device pixels.
 */
export function levelFor(density: number, levels: number): number {
  if (!(density > 1)) return 0;
  return Math.min(Math.ceil(Math.log2(density) - 1e-6), levels - 1);
}

export interface TileKey {
  level: number;
  row: number;
  col: number;
}

/** The tiles of a level that the visible data rectangle touches, nearest the center first. */
export function visibleTiles(g: PictureGrid, visible: Extent, level: number, tile: number): TileKey[] {
  const size = tile * 2 ** level;
  // the visible range in picture pixels from 0 (left or top edge) to cols or rows
  const range = (a: number, b: number, start: number, step: number, count: number): Point => {
    const p = (a - start) / step + 0.5;
    const q = (b - start) / step + 0.5;
    return [Math.max(Math.min(p, q), 0), Math.min(Math.max(p, q), count)];
  };
  const [c0, c1] = range(visible.x0, visible.x1, g.x0, g.dx, g.cols);
  const [r0, r1] = range(visible.y0, visible.y1, g.y0, g.dy, g.rows);
  if (c1 <= c0 || r1 <= r0) return [];
  const list: TileKey[] = [];
  for (let row = Math.floor(r0 / size); row * size < r1; row++) {
    for (let col = Math.floor(c0 / size); col * size < c1; col++) list.push({ level, row, col });
  }
  const center: Point = [(r0 + r1) / 2 / size - 0.5, (c0 + c1) / 2 / size - 0.5];
  const distance = (t: TileKey) => Math.hypot(t.row - center[0], t.col - center[1]);
  return list.sort((a, b) => distance(a) - distance(b));
}

/** The picture pixels that a tile covers: rows and columns from 0, the end excluded. */
export function tileSpan(g: PictureGrid, t: TileKey, tile: number): { r0: number; r1: number; c0: number; c1: number } {
  const size = tile * 2 ** t.level;
  return { r0: t.row * size, r1: Math.min((t.row + 1) * size, g.rows), c0: t.col * size, c1: Math.min((t.col + 1) * size, g.cols) };
}
