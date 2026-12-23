// A 2D viewer: the WebGL plot, the axes and labels around it, and the mouse and keyboard
// gestures. It draws what `setContent` gives it and reports gestures in data coordinates.

import { TILE_SIZE } from "../protocol";
import { colorAt, type ColormapName } from "./colormaps";
import { PlaneRenderer, type TileSource } from "./renderer";
import { fitView, panBy, sameExtent, ticks, tickText, toData, toScreen, visibleExtent, zoomAt, zoomToBox, type Extent, type Plot, type Point, type View } from "./view2d";

export interface PlaneLabel {
  at: Point;
  text: string;
  color: string;
}

/** What surrounds the drawing: the extent that *Fit* shows, the axes, and the color scale. */
export interface PlaneFrame {
  extent: Extent;
  up: boolean;
  xlabel: string;
  ylabel: string;
  title: string;
  background: string;
  labels: readonly PlaneLabel[];
  /** What follows the pointer from `bandPoint` while a gesture is unfinished. */
  band: "none" | "line" | "box";
  bandPoint: Point;
  /** The points that a drag can move. */
  grips: Float32Array;
  colorbar: { colormap: ColormapName; low: number; high: number; label: string } | null;
}

export interface PlaneGestures {
  /** `tolerance` is the pick radius in data units. */
  click?(x: number, y: number, tolerance: number): void;
  altClick?(): void;
  moveGrip?(index: number, x: number, y: number): void;
  /** Returns whether the key was used. */
  key?(key: "escape" | "backspace" | "delete"): boolean;
  /** The pointer's data position, or `null` when it leaves the plot. */
  hover?(at: Point | null): void;
}

const CLICK_PX = 4;
const GRIP_PX = 10;
const FONT = '11px "Inter Variable", "Inter", sans-serif';

type Drag = { kind: "press" | "pan" | "box" | "grip"; button: number; x: number; y: number; index: number };

export class Plane {
  private readonly host: HTMLElement;
  private readonly canvas = document.createElement("canvas");
  private readonly overlay = document.createElement("canvas");
  private readonly observer: ResizeObserver;
  readonly renderer: PlaneRenderer;
  private frame: PlaneFrame | null = null;
  private view: View | null = null;
  /** Whether the user moved the view since the last fit. A fitted view follows the pane's size. */
  private moved = false;
  private plot: Plot = { left: 0, top: 0, width: 1, height: 1 };
  private pending = 0;
  private drag: Drag | null = null;
  private pointer: Point | null = null;
  gestures: PlaneGestures = {};

  constructor(host: HTMLElement, source: TileSource) {
    this.host = host;
    this.canvas.className = "plane-gl";
    this.overlay.className = "plane-overlay";
    this.overlay.tabIndex = 0;
    host.append(this.canvas, this.overlay);
    this.renderer = new PlaneRenderer(this.canvas, source, () => this.invalidate());
    this.observer = new ResizeObserver(() => this.layout());
    this.observer.observe(host);
    this.overlay.addEventListener("pointerdown", this.onDown);
    this.overlay.addEventListener("pointermove", this.onMove);
    this.overlay.addEventListener("pointerup", this.onUp);
    this.overlay.addEventListener("pointercancel", this.onCancel);
    this.overlay.addEventListener("pointerleave", this.onLeave);
    this.overlay.addEventListener("contextmenu", (event) => event.preventDefault());
    this.overlay.addEventListener("wheel", this.onWheel, { passive: false });
    this.overlay.addEventListener("keydown", this.onKey);
    void document.fonts?.ready.then(() => this.invalidate());
  }

  dispose(): void {
    cancelAnimationFrame(this.pending);
    this.observer.disconnect();
    this.renderer.dispose();
    this.canvas.remove();
    this.overlay.remove();
  }

  /** Give the keyboard to the viewer, unless a text box has it. */
  focus(): void {
    const active = document.activeElement;
    if (active instanceof HTMLInputElement || active instanceof HTMLSelectElement || active instanceof HTMLTextAreaElement) return;
    this.overlay.focus({ preventScroll: true });
  }

  setFrame(frame: PlaneFrame | null): void {
    const before = this.frame;
    this.frame = frame;
    const refit = frame !== null && (before === null || !sameExtent(before.extent, frame.extent) || before.up !== frame.up);
    const bar = (f: PlaneFrame | null) => f !== null && f.colorbar !== null;
    if (refit) this.moved = false;
    if (refit || bar(before) !== bar(frame)) this.layout();
    this.invalidate();
  }

  fit(): void {
    this.moved = false;
    this.layout();
  }

  /** Whether the view shows the whole picture and follows the pane's size. */
  get fitted(): boolean {
    return !this.moved;
  }

  /** The view for a test or a measurement, and its change. */
  get current(): View | null {
    return this.view;
  }
  setView(view: View): void {
    this.view = view;
    this.moved = true;
    this.invalidate();
  }

  invalidate(): void {
    if (this.pending === 0) this.pending = requestAnimationFrame(() => this.draw());
  }

  /** The viewer as a PNG image, with its axes. */
  async picture(): Promise<Blob> {
    this.draw();
    const out = document.createElement("canvas");
    out.width = this.overlay.width;
    out.height = this.overlay.height;
    const c = out.getContext("2d")!;
    c.fillStyle = "#ffffff";
    c.fillRect(0, 0, out.width, out.height);
    const ratio = out.width / this.host.clientWidth;
    c.fillStyle = this.frame?.background ?? "#ffffff";
    const { left, top, width, height } = this.plot;
    c.fillRect(left * ratio, top * ratio, width * ratio, height * ratio);
    c.drawImage(this.canvas, left * ratio, top * ratio, width * ratio, height * ratio);
    c.drawImage(this.overlay, 0, 0);
    return new Promise((resolve, reject) => out.toBlob((blob) => (blob === null ? reject(new Error("no picture")) : resolve(blob)), "image/png"));
  }

  // ---------------------------------------------------------------- drawing

  private layout(): void {
    const width = this.host.clientWidth;
    const height = this.host.clientHeight;
    if (width === 0 || height === 0) return; // the pane is hidden
    const ratio = window.devicePixelRatio;
    const right = this.frame?.colorbar == null ? 12 : 84;
    this.plot = { left: 54, top: 26, width: Math.max(width - 54 - right, 20), height: Math.max(height - 26 - 40, 20) };
    Object.assign(this.canvas.style, { left: `${this.plot.left}px`, top: `${this.plot.top}px`, width: `${this.plot.width}px`, height: `${this.plot.height}px` });
    this.overlay.width = Math.round(width * ratio);
    this.overlay.height = Math.round(height * ratio);
    this.renderer.resize(this.plot, ratio);
    if (!this.moved && this.frame !== null) this.view = fitView(this.frame.extent, this.plot, this.frame.up);
    // A resize clears both canvases, so they are drawn again before the browser paints.
    this.draw();
  }

  private draw(): void {
    cancelAnimationFrame(this.pending);
    this.pending = 0;
    const c = this.overlay.getContext("2d");
    if (c === null || this.host.clientWidth === 0) return;
    const ratio = this.overlay.width / this.host.clientWidth;
    c.setTransform(ratio, 0, 0, ratio, 0, 0);
    c.clearRect(0, 0, this.host.clientWidth, this.host.clientHeight);
    this.canvas.style.visibility = this.frame === null ? "hidden" : "visible";
    if (this.frame === null || this.view === null) return;
    this.canvas.style.background = this.frame.background;
    this.renderer.setView(this.view);
    this.renderer.render();
    this.drawAxes(c, this.frame, this.view);
    if (this.frame.colorbar !== null) this.drawColorbar(c, this.frame.colorbar);
    this.drawMarks(c, this.frame, this.view);
  }

  private drawAxes(c: CanvasRenderingContext2D, frame: PlaneFrame, view: View): void {
    const { left, top, width, height } = this.plot;
    const seen = visibleExtent(view, this.plot);
    c.font = FONT;
    c.fillStyle = "#3c434e";
    c.strokeStyle = "#8a929e";
    c.lineWidth = 1;
    c.strokeRect(left - 0.5, top - 0.5, width + 1, height + 1);
    const xs = ticks(seen.x0, seen.x1, Math.max(width / 90, 2));
    const ys = ticks(seen.y0, seen.y1, Math.max(height / 60, 2));
    c.beginPath();
    c.textAlign = "center";
    c.textBaseline = "top";
    for (const value of xs.values) {
      const [px] = toScreen(view, this.plot, value, 0);
      const at = Math.round(px) + 0.5;
      c.moveTo(at, top + height);
      c.lineTo(at, top + height + 4);
      c.fillText(tickText(value, xs.step), px, top + height + 6);
    }
    c.textAlign = "right";
    c.textBaseline = "middle";
    for (const value of ys.values) {
      const [, py] = toScreen(view, this.plot, 0, value);
      const at = Math.round(py) + 0.5;
      c.moveTo(left, at);
      c.lineTo(left - 4, at);
      c.fillText(tickText(value, ys.step), left - 6, py);
    }
    c.stroke();
    c.textAlign = "center";
    c.textBaseline = "bottom";
    c.fillText(frame.xlabel, left + width / 2, this.host.clientHeight - 3);
    this.vertical(c, frame.ylabel, 10, top + height / 2);
    if (frame.title !== "") {
      c.textAlign = "left";
      c.textBaseline = "middle";
      c.fillStyle = "#1c2026";
      c.fillText(frame.title, left, 13, width);
    }
  }

  private vertical(c: CanvasRenderingContext2D, text: string, x: number, y: number): void {
    c.save();
    c.translate(x, y);
    c.rotate(-Math.PI / 2);
    c.textAlign = "center";
    c.textBaseline = "middle";
    c.fillText(text, 0, 0);
    c.restore();
  }

  private drawColorbar(c: CanvasRenderingContext2D, bar: NonNullable<PlaneFrame["colorbar"]>): void {
    const { left, top, width, height } = this.plot;
    const x = left + width + 12;
    const gradient = c.createLinearGradient(0, top + height, 0, top);
    for (let k = 0; k <= 16; k++) gradient.addColorStop(k / 16, `rgb(${colorAt(bar.colormap, k / 16).join(",")})`);
    c.fillStyle = gradient;
    c.fillRect(x, top, 12, height);
    c.strokeStyle = "#8a929e";
    c.strokeRect(x - 0.5, top - 0.5, 13, height + 1);
    c.fillStyle = "#3c434e";
    c.textAlign = "left";
    c.textBaseline = "middle";
    const list = ticks(bar.low, bar.high, Math.max(height / 50, 2));
    c.beginPath();
    for (const value of list.values) {
      const y = top + height * (1 - (value - bar.low) / (bar.high - bar.low));
      c.moveTo(x + 12, Math.round(y) + 0.5);
      c.lineTo(x + 15, Math.round(y) + 0.5);
      c.fillText(tickText(value, list.step), x + 18, y);
    }
    c.stroke();
    this.vertical(c, bar.label, this.host.clientWidth - 8, top + height / 2);
  }

  // The texts of the overlay and what follows the pointer, clipped to the plot.
  private drawMarks(c: CanvasRenderingContext2D, frame: PlaneFrame, view: View): void {
    const { left, top, width, height } = this.plot;
    c.save();
    c.beginPath();
    c.rect(left, top, width, height);
    c.clip();
    c.textAlign = "left";
    c.textBaseline = "bottom";
    c.lineJoin = "round";
    for (const label of frame.labels) {
      const [x, y] = toScreen(view, this.plot, label.at[0], label.at[1]);
      c.lineWidth = 3;
      c.strokeStyle = "rgba(20, 24, 30, 0.75)";
      c.strokeText(label.text, x + 3, y - 3);
      c.fillStyle = label.color;
      c.fillText(label.text, x + 3, y - 3);
    }
    c.lineWidth = 1.5;
    c.strokeStyle = "#ffeb40";
    c.setLineDash([5, 4]);
    if (this.drag?.kind === "box" && this.pointer !== null) {
      c.strokeStyle = "#ffffff";
      c.strokeRect(this.drag.x, this.drag.y, this.pointer[0] - this.drag.x, this.pointer[1] - this.drag.y);
    } else if (frame.band !== "none" && this.pointer !== null && this.drag === null) {
      const [x, y] = toScreen(view, this.plot, frame.bandPoint[0], frame.bandPoint[1]);
      if (frame.band === "box") c.strokeRect(x, y, this.pointer[0] - x, this.pointer[1] - y);
      else {
        c.beginPath();
        c.moveTo(x, y);
        c.lineTo(this.pointer[0], this.pointer[1]);
        c.stroke();
      }
    }
    c.restore();
  }

  // ---------------------------------------------------------------- gestures

  private at(event: MouseEvent): Point {
    const box = this.overlay.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  }

  private inside([x, y]: Point): boolean {
    const { left, top, width, height } = this.plot;
    return x >= left && x <= left + width && y >= top && y <= top + height;
  }

  private gripAt([x, y]: Point): number {
    const grips = this.frame?.grips;
    if (grips === undefined || this.view === null) return -1;
    let best = -1;
    let nearest = GRIP_PX;
    for (let k = 0; 2 * k < grips.length; k++) {
      const [gx, gy] = toScreen(this.view, this.plot, grips[2 * k], grips[2 * k + 1]);
      const d = Math.hypot(gx - x, gy - y);
      if (d <= nearest) [best, nearest] = [k, d];
    }
    return best;
  }

  private readonly onDown = (event: PointerEvent): void => {
    const p = this.at(event);
    this.overlay.focus({ preventScroll: true });
    if (this.view === null || !this.inside(p) || this.drag !== null) return;
    this.overlay.setPointerCapture(event.pointerId);
    const index = event.button === 0 ? this.gripAt(p) : -1;
    const kind = event.button === 0 && event.shiftKey ? "box" : "press";
    this.drag = { kind, button: event.button, x: p[0], y: p[1], index };
    this.pointer = p;
  };

  private readonly onMove = (event: PointerEvent): void => {
    const p = this.at(event);
    const before = this.pointer;
    this.pointer = p;
    if (this.view === null) return;
    const drag = this.drag;
    if (drag !== null && before !== null) {
      if (drag.kind === "press" && Math.hypot(p[0] - drag.x, p[1] - drag.y) > CLICK_PX) {
        drag.kind = drag.index >= 0 ? "grip" : "pan";
        if (drag.kind === "pan") this.view = panBy(this.view, before[0] - drag.x, before[1] - drag.y);
      }
      if (drag.kind === "pan") {
        this.view = panBy(this.view, p[0] - before[0], p[1] - before[1]);
        this.moved = true;
      } else if (drag.kind === "grip") {
        this.gestures.moveGrip?.(drag.index, ...toData(this.view, this.plot, p[0], p[1]));
      }
      this.invalidate();
    } else if (this.frame !== null && this.frame.band !== "none") {
      this.invalidate();
    }
    const inside = this.inside(p);
    this.overlay.style.cursor = drag?.kind === "pan" ? "grabbing" : inside && this.gripAt(p) >= 0 ? "move" : inside ? "crosshair" : "default";
    this.gestures.hover?.(inside ? toData(this.view, this.plot, p[0], p[1]) : null);
  };

  private readonly onUp = (event: PointerEvent): void => {
    const drag = this.drag;
    this.drag = null;
    if (drag === null || this.view === null) return;
    const p = this.at(event);
    if (drag.kind === "press") {
      const [x, y] = toData(this.view, this.plot, p[0], p[1]);
      if (drag.button === 0) this.gestures.click?.(x, y, GRIP_PX / this.view.zoom);
      else if (drag.button === 2) this.gestures.altClick?.();
    } else if (drag.kind === "box" && Math.hypot(p[0] - drag.x, p[1] - drag.y) > CLICK_PX) {
      this.view = zoomToBox(toData(this.view, this.plot, drag.x, drag.y), toData(this.view, this.plot, p[0], p[1]), this.plot, this.view.up);
      this.moved = true;
    }
    this.invalidate();
  };

  private readonly onCancel = (): void => {
    this.drag = null;
    this.invalidate();
  };

  private readonly onLeave = (): void => {
    if (this.drag !== null) return;
    this.pointer = null;
    this.gestures.hover?.(null);
    this.invalidate();
  };

  private readonly onWheel = (event: WheelEvent): void => {
    const p = this.at(event);
    if (this.view === null || this.frame === null || !this.inside(p)) return;
    event.preventDefault();
    // a line or page of scroll as pixels
    const unit = event.deltaMode === 1 ? 32 : event.deltaMode === 2 ? 400 : 1;
    const whole = fitView(this.frame.extent, this.plot, this.view.up).zoom;
    this.view = zoomAt(this.view, this.plot, p[0], p[1], Math.exp(-event.deltaY * unit * 0.0015), [whole / 4, whole * TILE_SIZE * 8]);
    this.moved = true;
    this.invalidate();
  };

  private readonly onKey = (event: KeyboardEvent): void => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const name = { Escape: "escape", Backspace: "backspace", Delete: "delete" }[event.key] as "escape" | "backspace" | "delete" | undefined;
    if (name !== undefined && this.gestures.key?.(name) === true) event.preventDefault();
    else if (event.key === "Enter") this.gestures.altClick?.();
    else if (event.key.toLowerCase() === "f") this.fit();
    else return;
    event.stopPropagation();
  };
}
