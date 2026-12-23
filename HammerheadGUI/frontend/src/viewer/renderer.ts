// Draws the content of a 2D viewer with WebGL: picture tiles, a field, shaded pixels,
// arrows, lines, and markers. Every shader maps data coordinates to the screen with the same
// two uniforms, so a pan or zoom changes numbers and uploads nothing.

import {
  BufferGeometry,
  Camera,
  DataTexture,
  FloatType,
  GLSL3,
  HalfFloatType,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  Float32BufferAttribute,
  Mesh,
  NearestFilter,
  RawShaderMaterial,
  RedFormat,
  RGBAFormat,
  Scene,
  Sphere,
  UnsignedByteType,
  Vector2,
  Vector3,
  Vector4,
  WebGLRenderer,
  type IUniform,
  type TextureDataType,
} from "three";
import { EMPTY_VALUE, TILE_SIZE } from "../protocol";
import { colorTable, type ColormapName } from "./colormaps";
import { levelFor, tileSpan, visibleExtent, visibleTiles, type PictureGrid, type Plot, type TileKey, type View } from "./view2d";

/** A picture of the tile pyramid. `low` and `high` are the shown limits, where 0 and 1 are the picture's full range. */
export interface Picture extends PictureGrid {
  id: number;
  low: number;
  high: number;
}

/** A raster stored by columns, with cell centers at (x0 + c dx, y0 + r dy). */
export interface Raster<T> extends Omit<PictureGrid, "levels"> {
  cells: T;
}

export interface Field extends Raster<Float32Array<ArrayBuffer>> {
  low: number;
  high: number;
  colormap: ColormapName;
}

export interface Arrows {
  x: Float32Array;
  y: Float32Array;
  u: Float32Array;
  v: Float32Array;
  outlier: Uint8Array;
  /** Data units per unit of displacement. */
  scale: number;
  /** The colors of valid and flagged vectors, as bytes. */
  valid: ArrayLike<number>;
  flagged: ArrayLike<number>;
}

/** Two points per line, a color per line as bytes, and a flag for each dashed line. */
export interface Lines {
  segments: Float32Array;
  colors: Uint8Array;
  dashed: Uint8Array;
}

/** Markers: sizes in CSS pixels, or as negative diameters in data units. */
export interface Markers {
  points: Float32Array;
  colors: Uint8Array;
  sizes: Float32Array;
  shapes: Uint8Array;
}

const PROJECT = `
precision highp float;
uniform vec2 uScale;     // clip units per data unit
uniform vec2 uOffset;    // the clip position of the data origin
uniform vec2 uViewport;  // the plot size in device pixels
uniform float uRatio;    // device pixels per CSS pixel
vec2 clip(vec2 p) { return p * uScale + uOffset; }
vec2 pixels(vec2 p) { return 0.5 * clip(p) * uViewport; }
vec4 fromPixels(vec2 q) { return vec4(2.0 * q / uViewport, 0.0, 1.0); }
`;

// A unit square placed over a rectangle of the data. The textures hold a raster by columns,
// so the row runs along s and the column along t.
const RASTER_VERTEX = `${PROJECT}
in vec2 position;
uniform vec4 uRect;      // the data x and y of the first corner, then of the last
uniform vec2 uCells;     // the rows and columns inside the rectangle
uniform vec2 uTexture;   // the rows and columns of the texture
out vec2 vTexel;
void main() {
  vTexel = position.yx * uCells / uTexture;
  gl_Position = vec4(clip(mix(uRect.xy, uRect.zw, position)), 0.0, 1.0);
}`;

const PICTURE_FRAGMENT = `
precision highp float;
uniform sampler2D uMap;
uniform sampler2D uColors;
uniform vec2 uLimits;
in vec2 vTexel;
out vec4 color;
void main() {
  float t = clamp((texture(uMap, vTexel).r - uLimits.x) / (uLimits.y - uLimits.x), 0.0, 1.0);
  color = texture(uColors, vec2((t * 255.0 + 0.5) / 256.0, 0.5));
}`;

const FIELD_FRAGMENT = `
precision highp float;
uniform sampler2D uMap;
uniform sampler2D uColors;
uniform vec2 uLimits;
in vec2 vTexel;
out vec4 color;
void main() {
  float v = texture(uMap, vTexel).r;
  if (v >= ${EMPTY_VALUE.toExponential()}) discard;
  float t = clamp((v - uLimits.x) / (uLimits.y - uLimits.x), 0.0, 1.0);
  color = texture(uColors, vec2((t * 255.0 + 0.5) / 256.0, 0.5));
}`;

const SHADE_FRAGMENT = `
precision highp float;
uniform sampler2D uMap;
in vec2 vTexel;
out vec4 color;
void main() {
  int k = int(texture(uMap, vTexel).r * 255.0 + 0.5);
  if (k == 0) discard;
  color = k == 1 ? vec4(1.0, 0.35, 0.2, 0.45) : vec4(0.30, 0.32, 0.42, 0.65);
}`;

// An arrow in device pixels: a thin shaft and a triangular head. `position.x` selects the
// tail (0), the head's base (1), or the tip (2), and `position.y` the side.
const ARROW_VERTEX = `${PROJECT}
in vec2 position;
in vec2 iStart;
in vec2 iVector;
in float iFlag;
uniform float uLength;
uniform vec3 uValid;
uniform vec3 uFlagged;
out vec3 vColor;
void main() {
  vec2 a = pixels(iStart);
  vec2 d = pixels(iStart + uLength * iVector) - a;
  float len = length(d);
  vec2 dir = len > 0.0 ? d / len : vec2(1.0, 0.0);
  vec2 side = vec2(-dir.y, dir.x);
  float head = min(8.0 * uRatio, 0.45 * len);
  float half_ = position.x > 1.5 ? 0.0 : abs(position.y) > 1.5 ? 0.42 * head : 0.7 * uRatio;
  float along = position.x < 0.5 ? 0.0 : position.x < 1.5 ? len - head : len;
  gl_Position = fromPixels(a + dir * along + side * sign(position.y) * half_);
  vColor = iFlag > 0.5 ? uFlagged : uValid;
}`;

const FLAT_FRAGMENT = `
precision highp float;
in vec3 vColor;
out vec4 color;
void main() { color = vec4(vColor, 1.0); }`;

const LINE_VERTEX = `${PROJECT}
in vec2 position;        // the end (0 or 1) and the side (-1 or 1)
in vec4 iLine;
in vec4 iColor;
in float iDashed;
uniform float uWidth;
out vec4 vColor;
out float vAlong;
flat out float vDashed;
void main() {
  vec2 a = pixels(iLine.xy);
  vec2 b = pixels(iLine.zw);
  float len = length(b - a);
  vec2 dir = len > 0.0 ? (b - a) / len : vec2(1.0, 0.0);
  float w = 0.5 * uWidth * uRatio;
  // square caps close the corners of a polygon
  vec2 q = mix(a, b, position.x) + dir * (2.0 * position.x - 1.0) * w + vec2(-dir.y, dir.x) * position.y * w;
  gl_Position = fromPixels(q);
  vColor = iColor;
  vAlong = position.x * len / uRatio;
  vDashed = iDashed;
}`;

const LINE_FRAGMENT = `
precision highp float;
in vec4 vColor;
in float vAlong;
flat in float vDashed;
out vec4 color;
void main() {
  if (vDashed > 0.0 && mod(vAlong, 9.0) > 5.5) discard;
  color = vColor;
}`;

const MARKER_VERTEX = `${PROJECT}
in vec2 position;
in vec2 iPoint;
in vec4 iColor;
in float iSize;
in float iShape;
out vec2 vAt;
out vec4 vColor;
flat out float vRadius;
flat out int vShape;
void main() {
  float r = iSize < 0.0 ? 0.25 * abs(iSize) * uScale.x * uViewport.x : 0.5 * iSize * uRatio;
  vRadius = max(r, 1.5 * uRatio);
  vAt = position * (vRadius + 1.5 * uRatio);
  gl_Position = fromPixels(pixels(iPoint) + vAt);
  vColor = iColor;
  vShape = int(iShape + 0.5);
}`;

// Distances in device pixels. The shapes are MARKER_SHAPES: disc, ring, square, triangle, cross.
const MARKER_FRAGMENT = `
precision highp float;
uniform float uRatio;
in vec2 vAt;
in vec4 vColor;
flat in float vRadius;
flat in int vShape;
out vec4 color;
void main() {
  float w = 0.75 * uRatio;
  float d;
  if (vShape == 0) d = length(vAt) - vRadius;
  else if (vShape == 1) d = abs(length(vAt) - vRadius) - w;
  else if (vShape == 2) d = abs(max(abs(vAt.x), abs(vAt.y)) - vRadius) - w;
  else if (vShape == 3) d = abs(max(-vAt.y - 0.5 * vRadius, 0.866 * abs(vAt.x) + 0.5 * vAt.y - 0.5 * vRadius)) - w;
  else d = max(min(abs(vAt.x), abs(vAt.y)) - w, max(abs(vAt.x), abs(vAt.y)) - vRadius);
  float a = clamp(0.5 - d, 0.0, 1.0);
  if (a <= 0.0) discard;
  color = vec4(vColor.rgb, vColor.a * a);
}`;

const SQUARE = [0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1];
const LINE_SQUARE = [0, -1, 1, -1, 1, 1, 0, -1, 1, 1, 0, 1];
const MARKER_SQUARE = [-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1];
const ARROW = [0, -1, 1, -1, 1, 1, 0, -1, 1, 1, 0, 1, 1, -2, 2, 0, 1, 2];

type Uniforms = Record<string, IUniform>;

function rasterTexture(cells: Uint16Array | Float32Array | Uint8Array, rows: number, cols: number, type: TextureDataType): DataTexture {
  // The raster is stored by columns, so a texture row holds one picture column.
  const texture = new DataTexture(cells as Uint8Array<ArrayBuffer>, rows, cols, RedFormat, type);
  texture.minFilter = texture.magFilter = NearestFilter;
  texture.unpackAlignment = 1;
  texture.needsUpdate = true;
  return texture;
}

interface Tile {
  mesh: Mesh<BufferGeometry, RawShaderMaterial>;
  texture: DataTexture;
  bytes: number;
  used: number;
}

/** The graphics memory that the picture tiles may use. The least recently used tiles go first. */
const TILE_BYTES = 256 * 2 ** 20;
const REQUESTS = 8;

/** Fetches a tile as half-precision numbers stored by columns. */
export type TileSource = (id: number, tile: TileKey, signal: AbortSignal) => Promise<{ rows: number; cols: number; cells: Uint16Array<ArrayBuffer> }>;

export class PlaneRenderer {
  private readonly gl: WebGLRenderer;
  private readonly scene = new Scene();
  private readonly camera = new Camera();
  private readonly shared: Uniforms = {
    uScale: { value: new Vector2(1, 1) },
    uOffset: { value: new Vector2() },
    uViewport: { value: new Vector2(1, 1) },
    uRatio: { value: 1 },
  };
  private readonly square = new BufferGeometry().setAttribute("position", new Float32BufferAttribute(SQUARE, 2));
  private readonly colors = new Map<ColormapName, DataTexture>();
  private readonly tiles = new Map<string, Tile>();
  private readonly requests = new Map<string, AbortController>();
  private readonly failed = new Set<string>();
  private readonly source: TileSource;
  private readonly changed: () => void;
  private readonly meshes = new Map<string, Mesh<BufferGeometry, RawShaderMaterial>>();
  private picture: Picture | null = null;
  /** The picture that stays on screen until the tiles of the next one arrive. */
  private shown: Picture | null = null;
  private view: View = { cx: 0, cy: 0, zoom: 1, up: false };
  private plot: Plot = { left: 0, top: 0, width: 1, height: 1 };
  private frame = 0;
  private bytes = 0;

  /** `changed` runs when a tile arrives and the viewer must be drawn again. */
  constructor(canvas: HTMLCanvasElement, source: TileSource, changed: () => void) {
    this.source = source;
    this.changed = changed;
    this.gl = new WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: false });
    this.gl.setClearColor(0, 0);
    this.gl.sortObjects = true;
    this.square.boundingSphere = new Sphere();
  }

  resize(plot: Plot, ratio: number): void {
    this.plot = plot;
    this.gl.setPixelRatio(ratio);
    this.gl.setSize(Math.max(plot.width, 1), Math.max(plot.height, 1), false);
    this.shared.uRatio.value = ratio;
    (this.shared.uViewport.value as Vector2).set(plot.width * ratio, plot.height * ratio);
  }

  setView(view: View): void {
    this.view = view;
    const s = view.up ? 1 : -1;
    const sx = (2 * view.zoom) / this.plot.width;
    const sy = (s * 2 * view.zoom) / this.plot.height;
    (this.shared.uScale.value as Vector2).set(sx, sy);
    (this.shared.uOffset.value as Vector2).set(-view.cx * sx, -view.cy * sy);
  }

  setPicture(picture: Picture | null): void {
    this.picture = picture;
    if (picture === null) this.shown = null;
    this.failed.clear();
  }

  setField(field: Field | null): void {
    this.raster("field", 2, field, FloatType, FIELD_FRAGMENT, field === null ? {} : { uColors: { value: this.colormap(field.colormap) }, uLimits: { value: new Vector2(field.low, field.high) } });
  }

  setShade(shade: Raster<Uint8Array<ArrayBuffer>> | null): void {
    this.raster("shade", 3, shade, UnsignedByteType, SHADE_FRAGMENT, {});
  }

  setArrows(arrows: Arrows | null): void {
    const count = arrows?.x.length ?? 0;
    if (arrows === null || count === 0) return this.drop("arrows");
    const starts = new Float32Array(2 * count);
    const vectors = new Float32Array(2 * count);
    for (let k = 0; k < count; k++) {
      starts[2 * k] = arrows.x[k];
      starts[2 * k + 1] = arrows.y[k];
      vectors[2 * k] = arrows.u[k];
      vectors[2 * k + 1] = arrows.v[k];
    }
    const color = (c: ArrayLike<number>) => ({ value: new Vector3(c[0] / 255, c[1] / 255, c[2] / 255) });
    this.instances("arrows", 5, ARROW, count, { iStart: [starts, 2], iVector: [vectors, 2], iFlag: [arrows.outlier, 1] }, ARROW_VERTEX, FLAT_FRAGMENT, {
      uLength: { value: arrows.scale },
      uValid: color(arrows.valid),
      uFlagged: color(arrows.flagged),
    });
  }

  /** Lines under `name`, `width` CSS pixels wide, drawn above the meshes of a lower `order`. */
  setLines(name: string, order: number, lines: Lines | null, width: number): void {
    const count = (lines?.segments.length ?? 0) / 4;
    if (lines === null || count === 0) return this.drop(name);
    this.instances(name, order, LINE_SQUARE, count, { iLine: [lines.segments, 4], iColor: [lines.colors, 4, true], iDashed: [lines.dashed, 1] }, LINE_VERTEX, LINE_FRAGMENT, { uWidth: { value: width } });
  }

  setMarkers(name: string, order: number, markers: Markers | null): void {
    const count = (markers?.points.length ?? 0) / 2;
    if (markers === null || count === 0) return this.drop(name);
    this.instances(name, order, MARKER_SQUARE, count, { iPoint: [markers.points, 2], iColor: [markers.colors, 4, true], iSize: [markers.sizes, 1], iShape: [markers.shapes, 1] }, MARKER_VERTEX, MARKER_FRAGMENT, {});
  }

  /** The graphics device and its driver, as the browser names them. */
  get device(): string {
    const gl = this.gl.getContext();
    const info = gl.getExtension("WEBGL_debug_renderer_info");
    return String(gl.getParameter(info?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER));
  }

  /** The size of what is drawn, for the frame-rate measurement. */
  get contents(): string {
    const arrows = (this.meshes.get("arrows")?.geometry as InstancedBufferGeometry | undefined)?.instanceCount ?? 0;
    const picture = this.picture === null ? "no picture" : `${this.picture.cols} × ${this.picture.rows} px`;
    return `${picture}, ${arrows} vectors`;
  }

  /** Whether every picture tile that the view needs has arrived. */
  get complete(): boolean {
    return this.requests.size === 0;
  }

  render(): void {
    this.frame += 1;
    this.placeTiles();
    this.gl.render(this.scene, this.camera);
  }

  dispose(): void {
    this.requests.forEach((request) => request.abort());
    this.requests.clear();
    for (const key of [...this.tiles.keys()]) this.dropTile(key);
    for (const name of [...this.meshes.keys()]) this.drop(name);
    this.colors.forEach((texture) => texture.dispose());
    this.square.dispose();
    this.gl.dispose();
  }

  // ---------------------------------------------------------------- tiles

  private wanted(picture: Picture): TileKey[] {
    const density = 1 / (Math.abs(picture.dx) * this.view.zoom * (this.shared.uRatio.value as number));
    return visibleTiles(picture, visibleExtent(this.view, this.plot), levelFor(density, picture.levels), TILE_SIZE);
  }

  // Show the tiles of the view: those of the wanted level over the coarsest level, which
  // stands in for a tile that has not arrived. The previous picture stays until the next
  // one covers the view.
  private placeTiles(): void {
    this.tiles.forEach((tile) => (tile.mesh.visible = false));
    const picture = this.picture;
    if (picture === null) return this.abortExcept(new Set());
    const wanted = this.wanted(picture);
    const coarse = visibleTiles(picture, visibleExtent(this.view, this.plot), picture.levels - 1, TILE_SIZE);
    const needed = [...coarse, ...wanted.filter((t) => t.level !== picture.levels - 1)];
    const name = (p: Picture, t: TileKey) => `${p.id}/${t.level}/${t.row}/${t.col}`;
    const covers = (p: Picture, list: TileKey[]) => list.every((t) => this.tiles.has(name(p, t)));
    if (this.shown === null || this.shown.id === picture.id || covers(picture, wanted) || (covers(picture, coarse) && this.shown.rows !== picture.rows)) this.shown = picture;
    const shown = this.shown;
    const place = (t: TileKey, order: number) => {
      const tile = this.tiles.get(name(shown, t));
      if (tile === undefined) return;
      tile.used = this.frame;
      tile.mesh.visible = true;
      tile.mesh.renderOrder = order;
      const span = tileSpan(shown, t, TILE_SIZE);
      const x = (c: number) => shown.x0 + (c - 0.5) * shown.dx;
      const y = (r: number) => shown.y0 + (r - 0.5) * shown.dy;
      const u = tile.mesh.material.uniforms;
      (u.uRect.value as Vector4).set(x(span.c0), y(span.r0), x(span.c1), y(span.r1));
      const size = 2 ** t.level;
      (u.uCells.value as Vector2).set((span.r1 - span.r0) / size, (span.c1 - span.c0) / size);
      (u.uLimits.value as Vector2).set(shown.low, shown.high);
    };
    const shownWanted = shown === picture ? wanted : this.wanted(shown);
    const shownCoarse = shown === picture ? coarse : visibleTiles(shown, visibleExtent(this.view, this.plot), shown.levels - 1, TILE_SIZE);
    shownCoarse.forEach((t) => place(t, 0));
    if (shownWanted[0]?.level !== shown.levels - 1) shownWanted.forEach((t) => place(t, 1));
    this.abortExcept(new Set(needed.map((t) => name(picture, t))));
    for (const t of needed) this.requestTile(picture, t, name(picture, t));
    this.evict();
  }

  private requestTile(picture: Picture, tile: TileKey, key: string): void {
    const known = this.tiles.get(key);
    if (known !== undefined) known.used = this.frame;
    if (known !== undefined || this.requests.has(key) || this.failed.has(key) || this.requests.size >= REQUESTS) return;
    const request = new AbortController();
    this.requests.set(key, request);
    this.source(picture.id, tile, request.signal).then(
      ({ rows, cols, cells }) => {
        if (this.requests.get(key) !== request) return;
        this.requests.delete(key);
        const texture = rasterTexture(cells, rows, cols, HalfFloatType);
        const material = this.material(RASTER_VERTEX, PICTURE_FRAGMENT, {
          uMap: { value: texture },
          uColors: { value: this.colormap("grays") },
          uLimits: { value: new Vector2(0, 1) },
          uRect: { value: new Vector4() },
          uCells: { value: new Vector2() },
          uTexture: { value: new Vector2(rows, cols) },
        });
        const mesh = new Mesh(this.square, material);
        mesh.frustumCulled = false;
        this.scene.add(mesh);
        const bytes = 2 * rows * cols;
        this.bytes += bytes;
        this.tiles.set(key, { mesh, texture, bytes, used: this.frame });
        this.changed();
      },
      () => {
        if (this.requests.get(key) !== request) return;
        this.requests.delete(key);
        this.failed.add(key); // a picture that the server no longer keeps
      },
    );
  }

  private abortExcept(keep: ReadonlySet<string>): void {
    for (const [key, request] of [...this.requests]) {
      if (keep.has(key)) continue;
      this.requests.delete(key);
      request.abort();
    }
  }

  private evict(): void {
    if (this.bytes <= TILE_BYTES) return;
    const old = [...this.tiles].filter(([, tile]) => tile.used < this.frame).sort((a, b) => a[1].used - b[1].used);
    for (const [key] of old) {
      if (this.bytes <= TILE_BYTES) return;
      this.dropTile(key);
    }
  }

  private dropTile(key: string): void {
    const tile = this.tiles.get(key);
    if (tile === undefined) return;
    this.tiles.delete(key);
    this.bytes -= tile.bytes;
    this.scene.remove(tile.mesh);
    tile.mesh.material.dispose();
    tile.texture.dispose();
  }

  // ---------------------------------------------------------------- meshes

  private colormap(name: ColormapName): DataTexture {
    const known = this.colors.get(name);
    if (known !== undefined) return known;
    const texture = new DataTexture(colorTable(name), 256, 1, RGBAFormat, UnsignedByteType);
    texture.minFilter = texture.magFilter = NearestFilter;
    texture.needsUpdate = true;
    this.colors.set(name, texture);
    return texture;
  }

  private material(vertexShader: string, fragmentShader: string, uniforms: Uniforms): RawShaderMaterial {
    // the shared uniforms are the same objects in every material
    return new RawShaderMaterial({ glslVersion: GLSL3, vertexShader, fragmentShader, uniforms: { ...this.shared, ...uniforms }, transparent: true, depthTest: false, depthWrite: false, side: 2 });
  }

  private raster(name: string, order: number, raster: Raster<Float32Array | Uint8Array> | null, type: TextureDataType, fragment: string, uniforms: Uniforms): void {
    this.drop(name);
    if (raster === null || raster.cells.length === 0) return;
    const { rows, cols, x0, dx, y0, dy } = raster;
    const map = rasterTexture(raster.cells, rows, cols, type);
    const material = this.material(RASTER_VERTEX, fragment, {
      ...uniforms,
      uMap: { value: map },
      uRect: { value: new Vector4(x0 - dx / 2, y0 - dy / 2, x0 + (cols - 0.5) * dx, y0 + (rows - 0.5) * dy) },
      uCells: { value: new Vector2(rows, cols) },
      uTexture: { value: new Vector2(rows, cols) },
    });
    this.add(name, order, this.square, material);
  }

  private instances(name: string, order: number, shape: number[], count: number, attributes: Record<string, [Float32Array | Uint8Array, number, boolean?]>, vertex: string, fragment: string, uniforms: Uniforms): void {
    this.drop(name);
    const geometry = new InstancedBufferGeometry();
    geometry.setAttribute("position", new Float32BufferAttribute(shape, 2));
    for (const [key, [values, size, normalized]] of Object.entries(attributes)) geometry.setAttribute(key, new InstancedBufferAttribute(values, size, normalized));
    geometry.instanceCount = count;
    this.add(name, order, geometry, this.material(vertex, fragment, uniforms));
  }

  private add(name: string, order: number, geometry: BufferGeometry, material: RawShaderMaterial): void {
    const mesh = new Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.renderOrder = order;
    // The renderer sorts by order alone. The positions have no depth, from which it would
    // compute a sphere for the sorting.
    geometry.boundingSphere = new Sphere();
    this.scene.add(mesh);
    this.meshes.set(name, mesh);
  }

  private drop(name: string): void {
    const mesh = this.meshes.get(name);
    if (mesh === undefined) return;
    this.meshes.delete(name);
    this.scene.remove(mesh);
    if (mesh.geometry !== this.square) mesh.geometry.dispose();
    const map = mesh.material.uniforms.uMap?.value as DataTexture | undefined;
    map?.dispose();
    mesh.material.dispose();
  }
}
