// The colormaps of the viewers: gray for pictures, viridis for magnitudes, and blue to red
// through white for signed fields.

export type ColormapName = "grays" | "viridis" | "diverging";

type Stop = readonly [number, number, number];

// Even stops along each map, interpolated linearly in between.
const STOPS: Record<ColormapName, readonly Stop[]> = {
  grays: [
    [0, 0, 0],
    [255, 255, 255],
  ],
  viridis: [
    [68, 1, 84],
    [72, 26, 108],
    [71, 47, 125],
    [65, 68, 135],
    [57, 86, 140],
    [49, 104, 142],
    [42, 120, 142],
    [35, 136, 142],
    [31, 152, 139],
    [34, 168, 132],
    [53, 183, 121],
    [84, 197, 104],
    [122, 209, 81],
    [165, 219, 54],
    [210, 226, 27],
    [253, 231, 37],
  ],
  diverging: [
    [5, 48, 97],
    [33, 102, 172],
    [67, 147, 195],
    [146, 197, 222],
    [209, 229, 240],
    [247, 247, 247],
    [253, 219, 199],
    [244, 165, 130],
    [214, 96, 77],
    [178, 24, 43],
    [103, 0, 31],
  ],
};

export function isColormap(name: string): name is ColormapName {
  return name in STOPS;
}

/** The color at `t`, clamped to 0 through 1, as bytes. */
export function colorAt(name: ColormapName, t: number): Stop {
  const stops = STOPS[name];
  const s = Math.min(Math.max(Number.isFinite(t) ? t : 0, 0), 1) * (stops.length - 1);
  const k = Math.min(Math.floor(s), stops.length - 2);
  const f = s - k;
  const mix = (i: 0 | 1 | 2) => Math.round(stops[k][i] + f * (stops[k + 1][i] - stops[k][i]));
  return [mix(0), mix(1), mix(2)];
}

/** The map as 256 opaque RGBA colors, for a texture. */
export function colorTable(name: ColormapName): Uint8Array<ArrayBuffer> {
  const table = new Uint8Array(256 * 4);
  for (let k = 0; k < 256; k++) table.set([...colorAt(name, k / 255), 255], 4 * k);
  return table;
}
