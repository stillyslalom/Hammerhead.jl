// Writes synthetic frames for a check of the drawing speed: a pair of 2048 x 2048 pixels,
// whose test with the medium preset gives about 16,000 vectors, and a pair of 29 megapixels.
//
//     npm run bench -- <folder>
//
// Open each pair in the window, run the pair test, and choose View, Measure the frame rate.
// The files are uncompressed 16-bit TIFF images.

import { mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

/** An uncompressed 16-bit grayscale TIFF with one strip. */
function tiff(rows, cols, pixels) {
  const entries = [
    [256, 4, cols],
    [257, 4, rows],
    [258, 3, 16],
    [259, 3, 1],
    [262, 3, 1],
    [273, 4, 8],
    [277, 3, 1],
    [278, 4, rows],
    [279, 4, pixels.byteLength],
  ];
  const head = Buffer.alloc(8);
  head.write("II*\0", "latin1");
  head.writeUInt32LE(8 + pixels.byteLength, 4);
  const table = Buffer.alloc(2 + 12 * entries.length + 4);
  table.writeUInt16LE(entries.length, 0);
  entries.forEach(([tag, type, value], k) => {
    const at = 2 + 12 * k;
    table.writeUInt16LE(tag, at);
    table.writeUInt16LE(type, at + 2);
    table.writeUInt32LE(1, at + 4);
    if (type === 3) table.writeUInt16LE(value, at + 8);
    else table.writeUInt32LE(value, at + 8);
  });
  return Buffer.concat([head, Buffer.from(pixels.buffer), table]);
}

// A fixed sequence, so that every machine draws the same frames.
let state = 1;
const random = () => {
  state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
  return state / 2 ** 32;
};

/** Two frames of particles that turn slowly around the center. */
function pair(rows, cols, density = 0.03) {
  const frames = [0, 1].map(() => Uint16Array.from({ length: rows * cols }, () => 400 + 300 * random()));
  const angle = 16 / Math.hypot(rows, cols);
  for (let n = Math.round(density * rows * cols); n > 0; n--) {
    const at = [random() * rows, random() * cols];
    const peak = 8000 + 40000 * random();
    const moved = [at[0] + angle * (at[1] - cols / 2), at[1] - angle * (at[0] - rows / 2)];
    [at, moved].forEach(([r, c], k) => {
      for (let i = Math.max(0, Math.floor(r) - 3); i < Math.min(rows, Math.floor(r) + 4); i++) {
        for (let j = Math.max(0, Math.floor(c) - 3); j < Math.min(cols, Math.floor(c) + 4); j++) {
          const value = frames[k][i * cols + j] + peak * Math.exp(-((i - r) ** 2 + (j - c) ** 2) / 1.2);
          frames[k][i * cols + j] = Math.min(65535, value);
        }
      }
    });
  }
  return frames;
}

const folder = resolve(process.argv[2] ?? "bench-frames");
mkdirSync(folder, { recursive: true });
for (const [name, rows, cols] of [
  ["2048", 2048, 2048],
  ["29MP", 4384, 6576],
]) {
  pair(rows, cols).forEach((frame, k) => {
    const file = join(folder, `${name}_${"ab"[k]}.tif`);
    writeFileSync(file, tiff(rows, cols, frame));
    console.log(file);
  });
}
