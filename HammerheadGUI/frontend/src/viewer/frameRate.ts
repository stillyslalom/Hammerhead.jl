// Measures how smoothly a viewer draws. The measurement moves the view in a small circle,
// so every frame draws the picture, the vectors, and the axes again.

import type { Plane } from "./plane";

export interface FrameTimes {
  /** Frames per second over the whole measurement. */
  rate: number;
  /** The intervals between frames in milliseconds: the median, the slowest percent, and the longest. */
  median: number;
  slow: number;
  longest: number;
}

/** Summarize the times at which the frames were drawn, in milliseconds. */
export function frameTimes(times: readonly number[]): FrameTimes {
  const intervals = times.slice(1).map((t, k) => t - times[k]);
  if (intervals.length === 0) return { rate: 0, median: 0, slow: 0, longest: 0 };
  const sorted = [...intervals].sort((a, b) => a - b);
  const at = (q: number) => sorted[Math.min(Math.floor(q * sorted.length), sorted.length - 1)];
  return { rate: (1000 * intervals.length) / (times[times.length - 1] - times[0]), median: at(0.5), slow: at(0.99), longest: sorted[sorted.length - 1] };
}

/** Move the view for `seconds`, and return the frame times. The view returns to its start. */
export function measureFrameRate(plane: Plane, seconds = 5): Promise<FrameTimes> {
  const start = plane.current;
  const { fitted } = plane;
  if (start === null) return Promise.resolve(frameTimes([]));
  return new Promise((resolve) => {
    const times: number[] = [];
    const step = (now: number) => {
      times.push(now);
      const t = (now - times[0]) / 1000;
      if (t >= seconds) {
        if (fitted) plane.fit();
        else plane.setView(start);
        return resolve(frameTimes(times));
      }
      const radius = 80 / start.zoom;
      plane.setView({ ...start, cx: start.cx + radius * Math.sin(3 * t), cy: start.cy + radius * (1 - Math.cos(3 * t)) });
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
}

/** The measurement as text for a dialog. */
export function frameRateText(times: FrameTimes, subject: string, device: string): string {
  const ms = (x: number) => `${x.toFixed(1)} ms`;
  return [`${times.rate.toFixed(0)} frames per second`, `Between frames: ${ms(times.median)} median, ${ms(times.slow)} for the slowest 1%, ${ms(times.longest)} at most`, subject, device].filter((line) => line !== "").join("\n");
}
