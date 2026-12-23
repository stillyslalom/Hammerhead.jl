// The bar under the viewers that chooses the representative pair, the frame, and the camera.
// With the results viewer in use, it steps through the results instead.

import { useEffect, useState } from "react";
import { useApp, useSession } from "../session/session";

export function Scrubber() {
  const app = useApp();
  const session = useSession();
  const stereo = app.modality === "stereo";
  const results = app.viewerPane === "results" && app.hasResults;
  // While the slider moves, it shows its own position, and only the newest one is sent.
  const [moving, setMoving] = useState<number | null>(null);
  const [sent, setSent] = useState(false);
  useEffect(() => {
    if (moving === null || sent) return;
    if (moving === app.pairIndex) return setMoving(null);
    setSent(true);
    void session.client.call("hh_select_pair", moving).finally(() => setSent(false));
  }, [moving, sent, app.pairIndex, session]);
  const { pairIndex, pairCount, review } = app;
  const noun = review === "selfcal" ? "Pass" : results ? "Result" : "Pair";
  const shown = moving ?? pairIndex;
  const go = (index: number) => setMoving(Math.min(Math.max(index, 1), Math.max(pairCount, 1)));
  return (
    <div className="scrubber">
      <strong>{noun}</strong>
      <button type="button" title="Previous (←)" disabled={pairCount < 1 || shown <= 1} onClick={() => go(shown - 1)}>
        ‹
      </button>
      <input
        type="range"
        aria-label={noun}
        min={1}
        max={Math.max(2, pairCount)}
        value={Math.min(shown, Math.max(2, pairCount))}
        disabled={pairCount < 2}
        onChange={(event) => go(Number(event.target.value))}
      />
      <button type="button" title="Next (→)" disabled={shown >= pairCount} onClick={() => go(shown + 1)}>
        ›
      </button>
      <span className="scrubber-count">{pairCount > 0 ? `${shown} of ${pairCount}` : results ? "no results" : "no pairs"}</span>
      {review === "" && (
        <span className="segmented" role="radiogroup" aria-label="Frame">
          {(["a", "b"] as const).map((frame) => (
            <button key={frame} type="button" role="radio" aria-checked={app.shown === frame} className={app.shown === frame ? "pressed" : undefined} title={frame === "a" ? "A or Shift+←" : "B or Shift+→"} onClick={() => session.call("hh_show_frame", frame)}>
              Frame {frame.toUpperCase()}
            </button>
          ))}
        </span>
      )}
      {stereo && (
        <span className="segmented" role="radiogroup" aria-label="Camera">
          {[1, 2].map((camera) => (
            <button key={camera} type="button" role="radio" aria-checked={app.camera === camera} className={app.camera === camera ? "pressed" : undefined} onClick={() => session.call("hh_set_camera", camera)}>
              Camera {camera}
            </button>
          ))}
        </span>
      )}
      {review === "" && <span className="scrubber-summary">{app.framesSummary}</span>}
    </div>
  );
}
