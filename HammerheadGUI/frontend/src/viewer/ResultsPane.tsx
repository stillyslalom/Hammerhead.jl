import { useEffect } from "react";
import { floats, number, text, type Layer } from "../session/layers";
import { useApp, useLayer, useSession } from "../session/session";
import { arrows, coloredPoints, coloredTracks, colormapOf, overlayBand, overlayLabels, overlayLines, overlayMarkers, pointsExtent, resultsGrid, resultsPicture } from "./content";
import { ResultsToolbar } from "./toolbars";
import { usePlane, useReadout } from "./usePlane";
import { gridExtent, type Extent } from "./view2d";

function resultsExtent(layer: Layer): Extent {
  if (number(layer, "rows") > 0) return gridExtent(resultsGrid(layer));
  return pointsExtent(floats(layer, text(layer, "kind") === "tracks" ? "tracks" : "points"));
}

/** The results viewer: one field of the shown result with its vectors, and the inspection tools. */
export function ResultsPane() {
  const app = useApp();
  const session = useSession();
  const [host, plane] = usePlane("results");
  const [readout, hover] = useReadout("results");
  const results = useLayer("results");
  const vectors = useLayer("result_vectors");
  const overlay = useLayer("result_overlay");
  const kind = text(results, "kind") || "none";

  useEffect(() => {
    if (plane === null || results === undefined) return;
    const { renderer } = plane;
    const limits = { low: number(results, "low"), high: number(results, "high", 1), colormap: colormapOf(results) };
    renderer.setPicture(resultsPicture(results));
    renderer.setField(kind === "grid" ? { ...resultsGrid(results), ...limits, cells: floats(results, "cells") } : null);
    renderer.setLines("tracks", 4, coloredTracks(results), 1.5);
    renderer.setMarkers("particles", 4, coloredPoints(results));
    plane.invalidate();
  }, [plane, results, kind]);
  useEffect(() => {
    if (plane === null) return;
    if (results === undefined || kind === "none") return plane.setFrame(null);
    plane.setFrame({
      extent: resultsExtent(results),
      up: results.values.up === true,
      xlabel: text(results, "xlabel"),
      ylabel: text(results, "ylabel"),
      title: app.resultsLabel,
      background: kind === "image" ? "#20242b" : "#ffffff",
      labels: overlayLabels(overlay),
      ...overlayBand(overlay),
      grips: floats(overlay, "grips"),
      colorbar: { colormap: colormapOf(results), low: number(results, "low"), high: number(results, "high", 1), label: text(results, "label") },
    });
  }, [plane, results, overlay, kind, app.resultsLabel]);
  useEffect(() => {
    plane?.renderer.setArrows(arrows(vectors));
    plane?.invalidate();
  }, [plane, vectors]);
  useEffect(() => {
    if (plane === null) return;
    plane.renderer.setLines("overlay", 6, overlayLines(overlay), 2);
    plane.renderer.setMarkers("overlay points", 7, overlayMarkers(overlay));
    plane.invalidate();
  }, [plane, overlay]);
  useEffect(() => {
    if (plane === null) return;
    const { call } = session;
    plane.gestures = {
      click: (x, y, tolerance) => call("hh_result_click", x, y, tolerance),
      altClick: () => call("hh_result_alt_click"),
      moveGrip: (index, x, y) => call("hh_result_move_point", index + 1, x, y),
      key(key) {
        call("hh_result_key", key);
        return true;
      },
      hover,
    };
  }, [plane, session, hover]);

  return (
    <div className="viewer">
      <ResultsToolbar />
      <div className="viewer-canvas" ref={host} onPointerEnter={() => plane?.focus()}>
        {!app.hasResults && (
          <div className="viewer-empty">
            <p>{app.review !== "" ? "The report has no disparity maps. Call self_calibrate with keep_disparity_maps = true to keep them." : app.runRunning ? "The first result appears here when it finishes." : "No results yet. Run the analysis, or open a results file."}</p>
          </div>
        )}
      </div>
      <div className="viewer-readout">
        <span>{readout}</span>
      </div>
    </div>
  );
}
