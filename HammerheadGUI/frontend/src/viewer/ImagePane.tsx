import { useEffect } from "react";
import { bytes, floats, number, text } from "../session/layers";
import { useApp, useLayer, useSession } from "../session/session";
import { usePickPanes } from "../shell/panes";
import { arrows, imagePicture, overlayBand, overlayLabels, overlayLines, overlayMarkers, shadeRaster, trackLines } from "./content";
import { ImageToolbar } from "./toolbars";
import { usePlane, useReadout } from "./usePlane";
import { gridExtent } from "./view2d";

/** The image viewer: the frames of the representative pair with the masks, vectors, and the tool's drawing over them. */
export function ImagePane() {
  const app = useApp();
  const session = useSession();
  const { showInspector } = usePickPanes();
  const [host, plane] = usePlane("image");
  const [readout, hover] = useReadout("image");
  const image = useLayer("image");
  const shade = useLayer("shade");
  const vectors = useLayer("vectors");
  const overlay = useLayer("overlay");

  useEffect(() => {
    if (plane === null) return;
    const picture = imagePicture(image, app.autoContrast);
    const worst = number(overlay, "error_high");
    plane.renderer.setPicture(picture);
    plane.setFrame(
      picture === null
        ? null
        : {
            extent: gridExtent(picture),
            up: false,
            xlabel: text(image, "xlabel"),
            ylabel: text(image, "ylabel"),
            title: text(image, "title"),
            background: "#20242b",
            labels: overlayLabels(overlay),
            ...overlayBand(overlay),
            grips: floats(undefined, ""),
            colorbar: worst > 0 ? { colormap: "plasma", low: 0, high: worst, label: "reprojection error (px)" } : null,
          },
    );
  }, [plane, image, overlay, app.autoContrast]);
  useEffect(() => {
    plane?.renderer.setShade(shadeRaster(shade));
    plane?.invalidate();
  }, [plane, shade]);
  useEffect(() => {
    plane?.renderer.setLines("tracks", 4, trackLines(vectors), 1.5);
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
    const { call, store } = session;
    const tool = () => store.getState().properties.viewerTool ?? "none";
    plane.gestures = {
      // The server knows the newest tool, and it ignores a click without one.
      click: (x, y) => call("hh_canvas_click", x, y),
      altClick: () => call("hh_canvas_alt_click"),
      key(key) {
        if (tool() === "none") return false;
        call("hh_canvas_key", key);
        return true;
      },
      hover,
    };
  }, [plane, session, hover]);

  const empty = image !== undefined && imagePicture(image, false) === null;
  const frames = app.modality === "stereo" ? app[`camera${app.camera === 2 ? 2 : 1}Frames`] : app.frameCount;
  return (
    <div className="viewer">
      <ImageToolbar />
      <div className="viewer-canvas" ref={host} onPointerEnter={() => plane?.focus()}>
        {empty && frames > 0 && (
          <div className="viewer-empty" role="status">
            {text(image, "title") || "Loading the picture"}
          </div>
        )}
        {empty && frames === 0 && (
          <div className="viewer-empty">
            <p>No frames yet</p>
            <button type="button" onClick={() => (session.call("hh_set_step", "images"), showInspector())}>
              Choose the recording's frames
            </button>
          </div>
        )}
      </div>
      <div className="viewer-readout">
        <span>{readout}</span>
        {bytes(shade, "cells").length > 0 && <span className="shade-key">shaded: excluded from the analysis</span>}
      </div>
    </div>
  );
}
