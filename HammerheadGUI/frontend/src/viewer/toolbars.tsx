// The controls above the two viewers. They set what a viewer shows and what a click does,
// and they are independent of the settings page that is open.

import type { ReactNode } from "react";
import { useApp, useCall } from "../session/session";
import { usePickPanes } from "../shell/panes";
import { planes } from "./usePlane";

interface Tool {
  key: string;
  text: string;
  tip: string;
}

const IMAGES: Record<string, string> = { frame: "Raw", processed: "Processed", dewarped: "Dewarped", plate: "Plate", ruler: "Ruler" };
const VECTORS: Record<string, string> = { none: "No vectors", test: "Pair test", run: "Latest run", disparity: "Disparity" };
const TOOLS: Record<string, Tool> = {
  none: { key: "none", text: "Look", tip: "Drag to move the view, turn the wheel to zoom" },
  probe: { key: "probe", text: "Probe", tip: "Click to correlate one window\nRight-click removes the probe" },
  pass_probe: { key: "pass_probe", text: "Final-pass probe", tip: "Click to correlate one final-pass window\nRight-click removes the probe" },
  mask: { key: "mask", text: "Mask", tip: "Click to add polygon vertices\nRight-click closes the polygon" },
  roi: { key: "roi", text: "Region", tip: "Click two opposite corners of the region" },
  scale: { key: "scale", text: "Scale", tip: "Click two points of known separation" },
};
/** The Prepare page that belongs to a tool. The probe also has its options there. */
const TOOL_PAGES: Record<string, string> = { probe: "preprocess", mask: "mask", roi: "roi", scale: "scale" };

const list = (choices: string | undefined): string[] => (choices ?? "").split("|").filter((x) => x !== "");

function Select({ label, value, options, wide, onPick }: { label: string; wide?: boolean; value: string; options: readonly { value: string; text: string }[]; onPick: (value: string) => void }) {
  return (
    <select className={wide ? "wide" : undefined} aria-label={label} title={label} value={value} onChange={(event) => onPick(event.target.value)}>
      {options.map((option) => (
        <option key={option.value} value={option.value}>
          {option.text}
        </option>
      ))}
    </select>
  );
}

function Toggle({ on, tip, onToggle, children }: { on: boolean; tip: string; onToggle: (on: boolean) => void; children: ReactNode }) {
  return (
    <button type="button" className={on ? "pressed" : undefined} aria-pressed={on} title={tip} onClick={() => onToggle(!on)}>
      {children}
    </button>
  );
}

function Tools({ tools, value, disabled, onPick }: { tools: readonly Tool[]; value: string; disabled?: (key: string) => boolean; onPick: (key: string) => void }) {
  return (
    <span className="segmented" role="radiogroup" aria-label="Tool">
      {tools.map((tool) => (
        <button key={tool.key} type="button" role="radio" aria-checked={tool.key === value} className={tool.key === value ? "pressed" : undefined} title={tool.tip} disabled={disabled?.(tool.key)} onClick={() => onPick(tool.key)}>
          {tool.text}
        </button>
      ))}
    </span>
  );
}

function Fit({ pane }: { pane: "image" | "results" }) {
  return (
    <button type="button" title={"Show the whole picture (F)\nShift+drag zooms to a box"} onClick={() => planes[pane]?.fit()}>
      Fit
    </button>
  );
}

export function ImageToolbar() {
  const app = useApp();
  const call = useCall();
  const { showInspector } = usePickPanes();
  const images = list(app.viewerImages).filter((key) => key !== "ruler" || app.rulerName !== "" || app.viewerImage === "ruler");
  const sources = list(app.viewerVectorSources);
  const pick = (key: string) => {
    call("hh_set_viewer", "tool", key);
    const page = TOOL_PAGES[key];
    if (page !== undefined) {
      call("hh_set_prepare_page", page);
      call("hh_set_step", "prepare");
    } else if (key === "pass_probe") {
      call("hh_set_step", "passes");
    } else return;
    showInspector();
  };
  const contrast = (
    <Toggle on={app.autoContrast} tip="Stretch the shown intensities. Display only" onToggle={(on) => call("hh_set_contrast", on)}>
      Auto contrast
    </Toggle>
  );
  // A calibration review shows its plates and nothing else.
  if (app.review !== "") {
    return (
      <div className="viewer-bar">
        <span className="viewer-bar-gap" />
        {contrast}
        <Fit pane="image" />
      </div>
    );
  }
  return (
    <div className="viewer-bar">
      <Tools tools={list(app.viewerTools).map((key) => TOOLS[key] ?? { key, text: key, tip: "" })} value={app.viewerTool} onPick={pick} />
      <span className="viewer-bar-gap" />
      <Select label="Picture" value={app.viewerImage} options={images.map((key) => ({ value: key, text: IMAGES[key] ?? key }))} onPick={(key) => call("hh_set_viewer", "image", key)} />
      <Select label="Vectors" value={app.viewerVectors} options={sources.map((key) => ({ value: key, text: VECTORS[key] ?? key }))} onPick={(key) => call("hh_set_viewer", "vectors", key)} />
      {app.particleMode ? (
        <Toggle on={app.viewerParticles} tip="Circle detected particles" onToggle={(on) => call("hh_set_viewer", "particles", on)}>
          Particles
        </Toggle>
      ) : (
        <Toggle on={app.viewerWindows} tip="Outline the window of each pass" onToggle={(on) => call("hh_set_viewer", "windows", on)}>
          Windows
        </Toggle>
      )}
      {contrast}
      <Fit pane="image" />
    </div>
  );
}

const RESULT_TOOLS: readonly Tool[] = [
  { key: "inspect", text: "Inspect", tip: "Click a vector to read its values" },
  { key: "profile", text: "Profile", tip: "Click two points to sample the field along a line" },
  { key: "circulation", text: "Circulation", tip: "Click the vertices of a contour\nRight-click closes the contour" },
];

export function ResultsToolbar() {
  const app = useApp();
  const call = useCall();
  const { showPanel } = usePickPanes();
  if (!app.hasResults) return <div className="viewer-bar" />;
  const keys = app.resultFieldKeys.split("\n");
  const labels = app.resultFieldLabels.split("\n");
  return (
    <div className="viewer-bar">
      <Tools
        tools={RESULT_TOOLS}
        value={app.resultTool}
        disabled={(key) => key !== "inspect" && !app.resultToolsAvailable}
        onPick={(key) => {
          call("hh_result_tool", key);
          if (key !== "inspect") showPanel("reading");
        }}
      />
      {app.resultTool !== "inspect" && (
        <button type="button" title="Remove the line or contour (Escape)" onClick={() => call("hh_result_clear_tool")}>
          Clear
        </button>
      )}
      <span className="viewer-bar-gap" />
      <Select wide label="Field" value={app.resultField} options={keys.map((value, k) => ({ value, text: labels[k] ?? value }))} onPick={(key) => call("hh_result_field", key)} />
      <Toggle on={app.resultVectors} tip="Draw vectors over the field" onToggle={(on) => call("hh_result_vectors", on)}>
        Vectors
      </Toggle>
      <Fit pane="results" />
    </div>
  );
}
