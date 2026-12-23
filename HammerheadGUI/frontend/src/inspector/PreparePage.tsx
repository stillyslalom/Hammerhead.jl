import { useEffect, useState } from "react";
import { OPERATIONS } from "../protocol";
import { useApp, useCall, useRows } from "../session/session";
import { OPEN_MASK, OPEN_RULER, SAVE_MASK, openMasks, useChooseFile } from "../shell/files";
import { usePickPanes } from "../shell/panes";
import { Button, Buttons, CheckRow, Choice, ErrorText, Note, NumberRow, Pages, Row, Section, StatusNote, TextRow } from "./controls";
import { EditBox } from "./EditBox";
import { PatternRows } from "./PatternRows";

/** Give the image viewer the tool of a settings page, and bring that viewer to the front. */
function useTool(): (tool: string) => void {
  const call = useCall();
  const { showPanel } = usePickPanes();
  return (tool) => {
    showPanel("image");
    call("hh_set_viewer", "tool", tool);
  };
}

/** The button that arms a page's tool in the image viewer. */
export function ToolButton({ tool, text, disabled }: { tool: string; text: string; disabled?: boolean }) {
  const { viewerTool } = useApp();
  const pick = useTool();
  const on = viewerTool === tool;
  return (
    <button type="button" className={on ? "pressed" : "primary"} aria-pressed={on} disabled={disabled} onClick={() => pick(on ? "none" : tool)}>
      {text}
    </button>
  );
}

function PreprocessSteps() {
  const call = useCall();
  const steps = useRows("prepModel");
  const split = (text: string) => (text === "" ? [] : text.split("|"));
  if (steps.length === 0) return <Note text="No preprocessing. The analysis uses the frames as they are." />;
  return (
    <ol className="prep-steps">
      {steps.map((step) => {
        const labels = split(step.optionLabels);
        const values = split(step.optionValues);
        return (
          <li key={step.number}>
            <div className="step-head">
              <span className="step-title">
                {step.number}. {step.label}
              </span>
              <button type="button" className="square" title="Run earlier" disabled={step.number === 1} onClick={() => call("hh_move_step", step.number, -1)}>
                ↑
              </button>
              <button type="button" className="square" title="Run later" disabled={step.number === steps.length} onClick={() => call("hh_move_step", step.number, 1)}>
                ↓
              </button>
              <button type="button" className="square" title="Remove this step" onClick={() => call("hh_remove_step", step.number)}>
                ✕
              </button>
            </div>
            {split(step.optionKeys).map((key, k) => (
              <TextRow key={key} label={labels[k]} value={values[k] ?? ""} onCommit={(text) => call("hh_set_step_option", step.number, key, text)} />
            ))}
            {step.error !== "" && <p className="note error-text">{step.error}</p>}
          </li>
        );
      })}
    </ol>
  );
}

const ADDABLE = OPERATIONS.map(([value, label]) => ({ value: value as string, text: label.charAt(0).toUpperCase() + label.slice(1) }));

function PreprocessPage() {
  const app = useApp();
  const call = useCall();
  const { showPanel } = usePickPanes();
  const stereo = app.modality === "stereo";
  const [adding, setAdding] = useState("highpass_filter");
  const [frames, setFrames] = useState(10);
  // the background step needs an estimate, which some recordings cannot give
  const canEstimate = app.backgroundNote === "";
  const options = canEstimate ? ADDABLE : ADDABLE.filter((option) => option.value !== "subtract_background");
  const show = (image: string) => {
    showPanel("image");
    call("hh_set_viewer", "image", image);
  };
  return (
    <>
      <Section id="prepare.steps" title="Preprocessing">
        <Note text="Steps run in order on every frame before correlation, exactly as listed." />
        {stereo && <CheckRow label="Separate steps per camera" tip="Turning this off keeps camera 1's steps, without its background" checked={app.separatePreprocessing} onToggle={(on) => call("hh_set_separate_preprocessing", on)} />}
        {stereo && <Note text={app.separatePreprocessing ? `Camera ${app.camera}'s steps` : "One list for both cameras"} />}
        <PreprocessSteps />
        <Buttons>
          <Choice options={options} value={adding} onPick={setAdding} />
          <Button text="Add step" disabled={app.backgroundRunning} onClick={() => (adding === "subtract_background" ? call("hh_estimate_background", frames) : call("hh_add_step", adding))} />
        </Buttons>
        <StatusNote text={app.prepareStatus} />
        <Note text={`Pipeline: ${app.pipelineSummary}`} />
        <ErrorText text={app.previewStatus} />
        <Buttons>
          <Button text="Show raw" disabled={app.viewerImage !== "processed"} onClick={() => show(stereo ? "dewarped" : "frame")} />
          <Button text="Show processed" disabled={app.viewerImage === "processed"} onClick={() => show("processed")} />
        </Buttons>
      </Section>
      <Section id="prepare.background" title="Background">
        {canEstimate ? (
          <>
            <NumberRow label="From the first" unit="frames" value={frames} min={1} max={1000} onPick={setFrames} />
            <Buttons>
              <Button
                text="Estimate background"
                tip={stereo ? "Each camera's pixel-wise minimum over its first frames, subtracted first" : "Pixel-wise minimum of the first frames, subtracted as the first step"}
                disabled={app.backgroundRunning || app.recordingPairs === 0}
                onClick={() => call("hh_estimate_background", frames)}
              />
              {app.backgroundRunning && <span className="spinner" aria-label="Estimating" />}
            </Buttons>
          </>
        ) : (
          <Note text={app.backgroundNote} />
        )}
      </Section>
      <Section id="prepare.probe" title="Correlation probe">
        <Note text="Click the image to correlate one window of the processed pair there. A clear peak in several places (ratio well above 1.5) means that the preprocessing suits the images." />
        <NumberRow label="Window" unit="px" value={app.probeWindow} min={8} max={1024} step={8} onPick={(value) => call("hh_set_probe_window", value)} />
        <Buttons>
          <ToolButton tool="probe" text="Probe on the image" disabled={!app.hasFrameSize} />
          <Button text="Remove probe" onClick={() => call("hh_clear_probe")} />
        </Buttons>
        {app.probeSummary !== "" && <p className="output-lines">{app.probeSummary}</p>}
      </Section>
    </>
  );
}

function MaskPage() {
  const app = useApp();
  const call = useCall();
  const choose = useChooseFile();
  const pick = useTool();
  const [margin, setMargin] = useState(2);
  const stereo = app.modality === "stereo";
  const act = (name: string) => () => call("hh_mask_action", name);
  return (
    <>
      <Section id="mask.draw" title="Mask">
        <Note text="Draw polygons over regions without valid particles (walls, reflections, shadows). Click to add vertices and right-click to close the polygon. Backspace undoes a vertex, and Escape cancels. Click inside a polygon to select it, and Delete removes it." />
        <Buttons>
          <ToolButton tool="mask" text="Draw on the image" disabled={!app.hasFrameSize} />
          <Button
            text="New hole"
            tip="The next polygon restores an area inside an excluded region"
            disabled={!app.hasFrameSize || app.maskDrawing}
            onClick={() => {
              pick("mask");
              call("hh_mask_action", "hole");
            }}
          />
          <Button text="Undo vertex" disabled={!app.maskDrawing} onClick={act("undo")} />
          <Button text="Close polygon" disabled={!app.maskDrawing} onClick={act("close")} />
          <Button text="Delete selected" disabled={!app.maskSelected} onClick={act("delete")} />
          <Button text="Clear mask" disabled={!app.hasMask && !app.maskDrawing} onClick={act("clear")} />
        </Buttons>
        <NumberRow label="Margin" unit="px" value={margin} min={1} max={64} disabled={!app.hasMask} onPick={setMargin} />
        <Buttons>
          <Button text="Grow" tip="Widen the excluded area. Polygons become a fixed raster mask" disabled={!app.hasMask} onClick={() => call("hh_mask_morph", "grow", margin)} />
          <Button text="Shrink" tip="Narrow the excluded area. Polygons become a fixed raster mask" disabled={!app.hasMask} onClick={() => call("hh_mask_morph", "shrink", margin)} />
        </Buttons>
        <Note text={app.maskStatus} />
        <Buttons>
          <Button text="Open mask image…" disabled={!app.hasFrameSize} onClick={() => choose(OPEN_MASK, ([path]) => call("hh_load_mask", path))} />
          <Button text="Save mask image…" disabled={!app.hasMask} onClick={() => choose(SAVE_MASK, ([path]) => call("hh_save_mask", path))} />
        </Buttons>
      </Section>
      {!stereo && (
        <Section id="mask.frames" title="Per-frame mask images" collapsed={app.frameMaskCount === 0}>
          <Note text="For a moving boundary: one mask image per frame (white = excluded), in frame order. Each pair is analyzed with both of its frames' mask images and the mask above. They are input data like the frames, and the settings do not save them." />
          <PatternRows camera={3} noun="mask images" />
          <Buttons>
            <Button text="Add mask images…" onClick={() => choose(openMasks("Add mask images (one per frame, white = excluded)"), (paths) => call("hh_add_frame_masks", paths.join("\n")))} />
            <Button text="Clear" disabled={app.frameMaskCount === 0} onClick={() => call("hh_clear_frame_masks")} />
          </Buttons>
          <Note text={app.frameMasksInfo} />
        </Section>
      )}
    </>
  );
}

function RegionPage() {
  const app = useApp();
  const call = useCall();
  const { roiRowFirst: r1, roiRowLast: r2, roiColFirst: c1, roiColLast: c2 } = app;
  const [bounds, setBounds] = useState([r1, r2, c1, c2]);
  useEffect(() => setBounds([r1, r2, c1, c2]), [r1, r2, c1, c2]);
  const box = (k: number, label: string) => <EditBox className="short" aria-label={label} value={bounds[k]} disabled={!app.hasFrameSize} onCommit={(text) => setBounds(bounds.map((old, j) => (j === k ? text : old)))} />;
  return (
    <Section id="region" title="Region of interest">
      <Note text="Analyze only part of each frame. Click two opposite corners on the image, or enter the bounds as inclusive pixels. Vectors keep the coordinates of the whole image." />
      {app.particleMode && <Note tone="warning" text="Particle analysis covers whole frames. Clear the region, and mask the parts to leave out instead." />}
      <Row label="Rows (y)">
        <span className="inline">
          {box(0, "First row")} to {box(1, "Last row")}
        </span>
      </Row>
      <Row label="Columns (x)">
        <span className="inline">
          {box(2, "First column")} to {box(3, "Last column")}
        </span>
      </Row>
      <Buttons>
        <ToolButton tool="roi" text="Set on the image" disabled={!app.hasFrameSize} />
        <Button text="Apply bounds" disabled={!app.hasFrameSize} onClick={() => call("hh_set_roi", bounds[0], bounds[1], bounds[2], bounds[3])} />
        <Button text="Full image" disabled={!app.hasRoi} onClick={() => call("hh_clear_roi")} />
      </Buttons>
      <Note text={app.roiSummary} />
      <ErrorText text={app.roiError} />
    </Section>
  );
}

function ScalePage() {
  const app = useApp();
  const call = useCall();
  const choose = useChooseFile();
  const pick = useTool();
  const stereo = app.modality === "stereo";
  const set = (field: string) => (text: string) => call("hh_set_scale", field, text);
  return (
    <>
      <Section id="scale" title="Physical scale">
        <Note
          text={
            stereo
              ? `Stereo vectors are in the calibration's world units (${app.scaleWorldUnit}) per frame. Enter the time between exposures to show velocities.`
              : "Attach a physical scale so that results show positions and velocities in physical units. Without one, they stay in pixels and frames."
          }
        />
        {!stereo && <TextRow label="Pixel size" placeholder="e.g. 0.02" value={app.scalePixelSize} onCommit={set("pixel_size")} />}
        <TextRow label="Length unit" placeholder={stereo ? app.scaleWorldUnit : "mm"} value={app.scaleLengthUnit} onCommit={set("length_unit")} />
        <TextRow label="Time between frames" placeholder="e.g. 0.001" value={app.scaleDt} onCommit={set("dt")} />
        <TextRow label="Time unit" placeholder="s" value={app.scaleTimeUnit} onCommit={set("time_unit")} />
        <Buttons>
          <Button text="Remove scale" disabled={!app.hasScale} onClick={() => call("hh_clear_scale")} />
        </Buttons>
        <Note text={app.scaleSummary} />
        <ErrorText text={app.scaleError} />
      </Section>
      {!stereo && (
        <Section id="scale.measure" title="Measure the pixel size">
          <Note text="Click two points of known separation on the image (a ruler or calibration target), then enter their distance. A ruler photographed separately at the frames' magnification can be loaded instead." />
          <Buttons>
            <ToolButton tool="scale" text="Measure on the image" disabled={!app.hasFrameSize} />
            <Button
              text="Load a ruler image…"
              onClick={() =>
                choose(OPEN_RULER, ([path]) => {
                  call("hh_load_ruler", path);
                  call("hh_set_viewer", "image", "ruler");
                  pick("scale");
                })
              }
            />
            <Button
              text="Use the frames"
              disabled={app.rulerName === ""}
              onClick={() => {
                call("hh_clear_ruler");
                call("hh_set_viewer", "image", "frame");
              }}
            />
          </Buttons>
          <Note text={app.rulerName !== "" ? `Measuring on ${app.rulerName}` : "Measuring on the frames"} />
          <TextRow label="Distance" unit={app.scaleMeasureUnit} value={app.scaleSeparation} disabled={!app.hasFrameSize} onCommit={set("separation")} />
          <Buttons>
            <Button text="Clear points" disabled={!app.hasFrameSize} onClick={() => call("hh_clear_scale_points")} />
          </Buttons>
          <Note text={app.scaleMeasure} />
        </Section>
      )}
    </>
  );
}

const SUBPAGES: Record<string, () => React.JSX.Element> = { preprocess: PreprocessPage, mask: MaskPage, roi: RegionPage, scale: ScalePage };
const TABS = [
  { key: "preprocess", text: "Preprocess" },
  { key: "mask", text: "Mask" },
  { key: "roi", text: "Region" },
  { key: "scale", text: "Scale" },
];

export function PreparePage() {
  const app = useApp();
  const call = useCall();
  const Page = SUBPAGES[app.preparePage] ?? PreprocessPage;
  return (
    <>
      <h2>Prepare</h2>
      <Pages label="Prepare" pages={app.modality === "stereo" ? TABS.filter((tab) => tab.key !== "roi") : TABS} value={app.preparePage} onPick={(key) => call("hh_set_prepare_page", key)} />
      <Page />
    </>
  );
}
