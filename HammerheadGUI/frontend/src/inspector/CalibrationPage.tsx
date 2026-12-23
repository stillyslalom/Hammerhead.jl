import { useEffect, useState } from "react";
import { useApp, useCall, useRows } from "../session/session";
import { OPEN_CALIBRATION, SAVE_CALIBRATION, openFrames, useChooseFile } from "../shell/files";
import { usePickPanes } from "../shell/panes";
import { Button, Buttons, CheckRow, ChoiceRow, ErrorText, Note, NumberRow, Pages, Section, StatusNote, TextRow } from "./controls";
import { EditBox } from "./EditBox";

const TABS = [
  { key: "plates", text: "Plates" },
  { key: "detection", text: "Detection" },
  { key: "grid", text: "Dewarp grid" },
  { key: "selfcal", text: "Self-calibration" },
];
const ORIENTATIONS = [
  { value: "image", text: "Upright camera" },
  { value: "fiducials", text: "From the fiducial markers" },
];
export const MODELS = [
  { value: "soloff", text: "Soloff polynomial" },
  { value: "pinhole", text: "Pinhole" },
];
const COVERAGES = [
  { value: "intersection", text: "Seen by both cameras" },
  { value: "union", text: "Seen by either camera" },
];

/** Show a picture in the image viewer, optionally with vectors over it. */
function useShow(): (image: string, vectors?: string) => void {
  const call = useCall();
  const { showPanel } = usePickPanes();
  return (image, vectors) => {
    showPanel("image");
    call("hh_set_viewer", "image", image);
    if (vectors !== undefined) call("hh_set_viewer", "vectors", vectors);
  };
}

function Plates() {
  const app = useApp();
  const call = useCall();
  const choose = useChooseFile();
  const show = useShow();
  const plates1 = useRows("plates1Model");
  const plates2 = useRows("plates2Model");
  // The camera picked here counts from the click on, before the server has confirmed it.
  // Plates must not go to the camera that was shown before.
  const [picked, setPicked] = useState<1 | 2 | null>(null);
  useEffect(() => setPicked(null), [app.camera]);
  const camera = picked ?? (app.camera === 2 ? 2 : 1);
  const plates = camera === 2 ? plates2 : plates1;
  return (
    <Section id="calibration.plates" title="Plate images">
      <Pages
        label="Camera"
        pages={[1, 2].map((k) => ({ key: String(k), text: `Camera ${k} (${k === 1 ? app.calPlates1 : app.calPlates2})` }))}
        value={String(camera)}
        onPick={(key) => {
          setPicked(key === "2" ? 2 : 1);
          call("hh_set_camera", Number(key));
        }}
      />
      {plates.length > 0 && (
        <table className="plate-table">
          <thead>
            <tr>
              <th>Plate</th>
              <th>z ({app.calLengthUnit})</th>
              <th aria-label="Remove" />
            </tr>
          </thead>
          <tbody>
            {plates.map((plate) => (
              <tr key={plate.number} className={plate.number === app.calPlane && app.viewerImage === "plate" ? "selected" : undefined}>
                <td>
                  <button
                    type="button"
                    className="link"
                    title="Show this plate in the image viewer"
                    onClick={() => {
                      call("hh_select_plate", camera, plate.number);
                      show("plate");
                    }}
                  >
                    {plate.number}. {plate.label}
                  </button>
                  <span className="plate-fit">{plate.info === "" ? "not fitted" : plate.info}</span>
                </td>
                <td>
                  <EditBox className="short" aria-label={`z of plate ${plate.number}`} value={plate.z} onCommit={(text) => call("hh_set_plate_z", camera, plate.number, text)} />
                </td>
                <td>
                  <button type="button" className="square" title="Remove this plate" onClick={() => call("hh_remove_plate", camera, plate.number)}>
                    ✕
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <Buttons>
        <Button
          text="Add plate images…"
          primary={plates.length === 0}
          onClick={() =>
            choose(openFrames(`Add camera ${camera} calibration plates`), (paths) => {
              call("hh_add_plates", camera, paths.join("\n"));
              show("plate");
            })
          }
        />
        <Button text="Clear" disabled={plates.length === 0} onClick={() => call("hh_clear_plates", camera)} />
      </Buttons>
      <Note text="New plates start at z = 0. Enter each plate's z." />
    </Section>
  );
}

function Detection() {
  const app = useApp();
  const call = useCall();
  const set = (option: string) => (value: string | boolean) => call("hh_calibration_option", option, value);
  return (
    <Section id="calibration.detection" title="Dot grid and camera model">
      <TextRow label="Dot spacing" unit={app.calLengthUnit} placeholder="e.g. 15" value={app.calSpacing} onCommit={set("spacing")} />
      <TextRow label="Origin offset (x, y)" unit={app.calLengthUnit} placeholder="none" tip="World position of the dot at the square marker, from the origin dot" value={app.calOriginOffset} onCommit={set("origin_offset")} />
      <CheckRow label="Two-level plate" checked={app.calTwoLevel} onToggle={set("two_level")} />
      <TextRow label="Level separation" unit={app.calLengthUnit} disabled={!app.calTwoLevel} value={app.calLevelSeparation} onCommit={set("level_separation")} />
      <CheckRow label="Dark dots on a bright plate" checked={app.calInvert} onToggle={set("invert")} />
      <ChoiceRow label="Orientation" options={ORIENTATIONS} value={app.calOrientation} onPick={set("orientation")} />
      <TextRow label="World length unit" value={app.calLengthUnit} onCommit={set("length_unit")} />
      <ChoiceRow label="Camera model" options={MODELS} value={app.calModel} onPick={set("model")} />
    </Section>
  );
}

function Fit() {
  const app = useApp();
  const call = useCall();
  const show = useShow();
  return (
    <Section id="calibration.fit" title="Fit">
      <ErrorText text={app.calError} />
      <Buttons>
        <Button
          text="Fit cameras"
          primary={!app.hasDewarpers || app.calFitStale}
          disabled={app.calFitting || app.calPlates1 === 0 || app.calPlates2 === 0}
          onClick={() => {
            show("plate");
            call("hh_fit_calibration");
          }}
        />
        {app.calFitting && <span className="spinner" aria-label="Fitting" />}
      </Buttons>
      {app.calFitStale && <Note tone="warning" text="Plates or detection settings changed since the fit. Fit again." />}
      <StatusNote text={app.calFitStatus} />
      {app.calFitted && <Note text="Dots are colored by reprojection error, and the residual arrows are magnified by the factor in the viewer's title." />}
    </Section>
  );
}

function Grid() {
  const app = useApp();
  const call = useCall();
  const show = useShow();
  const set = (option: string) => (value: string) => call("hh_calibration_option", option, value);
  const disabled = !app.calCanBuild;
  return (
    <Section id="calibration.grid" title="Common dewarp grid">
      <ChoiceRow label="Coverage" options={COVERAGES} disabled={disabled} value={app.calCoverage} onPick={set("coverage")} />
      <TextRow label="Node spacing" unit={`${app.calLengthUnit}, or auto`} tip={'"auto" matches the cameras\' pixel size'} disabled={disabled} value={app.calGridSpacing} onCommit={set("grid_spacing")} />
      <TextRow label="Plane z" unit={app.calLengthUnit} disabled={disabled} value={app.calGridZ} onCommit={set("grid_z")} />
      <TextRow label="Margin" unit={app.calLengthUnit} disabled={disabled} value={app.calMargin} onCommit={set("margin")} />
      <Buttons>
        <Button
          text="Build grid"
          disabled={disabled || app.calBuilding}
          onClick={() => {
            show("dewarped");
            call("hh_build_dewarpers");
          }}
        />
        {app.calBuilding && <span className="spinner" aria-label="Building" />}
      </Buttons>
      <StatusNote text={app.calGridStatus} />
    </Section>
  );
}

function SelfCalibration() {
  const app = useApp();
  const call = useCall();
  const show = useShow();
  return (
    <Section id="calibration.selfcal" title="Self-calibration">
      <Note text="Correlates the two cameras' dewarped images of the same instant and moves the world frame onto the light sheet (Wieneke 2005). It needs the dewarp grid and the particle frames of both cameras." />
      <NumberRow label="Use the first" unit="pairs" disabled={!app.hasDewarpers} value={app.calSelfcalPairs} min={1} max={1000} onPick={(value) => call("hh_calibration_option", "selfcal_pairs", value)} />
      <CheckRow label="Keep disparity maps" disabled={!app.hasDewarpers} checked={app.calKeepMaps} onToggle={(on) => call("hh_calibration_option", "keep_disparity_maps", on)} />
      <Buttons>
        <Button
          text="Self-calibrate"
          disabled={!app.hasDewarpers || app.calSelfcalRunning || app.framesProblem !== ""}
          onClick={() => {
            show("dewarped", "disparity");
            call("hh_start_selfcal");
          }}
        />
        <Button text="Apply correction" disabled={!app.hasSelfcal || app.calSelfcalApplied || app.calSelfcalRunning} onClick={() => call("hh_apply_selfcal")} />
        {app.calSelfcalRunning && <span className="spinner" aria-label="Running" />}
        {app.calSelfcalApplied && <span className="ok-text">applied</span>}
      </Buttons>
      <StatusNote text={app.calSelfcalStatus} />
      {app.calHasMaps && (
        <>
          <NumberRow label="Disparity of pass" unit={`of ${app.calSelfcalPasses}`} value={app.calDisparityPass} min={1} max={Math.max(app.calSelfcalPasses, 1)} onPick={(value) => call("hh_set_disparity_pass", value)} />
          <Note text="Arrows run from camera 1 to camera 2, with one scale for every pass. They shrink once the correction is applied." />
          {app.viewerVectors !== "disparity" && (
            <Buttons>
              <Button text="Show the disparity map" onClick={() => show("dewarped", "disparity")} />
            </Buttons>
          )}
        </>
      )}
      {app.calSelfcalReport !== "" && <p className="output-lines">{app.calSelfcalReport}</p>}
    </Section>
  );
}

export function CalibrationPage() {
  const app = useApp();
  const call = useCall();
  const choose = useChooseFile();
  const page = app.calibrationPage;
  return (
    <>
      <h2>Calibration</h2>
      <Note text={app.calSummary} />
      <Buttons>
        <Button text="Open calibration…" tip="A saved calibration, or the one stored with stereo results" onClick={() => choose(OPEN_CALIBRATION, ([path]) => call("hh_open_calibration", path))} />
        <Button text="Save calibration…" tip="Both cameras (with an applied self-calibration) and the dewarp grid" disabled={!app.hasDewarpers} onClick={() => choose(SAVE_CALIBRATION, ([path]) => call("hh_save_calibration", path))} />
      </Buttons>
      <Pages label="Calibration" pages={TABS} value={page} onPick={(key) => call("hh_set_calibration_page", key)} />
      {page === "plates" && <Plates />}
      {page === "detection" && <Detection />}
      {(page === "plates" || page === "detection") && <Fit />}
      {page === "grid" && <Grid />}
      {page === "selfcal" && <SelfCalibration />}
    </>
  );
}
