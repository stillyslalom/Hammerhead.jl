import { useApp, useCall, useRows } from "../session/session";
import { Button, Buttons, CheckRow, ChoiceRow, ErrorText, Note, NumberBox, NumberRow, Pages, Row, Section, StatusNote, TextRow, type Option } from "./controls";
import { EditBox } from "./EditBox";
import { ToolButton } from "./PreparePage";

const PLANAR_MODES: Option[] = [
  { value: "sequence", text: "PIV, per pair (time series)" },
  { value: "ensemble", text: "PIV ensemble (one mean field)" },
  { value: "ptv", text: "PTV: particle matches per pair" },
  { value: "tracking", text: "Particle tracking through the frames" },
];
const STEREO_MODES: Option[] = [
  { value: "sequence", text: "Per pair (time series)" },
  { value: "ensemble", text: "Ensemble (one mean field)" },
];
const PRESETS = [
  { key: "low", text: "Low" },
  { key: "medium", text: "Medium" },
  { key: "high", text: "High" },
];
const CORRELATIONS: Option[] = [
  { value: "cross", text: "Cross-correlation" },
  { value: "phase", text: "Phase correlation" },
];
const SUBPIXEL: Option[] = [
  { value: "gauss3", text: "3-point Gaussian" },
  { value: "gauss9", text: "9-point Gaussian" },
  { value: "gauss2d", text: "2-D Gaussian fit" },
];
const IMAGE_INTERPOLATION: Option[] = [
  { value: "cubic", text: "Cubic B-spline" },
  { value: "linear", text: "Bilinear" },
];
const PREDICTOR_INTERPOLATION: Option[] = [
  { value: "linear", text: "Bilinear" },
  { value: "cubic", text: "Cubic B-spline" },
];
const PRECISIONS: Option[] = [
  { value: "Float64", text: "Float64" },
  { value: "Float32", text: "Float32 (less memory)" },
];
export const NEIGHBORHOODS: Option[] = [
  { value: "1", text: "3 × 3" },
  { value: "2", text: "5 × 5" },
  { value: "3", text: "7 × 7" },
];

function PassTable() {
  const app = useApp();
  const call = useCall();
  const passes = useRows("passModel");
  const ensemble = app.mode === "ensemble";
  return (
    <>
      <Buttons>
        <Pages label="Preset" pages={PRESETS} value={app.preset} onPick={(key) => call("hh_fill_preset", key)} />
        {app.preset === "custom" && <span className="muted">custom</span>}
      </Buttons>
      <table className="pass-table">
        <thead>
          <tr>
            <th aria-label="Pass" />
            <th>
              Window <span>px</span>
            </th>
            <th>
              Search <span>px</span>
            </th>
            <th>
              Overlap <span>%</span>
            </th>
            <th>Repeats</th>
            <th aria-label="Remove" />
          </tr>
        </thead>
        <tbody>
          {passes.map((pass) => {
            const set = (field: string) => (value: number) => call("hh_set_pass", pass.number, field, value);
            return (
              <tr key={pass.number}>
                <td>{pass.number}</td>
                <td>
                  <NumberBox label={`Window of pass ${pass.number}`} value={pass.window} min={4} max={2048} step={8} onPick={set("window")} />
                </td>
                <td>
                  <NumberBox label={`Search area of pass ${pass.number}`} value={pass.search} min={4} max={2048} step={8} onPick={set("search")} />
                </td>
                <td>
                  <NumberBox label={`Overlap of pass ${pass.number}`} value={Math.round(pass.overlap)} min={0} max={90} step={5} onPick={set("overlap")} />
                </td>
                <td>
                  <NumberBox label={`Repeats of pass ${pass.number}`} value={pass.iterations} min={1} max={10} disabled={ensemble} tip={ensemble ? "An ensemble runs each pass once. Add a pass to repeat a window size" : undefined} onPick={set("iterations")} />
                </td>
                <td>
                  <button type="button" className="square" title={`Remove pass ${pass.number}`} disabled={passes.length === 1} onClick={() => call("hh_remove_pass", pass.number)}>
                    ✕
                  </button>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <Buttons>
        <Button text="Add pass" onClick={() => call("hh_add_pass")} />
      </Buttons>
      <ErrorText text={app.passesError} />
      <Note text={app.passesSummary} />
    </>
  );
}

function Correlation() {
  const app = useApp();
  const call = useCall();
  const set = (option: string) => (value: string | boolean) => call("hh_set_option", option, value);
  return (
    <Section id="passes.correlation" title="Correlation" collapsed={app.particleMode}>
      <ChoiceRow label="Method" options={CORRELATIONS} value={app.correlation} onPick={set("correlation")} />
      <ChoiceRow label="Subpixel fit" options={SUBPIXEL} value={app.subpixel} onPick={set("subpixel")} />
      <CheckRow label="Zero padding" tip="Removes the circular-correlation bias toward zero displacement, and is slower. With Gaussian weighting, the most accurate setting (about 0.03 px RMS)" checked={app.padding} onToggle={set("padding")} />
      <CheckRow label="Gaussian weighting" tip="Weights each window toward its center (Gaussian apodization), which suppresses edge effects" checked={app.apodization} onToggle={set("apodization")} />
      <ChoiceRow label="Image interpolation" tip="How deforming passes resample the images. Bilinear is faster, but it smooths particle images and adds a subpixel bias" options={IMAGE_INTERPOLATION} value={app.imageInterpolation} onPick={set("image_interpolation")} />
      <ChoiceRow
        label="Predictor interpolation"
        tip="How the previous pass's vectors are interpolated to deform the images. Cubic follows strongly curved flow more closely"
        options={PREDICTOR_INTERPOLATION}
        value={app.predictorInterpolation}
        onPick={set("predictor_interpolation")}
      />
      {!app.particleMode && <CheckRow label="Uncertainty on final pass" tip="Per-vector random-error estimate (Wieneke 2015). It needs a converged final pass" checked={app.uncertainty} onToggle={set("uncertainty")} />}
    </Section>
  );
}

function Validation() {
  const app = useApp();
  const call = useCall();
  const set = (option: string) => (value: string | boolean) => call("hh_set_option", option, value);
  return (
    <Section id="passes.validation" title="Validation">
      <CheckRow label="Normalized median test" tip="Flags vectors that differ from their neighbors' median by more than the threshold times the neighbors' median residual" checked={app.uodEnable} onToggle={set("uod_enable")} />
      <TextRow label="Threshold" unit="2 is typical" disabled={!app.uodEnable} value={app.uodThreshold} onCommit={set("uod_threshold")} />
      <ChoiceRow label="Neighborhood" tip="5 × 5 avoids flagging smooth gradients at the field edges" disabled={!app.uodEnable} options={NEIGHBORHOODS} value={String(app.uodNeighborhood)} onPick={(value) => call("hh_set_option", "uod_neighborhood", Number(value))} />
      <TextRow label="Minimum peak ratio" unit="1 = off" tip="Flags vectors whose highest correlation peak is not this many times the second" value={app.minPeakRatio} onCommit={set("min_peak_ratio")} />
      <CheckRow label="Replace flagged vectors" tip="Fill flagged vectors from their valid neighbors. They stay flagged. Intermediate passes always replace them for the predictor" checked={app.replaceOutliers} onToggle={set("replace_outliers")} />
    </Section>
  );
}

function Particles() {
  const app = useApp();
  const call = useCall();
  const set = (option: string) => (value: string | boolean | number) => call("hh_particle_option", option, value);
  return (
    <>
      <Section id="particles.detection" title="Detection">
        <TextRow label="Threshold" unit="intensity, or auto" tip={'"auto" is the median + k × noise of the frame'} value={app.ptvThreshold} onCommit={set("threshold")} />
        <TextRow label="Auto threshold k" unit="× noise" disabled={app.ptvThreshold !== "auto"} value={app.ptvThresholdK} onCommit={set("threshold_k")} />
        <TextRow label="Minimum separation" unit="px" value={app.ptvMinSeparation} onCommit={set("min_separation")} />
        <Row label="Diameter" unit="px">
          <span className="inline fit">
            <EditBox className="short" aria-label="Smallest diameter" value={app.ptvMinDiameter} onCommit={set("min_diameter")} /> to{" "}
            <EditBox className="short" aria-label="Largest diameter" value={app.ptvMaxDiameter} onCommit={set("max_diameter")} />
          </span>
        </Row>
        <StatusNote text={app.ptvDetectStatus} />
      </Section>
      <Section id="particles.matching" title="Matching">
        <TextRow label="Search radius" unit="px" tip="Around each particle's predicted position in frame B" value={app.ptvSearchRadius} onCommit={set("search_radius")} />
        <CheckRow label="PIV predictor" tip="Off: search around each particle's position in frame A, for small displacements" checked={app.ptvPredictor === "piv"} onToggle={(on) => call("hh_particle_option", "predictor", on ? "piv" : "none")} />
        <TextRow label="Intensity weight" unit="0 = distance only" value={app.ptvIntensityWeight} onCommit={set("intensity_weight")} />
        <TextRow label="Diameter weight" value={app.ptvDiameterWeight} onCommit={set("diameter_weight")} />
      </Section>
      <Section id="particles.validation" title="Validation">
        <CheckRow label="Flag outlier matches" tip="Normalized median test against neighboring matches. They are flagged and never replaced" checked={app.ptvUodEnable} onToggle={set("uod_enable")} />
        <TextRow label="Threshold" disabled={!app.ptvUodEnable} value={app.ptvUodThreshold} onCommit={set("uod_threshold")} />
        <TextRow label="Neighbors" disabled={!app.ptvUodEnable} value={app.ptvUodNeighbors} onCommit={set("uod_neighbors")} />
        <TextRow label="Noise floor ε" unit="px" disabled={!app.ptvUodEnable} value={app.ptvUodEpsilon} onCommit={set("uod_epsilon")} />
      </Section>
      {app.mode === "tracking" && (
        <Section id="particles.tracks" title="Tracks">
          <NumberRow label="Shortest track kept" unit="frames" value={app.ptvMinTrackLength} min={2} max={1000} onPick={set("min_track_length")} />
          <NumberRow label="Bridge gaps of up to" unit="missed frames" value={app.ptvMaxGap} min={0} max={100} onPick={set("max_gap")} />
        </Section>
      )}
      <ErrorText text={app.ptvError} />
    </>
  );
}

function gpuTip(installed: boolean, problem: string, packages: string): string {
  if (!installed) return "Install a GPU package (CUDA for NVIDIA, AMDGPU for AMD) in the environment to enable this";
  if (problem !== "") return `These settings need the CPU: ${problem}`;
  return `Tests and runs use ${packages}. Loading it the first time takes a while`;
}

function Computation() {
  const app = useApp();
  const call = useCall();
  return (
    <Section id="passes.computation" title="Computation">
      <ChoiceRow label="Precision" options={PRECISIONS} value={app.precision} onPick={(name) => call("hh_set_precision", name)} />
      {/* particle analysis always runs on the CPU */}
      {!app.particleMode && (
        <CheckRow
          label={app.gpuLoading ? "Run on the GPU (loading)" : "Run on the GPU"}
          tip={gpuTip(app.gpuInstalled, app.gpuProblem, app.gpuPackages)}
          // The box stays enabled while it is checked, so that it can be cleared.
          disabled={!app.gpuInstalled || app.gpuLoading || (!app.gpuOn && app.gpuProblem !== "")}
          checked={app.gpuOn}
          onToggle={(on) => call("hh_use_gpu", on)}
        />
      )}
      {!app.particleMode && <Note text={app.gpuOn && !app.gpuLoading && app.gpuProblem !== "" ? `${app.gpuProblem}: switch the GPU off to test or run` : app.gpuStatus} />}
    </Section>
  );
}

export function PassesPage() {
  const app = useApp();
  const call = useCall();
  const particles = app.particleMode;
  return (
    <>
      <h2>{particles ? "Particles" : "Passes"}</h2>
      <ChoiceRow label="Analysis" options={app.modality === "stereo" ? STEREO_MODES : PLANAR_MODES} value={app.mode} onPick={(mode) => call("hh_set_mode", mode)} />
      {app.mode === "ensemble" && <Note text="Sums each window's correlation over all pairs and finds one peak: for steady flow whose single pairs are too noisy. Each pass runs once." />}
      {app.mode === "tracking" && <Note text="Tracking follows every frame in the listed order (a time-resolved recording). The pairing sets only the representative pair." />}
      {particles && <Particles />}
      {particles && app.ptvPredictor !== "piv" ? null : (
        <>
          <Section id="passes.schedule" title={particles ? "PIV predictor passes" : "Pass schedule"}>
            {!particles && <Note text="Start from a preset, then adjust. Each pass refines the previous one, and the first window should be at least four times the largest displacement." />}
            <PassTable />
          </Section>
          <Correlation />
        </>
      )}
      {!particles && <Validation />}
      {!particles && (
        <Section id="passes.probe" title="Correlation probe" collapsed>
          <Note text="Click the image to correlate one final-pass window of the processed pair there. Right-click removes the probe." />
          <Buttons>
            <ToolButton tool="pass_probe" text="Probe on the image" disabled={!app.hasFrameSize} />
            <Button text="Remove probe" disabled={app.probeSummary === ""} onClick={() => call("hh_clear_probe")} />
          </Buttons>
          {app.probeSummary !== "" && <p className="output-lines">{app.probeSummary}</p>}
        </Section>
      )}
      <Computation />
    </>
  );
}
