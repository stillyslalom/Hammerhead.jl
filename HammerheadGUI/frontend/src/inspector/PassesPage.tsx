import { useApp, useCall, useRows } from "../session/session";
import { Button, Buttons, CheckRow, ChoiceRow, ErrorText, Heading, Note, NumberBox, NumberRow, Pages, Row, Section, StatusNote, TextRow, type Option } from "./controls";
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
                  <NumberBox label={`Repeats of pass ${pass.number}`} value={pass.iterations} min={1} max={10} disabled={ensemble} tip={ensemble ? "An ensemble runs each pass once" : undefined} onPick={set("iterations")} />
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
    <Section id="passes.correlation" title="Correlation" help="passes.correlation" collapsed={app.particleMode}>
      <ChoiceRow label="Method" options={CORRELATIONS} value={app.correlation} onPick={set("correlation")} />
      <ChoiceRow label="Subpixel fit" options={SUBPIXEL} value={app.subpixel} onPick={set("subpixel")} />
      <CheckRow label="Zero padding" tip="More accurate and slower" checked={app.padding} onToggle={set("padding")} />
      <CheckRow label="Gaussian weighting" tip="Weights each window toward its center" checked={app.apodization} onToggle={set("apodization")} />
      <ChoiceRow label="Image interpolation" tip="Bilinear is faster and less accurate" options={IMAGE_INTERPOLATION} value={app.imageInterpolation} onPick={set("image_interpolation")} />
      <ChoiceRow
        label="Predictor interpolation"
        tip="Cubic suits strongly curved flow"
        options={PREDICTOR_INTERPOLATION}
        value={app.predictorInterpolation}
        onPick={set("predictor_interpolation")}
      />
      {!app.particleMode && <CheckRow label="Uncertainty on final pass" tip="Random error of each vector" checked={app.uncertainty} onToggle={set("uncertainty")} />}
    </Section>
  );
}

function Validation() {
  const app = useApp();
  const call = useCall();
  const set = (option: string) => (value: string | boolean) => call("hh_set_option", option, value);
  return (
    <Section id="passes.validation" title="Validation" help="passes.validation">
      <CheckRow label="Normalized median test" tip="Flags vectors that differ from their neighbors" checked={app.uodEnable} onToggle={set("uod_enable")} />
      <TextRow label="Threshold" tip="Typically 2" disabled={!app.uodEnable} value={app.uodThreshold} onCommit={set("uod_threshold")} />
      <ChoiceRow label="Neighborhood" tip="5 × 5 suits most fields" disabled={!app.uodEnable} options={NEIGHBORHOODS} value={String(app.uodNeighborhood)} onPick={(value) => call("hh_set_option", "uod_neighborhood", Number(value))} />
      <TextRow label="Minimum peak ratio" tip={"Highest correlation peak over the second highest\n1 turns the test off"} value={app.minPeakRatio} onCommit={set("min_peak_ratio")} />
      <CheckRow label="Replace flagged vectors" tip="Fill flagged vectors from valid neighbors" checked={app.replaceOutliers} onToggle={set("replace_outliers")} />
    </Section>
  );
}

function Particles() {
  const app = useApp();
  const call = useCall();
  const set = (option: string) => (value: string | boolean | number) => call("hh_particle_option", option, value);
  return (
    <>
      <Section id="particles.detection" title="Detection" help="particles.detection">
        <TextRow label="Threshold" tip={'Intensity, or "auto" for median + k × noise'} value={app.ptvThreshold} onCommit={set("threshold")} />
        <TextRow label="Auto threshold k" disabled={app.ptvThreshold !== "auto"} value={app.ptvThresholdK} onCommit={set("threshold_k")} />
        <TextRow label="Minimum separation" unit="px" value={app.ptvMinSeparation} onCommit={set("min_separation")} />
        <Row label="Diameter" unit="px">
          <span className="inline fit">
            <EditBox className="short" aria-label="Smallest diameter" value={app.ptvMinDiameter} onCommit={set("min_diameter")} /> to{" "}
            <EditBox className="short" aria-label="Largest diameter" value={app.ptvMaxDiameter} onCommit={set("max_diameter")} />
          </span>
        </Row>
        <StatusNote text={app.ptvDetectStatus} />
      </Section>
      <Section id="particles.matching" title="Matching" help="particles.matching">
        <TextRow label="Search radius" unit="px" tip="Around the predicted position in frame B" value={app.ptvSearchRadius} onCommit={set("search_radius")} />
        <CheckRow label="PIV predictor" tip="Predict each particle's position by PIV" checked={app.ptvPredictor === "piv"} onToggle={(on) => call("hh_particle_option", "predictor", on ? "piv" : "none")} />
        <TextRow label="Intensity weight" tip="0 ignores the intensity" value={app.ptvIntensityWeight} onCommit={set("intensity_weight")} />
        <TextRow label="Diameter weight" value={app.ptvDiameterWeight} onCommit={set("diameter_weight")} />
      </Section>
      <Section id="particles.validation" title="Validation" help="particles.validation">
        <CheckRow label="Flag outlier matches" tip="Normalized median test" checked={app.ptvUodEnable} onToggle={set("uod_enable")} />
        <TextRow label="Threshold" disabled={!app.ptvUodEnable} value={app.ptvUodThreshold} onCommit={set("uod_threshold")} />
        <TextRow label="Neighbors" disabled={!app.ptvUodEnable} value={app.ptvUodNeighbors} onCommit={set("uod_neighbors")} />
        <TextRow label="Noise floor ε" unit="px" disabled={!app.ptvUodEnable} value={app.ptvUodEpsilon} onCommit={set("uod_epsilon")} />
      </Section>
      {app.mode === "tracking" && (
        <Section id="particles.tracks" title="Tracks" help="particles.tracks">
          <NumberRow label="Shortest track kept" unit="frames" value={app.ptvMinTrackLength} min={2} max={1000} onPick={set("min_track_length")} />
          <NumberRow label="Bridge gaps of up to" unit="missed frames" value={app.ptvMaxGap} min={0} max={100} onPick={set("max_gap")} />
        </Section>
      )}
      <ErrorText text={app.ptvError} />
    </>
  );
}

function gpuTip(installed: boolean, problem: string, packages: string): string {
  if (!installed) return "Needs the CUDA or AMDGPU package";
  if (problem !== "") return `Needs the CPU: ${problem}`;
  return `Uses ${packages}`;
}

function Computation() {
  const app = useApp();
  const call = useCall();
  return (
    <Section id="passes.computation" title="Computation" help="passes.computation">
      <ChoiceRow label="Precision" options={PRECISIONS} value={app.precision} onPick={(name) => call("hh_set_precision", name)} />
      {/* particle analysis always runs on the CPU */}
      {!app.particleMode && (
        <CheckRow
          label={app.gpuLoading ? "Run on GPU (loading)" : "Run on GPU"}
          tip={gpuTip(app.gpuInstalled, app.gpuProblem, app.gpuPackages)}
          // The box stays enabled while it is checked, so that it can be cleared.
          disabled={!app.gpuInstalled || app.gpuLoading || (!app.gpuOn && app.gpuProblem !== "")}
          checked={app.gpuOn}
          onToggle={(on) => call("hh_use_gpu", on)}
        />
      )}
      {!app.particleMode && <Note text={app.gpuOn && !app.gpuLoading && app.gpuProblem !== "" ? `Not supported on the GPU: ${app.gpuProblem}` : app.gpuStatus} />}
    </Section>
  );
}

export function PassesPage() {
  const app = useApp();
  const call = useCall();
  const particles = app.particleMode;
  return (
    <>
      <Heading title={particles ? "Particles" : "Passes"} />
      <ChoiceRow label="Analysis" help="passes.analysis" options={app.modality === "stereo" ? STEREO_MODES : PLANAR_MODES} value={app.mode} onPick={(mode) => call("hh_set_mode", mode)} />
      {particles && <Particles />}
      {particles && app.ptvPredictor !== "piv" ? null : (
        <>
          <Section id="passes.schedule" title={particles ? "PIV predictor passes" : "Pass schedule"} help="passes.schedule">
            <PassTable />
          </Section>
          <Correlation />
        </>
      )}
      {!particles && <Validation />}
      {!particles && (
        <Section id="passes.probe" title="Final-pass probe" help="passes.probe" collapsed>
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
