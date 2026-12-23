import { useApp, useCall } from "../session/session";
import { OPEN_SETTINGS, openFrames, useChooseFile } from "../shell/files";
import { Button, Buttons, ChoiceRow, ErrorText, Heading, Pages, Section } from "./controls";
import { PatternRows } from "./PatternRows";

const RECORDINGS = [
  { key: "planar", text: "One camera (planar)" },
  { key: "stereo", text: "Two cameras (stereo)" },
];
const PAIRINGS = [
  { value: "paired", text: "Paired: 1–2, 3–4, 5–6 …" },
  { value: "chained", text: "Chained: 1–2, 2–3, 3–4 …" },
];

function PlanarFrames() {
  const app = useApp();
  const call = useCall();
  const choose = useChooseFile();
  return (
    <Section id="images.frames" title="Frames">
      <Buttons>
        <Button text="Add frames…" primary={app.recordingPairs === 0} onClick={() => choose(openFrames("Add frames"), (paths) => call("hh_add_files", paths.join("\n")))} />
        <Button text="Clear" disabled={app.framesSummary === "no frames"} onClick={() => call("hh_clear_files")} />
        <span className="muted">{app.framesSummary}</span>
      </Buttons>
      <PatternRows camera={0} noun="frames" />
    </Section>
  );
}

function CameraFrames({ camera }: { camera: 1 | 2 }) {
  const app = useApp();
  const call = useCall();
  const choose = useChooseFile();
  const count = app[`camera${camera}Frames`];
  return (
    <Section id={`images.camera${camera}`} title={`Camera ${camera}`}>
      <Buttons>
        <Button text="Add frames…" primary={count === 0} onClick={() => choose(openFrames(`Add camera ${camera} frames`), (paths) => call("hh_add_camera_files", camera, paths.join("\n")))} />
        <Button text="Clear" disabled={count === 0} onClick={() => call("hh_clear_camera_files", camera)} />
        <span className="muted">{app[`camera${camera}Summary`]}</span>
      </Buttons>
      <PatternRows camera={camera} noun="frames" />
      {count > 0 && <ErrorText text={app[`camera${camera}Problem`]} />}
    </Section>
  );
}

export function ImagesPage() {
  const app = useApp();
  const call = useCall();
  const choose = useChooseFile();
  const stereo = app.modality === "stereo";
  return (
    <>
      <Heading title="Images" help="images.frames" />
      <Pages label="Recording" pages={RECORDINGS} value={app.modality} onPick={(key) => key !== app.modality && call("hh_set_modality", key)} />
      {stereo ? (
        <>
          <CameraFrames camera={1} />
          <CameraFrames camera={2} />
        </>
      ) : (
        <PlanarFrames />
      )}
      <Section id="images.pairs" title="Pairs" help="images.pairs">
        <ChoiceRow label="Pairing" options={PAIRINGS} value={app.pairMode} onPick={(mode) => call("hh_set_pair_mode", mode)} />
        {(stereo ? app.camera1Frames + app.camera2Frames : app.frameCount) > 0 && <ErrorText text={app.framesProblem} />}
      </Section>
      <Section id="images.reuse" title="Earlier settings" help="images.reuse">
        <Buttons>
          <Button text="Reuse settings…" tip="From a settings file or a results file" onClick={() => choose(OPEN_SETTINGS, ([path]) => call("hh_open_settings", path))} />
        </Buttons>
      </Section>
    </>
  );
}
