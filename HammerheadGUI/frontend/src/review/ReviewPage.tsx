// The page of a review that a script opened (`browser_review`): one viewer, and beside it
// what is known about the fit, the self-calibration, or the result in the viewer.

import { useEffect, type ReactNode } from "react";
import { EditedFieldScope, ChoiceRow, ErrorText, Note, Pages, Section } from "../inspector/controls";
import { MODELS } from "../inspector/CalibrationPage";
import { ResultSettings } from "../inspector/ResultsPage";
import { useApp, useCall, useRows, useSession } from "../session/session";
import { editingText, recordingKey } from "../shell/layout";
import { Scrubber } from "../shell/Scrubber";
import { ImagePane } from "../viewer/ImagePane";
import { ReadingPane } from "../viewer/ProfilePane";
import { ResultsPane } from "../viewer/ResultsPane";

/** One camera's plates with their fit errors, the camera model, and the fit's summary. */
function CalibrationSettings() {
  const app = useApp();
  const call = useCall();
  const plates = useRows(app.camera === 2 ? "plates2Model" : "plates1Model");
  return (
    <>
      <h2>Calibration review</h2>
      {app.calPlates2 > 0 && <Pages label="Camera" pages={[1, 2].map((k) => ({ key: String(k), text: `Camera ${k}` }))} value={String(app.camera)} onPick={(key) => call("hh_set_camera", Number(key))} />}
      <ChoiceRow label="Camera model" options={MODELS} value={app.reviewModel} onPick={(model) => call("hh_review_model", model)} />
      <Section id="review.plates" title="Plates">
        <table className="plate-table review-plates">
          <thead>
            <tr>
              <th>z ({app.calLengthUnit})</th>
              <th>Dots and reprojection error</th>
            </tr>
          </thead>
          <tbody>
            {plates.map((plate) => (
              <tr key={plate.number} className={plate.number === app.calPlane ? "selected" : undefined}>
                <td>
                  <button type="button" className="link" title="Show this plate (← and → step through the plates)" aria-current={plate.number === app.calPlane} onClick={() => call("hh_select_plate", app.camera, plate.number)}>
                    {plate.z}
                  </button>
                </td>
                <td>{plate.info}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <Note text="All plates share the color scale and the magnification of the residual arrows. An arrow runs from the detected dot to where the camera model puts it." />
      </Section>
      <Section id="review.fit" title="Fit">
        <p className="output-lines">{app.reviewSummary}</p>
      </Section>
    </>
  );
}

function ReportSettings() {
  const app = useApp();
  return (
    <>
      <h2>Self-calibration review</h2>
      <p className="output-lines">{app.reviewSummary}</p>
      {app.hasResults && <Note text="Arrows run from camera 1 to camera 2, with one scale for every pass, so a smaller disparity has shorter arrows." />}
      <ResultSettings />
    </>
  );
}

const SETTINGS: Record<string, () => React.JSX.Element> = {
  calibration: CalibrationSettings,
  selfcal: ReportSettings,
  results: () => (
    <>
      <h2>Results</h2>
      <ResultSettings />
    </>
  ),
};

export function ReviewPage({ banner }: { banner: ReactNode }) {
  const app = useApp();
  const session = useSession();
  const plates = app.review === "calibration";
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const step = event.defaultPrevented || editingText(event.target) ? null : recordingKey(event);
      if (step === null || !("pair" in step)) return;
      event.preventDefault();
      const { camera, calPlane, calPlates1, calPlates2 } = session.store.getState().properties;
      if (!plates) return session.call("hh_step_pair", step.pair);
      const next = (calPlane ?? 1) + step.pair;
      if (next >= 1 && next <= ((camera === 2 ? calPlates2 : calPlates1) ?? 0)) session.call("hh_select_plate", camera ?? 1, next);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [plates, session]);
  const Settings = SETTINGS[app.review] ?? SETTINGS.results;
  return (
    <div className="workspace">
      {banner}
      <main className="dock review-body">
        <div className="review-viewer">
          {plates ? <ImagePane /> : <ResultsPane />}
          {app.resultTool === "profile" && !plates && (
            <div className="review-chart">
              <ReadingPane />
            </div>
          )}
        </div>
        <aside className="pane-scroll review-settings">
          <EditedFieldScope page={app.review}>
            <div className="inspector">
              <Settings />
              <ErrorText text={app.status} />
            </div>
          </EditedFieldScope>
        </aside>
      </main>
      {!plates && app.pairCount > 1 && <Scrubber />}
    </div>
  );
}
