import { useApp, useCall } from "../session/session";
import { OPEN_RESULTS, useChooseFile } from "../shell/files";
import { usePickPanes } from "../shell/panes";
import { Button, Buttons, CheckRow, ChoiceRow, ErrorText, Note, Row, Section, TextRow } from "./controls";
import { EditBox } from "./EditBox";
import { NEIGHBORHOODS } from "./PassesPage";

const COLOR_SCALES = [
  { value: "percentile", text: "Percentile limits" },
  { value: "absolute", text: "Absolute limits" },
];
const FLAGGED = [
  { value: "false", text: "Left out of derived fields" },
  { value: "true", text: "Included (replaced values)" },
];

const TOOL_NOTES: Record<string, string> = {
  profile: "Click two points in the results viewer to sample the shown field along a line. Drag a point to move it. A click away from the points starts a new line.",
  circulation: "Click contour vertices in the results viewer, and right-click to close the contour. Drag a vertex to move it. Click one and press Delete to remove it.",
  inspect: "Click a vector in the results viewer to inspect it.",
};

/** How the results viewer draws the shown result, what its tool reads, and the display's validation. */
export function ResultSettings() {
  const app = useApp();
  const call = useCall();
  const revalidate = (key: string) => (value: string | boolean) => call("hh_result_revalidation", key, value);
  if (!app.hasResults) return null;
  return (
    <>
      <Section id="results.display" title="Display">
        <Row label="Field">{app.resultFieldLabel}</Row>
        <ChoiceRow label="Color range" options={COLOR_SCALES} value={app.resultColorScale} onPick={(mode) => call("hh_result_color_scale", mode)} />
        <Row label={app.resultColorScale === "absolute" ? "Limits" : "Percentiles (%)"}>
          <span className="inline">
            <EditBox className="short" aria-label="Lowest color" value={app.resultColorLow} onCommit={(text) => call("hh_result_color_bounds", text, app.resultColorHigh)} /> to{" "}
            <EditBox className="short" aria-label="Highest color" value={app.resultColorHigh} onCommit={(text) => call("hh_result_color_bounds", app.resultColorLow, text)} />
          </span>
        </Row>
        {app.resultHasScale && <CheckRow label="Physical units" tip="Off: positions in px and displacements per frame pair" checked={app.resultPhysical} onToggle={(on) => call("hh_result_physical", on)} />}
        {app.resultIsPlanar && (
          <ChoiceRow
            label="Flagged vectors"
            tip="Whether derived fields, profiles, and circulation use flagged vectors, which hold replacement values when the run replaced them"
            options={FLAGGED}
            value={String(app.resultIncludeFlagged)}
            onPick={(value) => call("hh_result_include_flagged", value === "true")}
          />
        )}
      </Section>
      <Section id="results.tool" title="Selection">
        <Note text={(TOOL_NOTES[app.resultTool] ?? "") + (app.resultToolsAvailable ? "" : " Profile and circulation need a planar PIV result.")} />
        {app.toolSummary !== "" && <p className="output-lines">{app.toolSummary}</p>}
        {app.selectionText !== "" && <p className="output-lines">{app.selectionText}</p>}
      </Section>
      {app.resultIsPlanar && (
        <Section id="results.validation" title="Validation" collapsed>
          <CheckRow label="Revalidate the results" tip="Check the shown vectors again with these settings instead of the run's flags. The results are unchanged" checked={app.resultRevalidate} onToggle={(on) => call("hh_result_revalidate", on)} />
          <CheckRow label="Normalized median test" disabled={!app.resultRevalidate} checked={app.rvUodEnable} onToggle={revalidate("uod_enable")} />
          <TextRow label="Threshold" disabled={!app.resultRevalidate || !app.rvUodEnable} value={app.rvUodThreshold} onCommit={revalidate("uod_threshold")} />
          <ChoiceRow label="Neighborhood" disabled={!app.resultRevalidate || !app.rvUodEnable} options={NEIGHBORHOODS} value={String(app.rvUodNeighborhood)} onPick={(value) => call("hh_result_revalidation", "uod_neighborhood", Number(value))} />
          <TextRow label="Minimum peak ratio" unit="1 = off" disabled={!app.resultRevalidate} value={app.rvMinPeakRatio} onCommit={revalidate("min_peak_ratio")} />
          <CheckRow label="Replace flagged vectors" disabled={!app.resultRevalidate} checked={app.rvReplace} onToggle={revalidate("replace")} />
        </Section>
      )}
      <ErrorText text={app.resultsStatus} />
    </>
  );
}

export function ResultsPage() {
  const app = useApp();
  const call = useCall();
  const choose = useChooseFile();
  const { showPanel } = usePickPanes();
  return (
    <>
      <h2>Results</h2>
      <Note text={app.resultsLabel} />
      <Buttons>
        <Button
          text="Open results…"
          onClick={() =>
            choose(OPEN_RESULTS, ([path]) => {
              call("hh_open_results", path);
              showPanel("results");
            })
          }
        />
        {app.hasResults && <Button text="Show the results viewer" onClick={() => showPanel("results")} />}
      </Buttons>
      <ResultSettings />
    </>
  );
}
