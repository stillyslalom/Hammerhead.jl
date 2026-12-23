import { useApp, useCall } from "../session/session";
import { OPEN_RESULTS, useChooseFile } from "../shell/files";
import { usePickPanes } from "../shell/panes";
import { Button, Buttons, CheckRow, ChoiceRow, ErrorText, Heading, Note, Row, Section, TextRow } from "./controls";
import { EditBox } from "./EditBox";
import { NEIGHBORHOODS } from "./PassesPage";

const COLOR_SCALES = [
  { value: "percentile", text: "Percentile limits" },
  { value: "absolute", text: "Absolute limits" },
];
const FLAGGED = [
  { value: "false", text: "Excluded" },
  { value: "true", text: "Included (replaced values)" },
];

/** How the results viewer draws the shown result, what its tool reads, and the display's validation. */
export function ResultSettings() {
  const app = useApp();
  const call = useCall();
  const revalidate = (key: string) => (value: string | boolean) => call("hh_result_revalidation", key, value);
  if (!app.hasResults) return null;
  return (
    <>
      <Section id="results.display" title="Display" help="results.display">
        <Row label="Field">{app.resultFieldLabel}</Row>
        <ChoiceRow label="Color range" options={COLOR_SCALES} value={app.resultColorScale} onPick={(mode) => call("hh_result_color_scale", mode)} />
        <Row label={app.resultColorScale === "absolute" ? "Limits" : "Percentiles (%)"}>
          <span className="inline">
            <EditBox className="short" aria-label="Lowest color" value={app.resultColorLow} onCommit={(text) => call("hh_result_color_bounds", text, app.resultColorHigh)} /> to{" "}
            <EditBox className="short" aria-label="Highest color" value={app.resultColorHigh} onCommit={(text) => call("hh_result_color_bounds", app.resultColorLow, text)} />
          </span>
        </Row>
        {app.resultHasScale && <CheckRow label="Physical units" checked={app.resultPhysical} onToggle={(on) => call("hh_result_physical", on)} />}
        {app.resultIsPlanar && (
          <ChoiceRow
            label="Flagged vectors"
            tip="In derived fields, profiles, and circulation"
            options={FLAGGED}
            value={String(app.resultIncludeFlagged)}
            onPick={(value) => call("hh_result_include_flagged", value === "true")}
          />
        )}
      </Section>
      <Section id="results.tool" title="Selection" help="results.tools">
        {app.toolSummary === "" && app.selectionText === "" && <Note text="No vector selected" />}
        {app.toolSummary !== "" && <p className="output-lines">{app.toolSummary}</p>}
        {app.selectionText !== "" && <p className="output-lines">{app.selectionText}</p>}
      </Section>
      {app.resultIsPlanar && (
        <Section id="results.validation" title="Validation" help="results.validation" collapsed>
          <CheckRow label="Revalidate results" tip="For the display only" checked={app.resultRevalidate} onToggle={(on) => call("hh_result_revalidate", on)} />
          <CheckRow label="Normalized median test" disabled={!app.resultRevalidate} checked={app.rvUodEnable} onToggle={revalidate("uod_enable")} />
          <TextRow label="Threshold" disabled={!app.resultRevalidate || !app.rvUodEnable} value={app.rvUodThreshold} onCommit={revalidate("uod_threshold")} />
          <ChoiceRow label="Neighborhood" disabled={!app.resultRevalidate || !app.rvUodEnable} options={NEIGHBORHOODS} value={String(app.rvUodNeighborhood)} onPick={(value) => call("hh_result_revalidation", "uod_neighborhood", Number(value))} />
          <TextRow label="Minimum peak ratio" tip="1 turns the test off" disabled={!app.resultRevalidate} value={app.rvMinPeakRatio} onCommit={revalidate("min_peak_ratio")} />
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
      <Heading title="Results" />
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
        {app.hasResults && <Button text="Show results viewer" onClick={() => showPanel("results")} />}
      </Buttons>
      <ResultSettings />
    </>
  );
}
