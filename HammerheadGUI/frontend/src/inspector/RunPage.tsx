import { useApp, useCall } from "../session/session";
import { SAVE_RESULTS, useChooseFile } from "../shell/files";
import { runText, useRun } from "../shell/TopBar";
import { Button, Buttons, Heading, Note, Section, TextRow } from "./controls";

export function RunPage() {
  const app = useApp();
  const call = useCall();
  const choose = useChooseFile();
  const run = useRun();
  return (
    <>
      <Heading title="Run" help="run.run" />
      <Section id="run.output" title="Output file" help="run.output">
        <TextRow label="File" value={app.outputPath} placeholder="In memory only" disabled={app.runRunning} onCommit={(text) => call("hh_set_output", text)} />
        <Buttons>
          <Button text="Browse…" disabled={app.runRunning} onClick={() => choose({ ...SAVE_RESULTS, title: "Results file" }, ([path]) => call("hh_set_output", path))} />
          <Button text="Clear" tip="Keep results in memory" disabled={app.runRunning || app.outputPath === ""} onClick={() => call("hh_set_output", "")} />
        </Buttons>
      </Section>
      <Section id="run.start" title="Recording">
        <Buttons>
          <Button text={runText(app.mode, app.recordingPairs, app.frameCount)} primary disabled={app.runRunning || app.analysisProblem !== ""} onClick={run} />
          <Button text="Cancel" disabled={!app.runRunning} onClick={() => call("hh_cancel_run")} />
        </Buttons>
        <Note tone="warning" text={app.runRunning ? "" : app.analysisProblem} />
        <Note text={app.runRunning ? app.runProgress : app.runStatus} />
        {app.resultsInMemory && (
          <>
            <Note text="Results not saved to a file" />
            <Buttons>
              <Button
                text={app.outputPath !== "" ? "Save to output file" : "Save results…"}
                onClick={() => (app.outputPath !== "" ? call("hh_save_run_results", "") : choose(SAVE_RESULTS, ([path]) => call("hh_save_run_results", path)))}
              />
            </Buttons>
          </>
        )}
      </Section>
    </>
  );
}
