import { useApp, useCall } from "../session/session";
import { SAVE_RESULTS, useChooseFile } from "../shell/files";
import { runText, useRun } from "../shell/TopBar";
import { Button, Buttons, Note, Section, TextRow } from "./controls";

const NOTES: Record<string, string> = {
  ensemble: "Pools the correlations of every pair into one result. Canceling stops after the pair in progress and keeps no result.",
  tracking: "Tracks particles through every frame in order. Canceling stops at the next frame and keeps no result.",
};

export function RunPage() {
  const app = useApp();
  const call = useCall();
  const choose = useChooseFile();
  const run = useRun();
  return (
    <>
      <h2>Run</h2>
      <Note text={NOTES[app.mode] ?? "Processes every pair and writes each result as it finishes. The results viewer shows the latest pair. Canceling keeps the pairs that are finished."} />
      <Section id="run.output" title="Output file">
        <TextRow label="File" value={app.outputPath} placeholder="Keep results in memory only" disabled={app.runRunning} onCommit={(text) => call("hh_set_output", text)} />
        <Buttons>
          <Button text="Browse…" disabled={app.runRunning} onClick={() => choose({ ...SAVE_RESULTS, title: "Results file" }, ([path]) => call("hh_set_output", path))} />
          <Button text="Clear" tip="Keep results in memory only" disabled={app.runRunning || app.outputPath === ""} onClick={() => call("hh_set_output", "")} />
        </Buttons>
        <Note text="The file also holds the settings that produced the results." />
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
            <Note text="The last run's results are in memory only." />
            <Buttons>
              <Button
                text={app.outputPath !== "" ? "Save results to the output file" : "Save results…"}
                tip="Write the results kept in memory, with their settings, without running again"
                onClick={() => (app.outputPath !== "" ? call("hh_save_run_results", "") : choose(SAVE_RESULTS, ([path]) => call("hh_save_run_results", path)))}
              />
            </Buttons>
          </>
        )}
      </Section>
    </>
  );
}
