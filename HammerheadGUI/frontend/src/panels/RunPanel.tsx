import { Note } from "../inspector/controls";
import { useApp } from "../session/session";

/** The progress and the outcome of the run. */
export function RunPanel() {
  const app = useApp();
  if (!app.runRunning && app.runDone === 0 && app.runStatus === "") {
    return (
      <div className="inspector output">
        <Note text="Nothing has run in this session." />
      </div>
    );
  }
  return (
    <div className="inspector output">
      <progress max={Math.max(1, app.runTotal)} value={app.runDone} aria-label="Run" />
      <p className="output-lines">{app.runRunning ? [app.runProgress, app.runEta].filter((x) => x !== "").join(", ") : app.runStatus}</p>
      <Note text={app.resultsFile === "" ? "" : `Results file: ${app.resultsFile}`} />
    </div>
  );
}
