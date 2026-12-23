import { Button, Buttons, Note, StatusNote } from "../inspector/controls";
import { useApp } from "../session/session";
import { testText, useTest } from "../shell/TopBar";

/** The outcome of the last pair test. */
export function TestPanel() {
  const app = useApp();
  const test = useTest();
  return (
    <div className="inspector output">
      <Buttons>
        <Button text={testText(app.mode, app.pairIndex)} primary disabled={app.testRunning || app.analysisProblem !== ""} onClick={test} />
        {app.testHeading !== "" && <strong className={app.testStale ? "warning-text" : undefined}>{app.testStale ? `${app.testHeading}, out of date: test again` : app.testHeading}</strong>}
      </Buttons>
      {!app.testRunning && <Note text={app.analysisProblem} tone="warning" />}
      <StatusNote text={app.testStatus} />
      {app.testLines !== "" && <p className="output-lines">{app.testLines}</p>}
      {app.testHeading === "" && app.testStatus === "" && <Note text="A test runs the current settings on the representative pair and draws its vectors in the image viewer." />}
    </div>
  );
}
