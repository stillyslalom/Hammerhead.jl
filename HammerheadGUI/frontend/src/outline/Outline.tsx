import { useApp, useCall, useRows } from "../session/session";
import { usePickPanes } from "../shell/panes";
import logo from "../assets/hammerhead.svg";

/** What the outline's colored dots mean, for the tooltips and for screen readers. */
const STATUS_TEXT: Record<string, string> = { ok: "ready", attention: "needs attention", busy: "running", todo: "not started" };

/** The parts of the session in their usual order. Selecting one opens its settings and leaves the viewers unchanged. */
export function Outline() {
  const steps = useRows("stepModel");
  const app = useApp();
  const call = useCall();
  const { showInspector } = usePickPanes();
  return (
    <div className="outline">
      <ol>
        {steps.map((step) => (
          <li key={step.key}>
            <button
              type="button"
              className={step.key === app.step ? "outline-row current" : "outline-row"}
              aria-current={step.key === app.step ? "step" : undefined}
              title={`${step.label}: ${STATUS_TEXT[step.status] ?? step.status}`}
              onClick={() => {
                call("hh_set_step", step.key);
                showInspector();
              }}
            >
              <span className={`status-dot ${step.status}`} aria-label={STATUS_TEXT[step.status]} />
              <span className="outline-text">
                <span className="outline-label">{step.label}</span>
                <span className="outline-summary">{step.summary}</span>
              </span>
            </button>
          </li>
        ))}
      </ol>
      <div className="outline-foot">
        <img src={logo} alt="" /> Hammerhead
      </div>
    </div>
  );
}
