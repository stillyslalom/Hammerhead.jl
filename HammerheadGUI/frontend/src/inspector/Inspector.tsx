import { useProperty } from "../session/session";
import { CalibrationPage } from "./CalibrationPage";
import { EditedFieldScope } from "./controls";
import { ImagesPage } from "./ImagesPage";
import { PassesPage } from "./PassesPage";
import { PreparePage } from "./PreparePage";
import { ResultsPage } from "./ResultsPage";
import { RunPage } from "./RunPage";

const PAGES: Record<string, () => React.JSX.Element> = {
  images: ImagesPage,
  calibration: CalibrationPage,
  prepare: PreparePage,
  passes: PassesPage,
  run: RunPage,
  results: ResultsPage,
};

/** The settings of the part of the session that is selected in the outline. */
export function Inspector() {
  const step = useProperty("step");
  const Page = PAGES[step] ?? ImagesPage;
  return (
    <EditedFieldScope page={step}>
      <div className="inspector">
        <Page />
      </div>
    </EditedFieldScope>
  );
}
