// The bar at the top of the window: the File and View menus, and the Test and Run commands,
// which stay in reach whatever settings page is open.

import { useEffect, useRef, useState, type MouseEvent } from "react";
import { useHost } from "../host";
import { openHelp } from "../help/help";
import type { Commands } from "../protocol";
import { useApp, useCall, useSession } from "../session/session";
import { frameRateText, measureFrameRate } from "../viewer/frameRate";
import { planes } from "../viewer/usePlane";
import { OPEN_CALIBRATION, OPEN_RESULTS, OPEN_SETTINGS, SAVE_CALIBRATION, SAVE_RESULTS, SAVE_SETTINGS, openFrames, useChooseFile, type FileRequest } from "./files";
import { editingText } from "./layout";
import { useOverlays, type MenuItem } from "./overlays";
import { usePickPanes } from "./panes";

/** The commands whose only argument is a path or a list of paths. */
type PathCommand = { [K in keyof Commands]: Commands[K] extends [url: infer _] | [urls: infer _] ? K : never }[keyof Commands];

/** The text of the test command for the analysis mode. */
export function testText(mode: string, pair: number): string {
  if (mode === "ensemble") return "Test ensemble";
  return mode === "tracking" ? `Test tracking from pair ${pair}` : `Test pair ${pair}`;
}

const TEST_TIPS: Record<string, string> = {
  ensemble: "Test the settings on an ensemble of the first pairs",
  tracking: "Test the settings on a few frames",
};

export function runText(mode: string, pairs: number, frames: number): string {
  const noun = pairs === 1 ? "pair" : "pairs";
  if (mode === "ensemble") return `Run ensemble of ${pairs} ${noun}`;
  return mode === "tracking" ? `Track through ${frames} frames` : `Run ${pairs} ${noun}`;
}

/** Start the pair test and show it: its vectors in the image viewer and its numbers in the Pair test panel. */
export function useTest(): () => void {
  const call = useCall();
  const { showPanel } = usePickPanes();
  return () => {
    call("hh_set_viewer", "vectors", "test");
    showPanel("test");
    showPanel("image");
    call("hh_test");
  };
}

/** Start the run and show the results as they finish. */
export function useRun(): () => void {
  const call = useCall();
  const { showPanel } = usePickPanes();
  return () => {
    showPanel("run");
    showPanel("results");
    call("hh_start_run");
  };
}

const MENUS = ["File", "View", "Help"] as const;

function useMenus(resetLayout: () => void): (menu: (typeof MENUS)[number]) => readonly MenuItem[] {
  const session = useSession();
  const host = useHost();
  const choose = useChooseFile();
  const overlays = useOverlays();
  const { showPanel, showInspector } = usePickPanes();
  const measure = () => {
    const { properties } = session.store.getState();
    const pane = properties.viewerPane === "results" ? "results" : "image";
    const plane = planes[pane];
    if (plane === undefined) return;
    void measureFrameRate(plane).then((times) =>
      overlays.confirm({ title: "Frame rate", text: frameRateText(times, `${pane === "image" ? "Image" : "Results"} viewer, ${plane.renderer.contents}`, plane.renderer.device), acceptText: "Close" }),
    );
  };
  const withPath = (request: FileRequest, command: PathCommand) => () => choose(request, (paths) => session.call(command as "hh_open_settings", paths.join("\n")));
  const savePicture = (pane: "image" | "results") => () => void planes[pane]?.picture().then((picture) => host.savePicture(picture, `hammerhead-${pane}.png`));
  return (menu) => {
    const app = session.store.getState().properties;
    const stereo = app.modality === "stereo";
    if (menu === "File") {
      return [
        ...(stereo ? [] : [{ text: "Add frames…", run: withPath(openFrames("Add frames"), "hh_add_files") }]),
        null,
        { text: "Open settings…", shortcut: "Ctrl+O", run: withPath(OPEN_SETTINGS, "hh_open_settings") },
        { text: "Save settings…", shortcut: "Ctrl+S", run: withPath(SAVE_SETTINGS, "hh_save_settings") },
        null,
        ...(stereo
          ? [
              { text: "Open calibration…", run: withPath(OPEN_CALIBRATION, "hh_open_calibration") },
              { text: "Save calibration…", enabled: app.hasDewarpers, run: withPath(SAVE_CALIBRATION, "hh_save_calibration") },
              null,
            ]
          : []),
        {
          text: "Open results…",
          run: () =>
            choose(OPEN_RESULTS, (paths) => {
              session.call("hh_open_results", paths[0]);
              session.call("hh_set_step", "results");
              showPanel("results");
            }),
        },
        { text: "Save results…", enabled: app.resultsInMemory, run: withPath(SAVE_RESULTS, "hh_save_run_results") },
        null,
        { text: "Save image viewer as PNG…", enabled: (app.frameCount ?? 0) > 0 || (app.camera1Frames ?? 0) > 0, run: savePicture("image") },
        { text: "Save results viewer as PNG…", enabled: app.hasResults, run: savePicture("results") },
      ];
    }
    if (menu === "Help") {
      return [
        { text: "Help", shortcut: "F1", run: () => openHelp() },
        { text: "Keyboard and mouse", run: () => openHelp("start.keys") },
        { text: "Testing and running", run: () => openHelp("start.test") },
      ];
    }
    return [
      { text: "Image", run: () => showPanel("image") },
      { text: "Results", run: () => showPanel("results") },
      { text: "Session", run: () => showPanel("outline") },
      { text: "Settings", run: showInspector },
      { text: "Pair test", run: () => showPanel("test") },
      { text: "Run", run: () => showPanel("run") },
      { text: "Reading", run: () => showPanel("reading") },
      { text: "Messages", run: () => showPanel("messages") },
      null,
      { text: "Show whole picture", shortcut: "F", run: () => session.call("hh_reset_view") },
      { text: "Reset layout", run: resetLayout },
      null,
      { text: "Measure frame rate", run: measure },
    ];
  };
}

export function TopBar({ resetLayout }: { resetLayout: () => void }) {
  const app = useApp();
  const call = useCall();
  const session = useSession();
  const overlays = useOverlays();
  const choose = useChooseFile();
  const menus = useMenus(resetLayout);
  const test = useTest();
  const run = useRun();
  const [active, setActive] = useState<string | null>(null);
  // Whether the menu was open when the pointer went down on its title: that click closes it.
  const wasOpen = useRef(false);
  const open = (menu: (typeof MENUS)[number], title: HTMLElement) => {
    const box = title.getBoundingClientRect();
    overlays.openMenu(box.left, box.bottom, menus(menu), () => setActive((current) => (current === menu ? null : current)));
    setActive(menu);
  };
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (!(event.ctrlKey || event.metaKey) || event.altKey || event.shiftKey || event.defaultPrevented) return;
      const key = event.key.toLowerCase();
      if (key === "o") choose(OPEN_SETTINGS, (paths) => session.call("hh_open_settings", paths[0]));
      else if (key === "s") choose(SAVE_SETTINGS, (paths) => session.call("hh_save_settings", paths[0]));
      else if (key === "enter" && !editingText(event.target)) test();
      else return;
      event.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });
  const problem = app.analysisProblem;
  return (
    <nav className="top-bar">
      <span role="menubar">
        {MENUS.map((menu) => (
          <button
            key={menu}
            type="button"
            role="menuitem"
            aria-haspopup="menu"
            aria-expanded={active === menu}
            className={active === menu ? "menu-title open" : "menu-title"}
            onPointerDown={() => (wasOpen.current = active === menu)}
            onClick={(event: MouseEvent<HTMLButtonElement>) => {
              if (!wasOpen.current) open(menu, event.currentTarget);
              wasOpen.current = false;
            }}
            onPointerEnter={(event) => active !== null && active !== menu && open(menu, event.currentTarget)}
          >
            {menu}
          </button>
        ))}
      </span>
      <span className="top-title">{app.title}</span>
      <button type="button" title={problem || `${TEST_TIPS[app.mode] ?? "Test the settings on the representative pair"} (Ctrl+Enter)`} disabled={app.testRunning || problem !== ""} onClick={test}>
        {app.testRunning && <span className="spinner" aria-hidden="true" />}
        {testText(app.mode, app.testPair)}
      </button>
      {app.runRunning ? (
        <>
          <span className="top-progress" title={app.runProgress}>
            <progress max={Math.max(1, app.runTotal)} value={app.runDone} aria-label="Run" />
            {app.runEta === "" ? app.runProgress : `${app.runProgress}, ${app.runEta}`}
          </span>
          <button type="button" onClick={() => call("hh_cancel_run")}>
            Cancel
          </button>
        </>
      ) : (
        <button type="button" className="primary" title={problem || "Process the whole recording"} disabled={problem !== ""} onClick={run}>
          {runText(app.mode, app.recordingPairs, app.frameCount)}
        </button>
      )}
    </nav>
  );
}
