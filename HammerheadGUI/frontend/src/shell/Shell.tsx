import {
  DockviewDefaultTab,
  DockviewReact,
  themeLight,
  type DockviewApi,
  type DockviewReadyEvent,
  type IDockviewHeaderActionsProps,
  type IDockviewPanelHeaderProps,
} from "dockview-react";
import "dockview-react/dist/styles/dockview.css";
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { useHost } from "../host";
import { Inspector } from "../inspector/Inspector";
import { Outline } from "../outline/Outline";
import { MessagesPanel } from "../panels/Messages";
import { RunPanel } from "../panels/RunPanel";
import { TestPanel } from "../panels/TestPanel";
import { useSession } from "../session/session";
import { ImagePane } from "../viewer/ImagePane";
import { ProfilePane } from "../viewer/ProfilePane";
import { ResultsPane } from "../viewer/ResultsPane";
import { PANES, buildDefaultLayout, clearLayout, editingText, paneShortcut, placeHeader, recordingKey, restoreLayout, togglePane, type Pane } from "./layout";

const scrolled = (page: ReactNode) => <div className="pane-scroll">{page}</div>;
const COMPONENTS = {
  image: () => <ImagePane />,
  results: () => <ResultsPane />,
  outline: () => scrolled(<Outline />),
  inspector: () => scrolled(<Inspector />),
  test: () => scrolled(<TestPanel />),
  run: () => scrolled(<RunPanel />),
  profile: () => <ProfilePane />,
  messages: () => scrolled(<MessagesPanel />),
};

function Tab(props: IDockviewPanelHeaderProps) {
  return <DockviewDefaultTab {...props} hideClose />;
}

const PANE_KEYS: Record<Pane, string> = { left: "Ctrl+B", right: "Ctrl+I", bottom: "Ctrl+J" };
// The chevron points the way the pane moves: toward its edge to collapse, away to open.
const CHEVRON_TURN: Record<Pane, number> = { left: 0, right: 180, bottom: 270 };

// The button that collapses an edge pane to its strip or expands it.
function PaneActions({ api, location }: IDockviewHeaderActionsProps) {
  const [collapsed, setCollapsed] = useState(api.isCollapsed());
  useEffect(() => {
    setCollapsed(api.isCollapsed());
    const listener = api.onDidCollapsedChange((event) => setCollapsed(event.isCollapsed));
    return () => listener.dispose();
  }, [api]);
  if (location?.type !== "edge" || location.position === "top") return null;
  const pane = location.position;
  return (
    <button className="pane-toggle" title={`${collapsed ? "Expand" : "Collapse"} the ${pane} pane (${PANE_KEYS[pane]})`} onClick={() => (collapsed ? api.expand() : api.collapse())}>
      <svg viewBox="0 0 12 12" width="12" height="12" style={{ transform: `rotate(${CHEVRON_TURN[pane] + (collapsed ? 180 : 0)}deg)` }} aria-hidden="true">
        <path d="M7.5 2.5 4 6l3.5 3.5" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    </button>
  );
}

/** The window's panes. The layout is restored from the host's store and saved to it after each change. */
export function Shell({ onDock, resets }: { onDock: (api: DockviewApi) => void; resets: number }) {
  const session = useSession();
  const store = useHost().layout;
  const dock = useRef<DockviewApi | null>(null);
  // Panels opened while the layout is restored are not announced to screen readers.
  const quiet = useRef(true);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);

  const save = useCallback(() => {
    clearTimeout(timer.current);
    timer.current = setTimeout(() => dock.current !== null && store.save(JSON.stringify(dock.current.toJSON())), 300);
  }, [store]);
  // A layout reset creates new edge groups, which need new listeners.
  const watchPanes = useCallback(
    (api: DockviewApi) => {
      for (const pane of PANES) {
        placeHeader(api, pane);
        api.getEdgeGroup(pane)?.onDidCollapsedChange(() => {
          placeHeader(api, pane);
          save();
        });
      }
    },
    [save],
  );
  const onReady = ({ api }: DockviewReadyEvent) => {
    dock.current = api;
    setTimeout(() => (quiet.current = false), 0);
    if (!restoreLayout(api, store.load())) buildDefaultLayout(api);
    watchPanes(api);
    api.onDidLayoutChange(save);
    // The pair bar and the frame switch act on the viewer that was used last.
    const follow = (id: string | undefined) => {
      if ((id === "image" || id === "results") && session.store.getState().properties.viewerPane !== id) session.call("hh_set_viewer", "pane", id);
    };
    api.onDidActivePanelChange((event) => follow(event.panel?.id));
    follow(["image", "results"].find((id) => api.getPanel(id)?.api.isVisible));
    onDock(api);
  };
  useEffect(() => {
    if (resets === 0 || dock.current === null) return;
    clearLayout(dock.current);
    buildDefaultLayout(dock.current);
    watchPanes(dock.current);
    save();
  }, [resets, save, watchPanes]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || dock.current === null) return;
      const pane = paneShortcut(event);
      if (pane !== null) {
        event.preventDefault();
        return togglePane(dock.current, pane);
      }
      const step = editingText(event.target) ? null : recordingKey(event);
      if (step === null) return;
      event.preventDefault();
      if ("pair" in step) session.call("hh_step_pair", step.pair);
      else session.call("hh_show_frame", step.frame);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [session]);

  return (
    <DockviewReact
      className="shell"
      theme={themeLight}
      components={COMPONENTS}
      defaultTabComponent={Tab}
      rightHeaderActionsComponent={PaneActions}
      disableTabsOverflowList
      onReady={onReady}
      getAnnouncement={() => (quiet.current ? null : undefined)}
    />
  );
}
