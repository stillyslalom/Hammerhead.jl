import type { DockviewApi } from "dockview-react";
import { Component, useEffect, useMemo, useState, type ReactNode } from "react";
import { useStore } from "zustand";
import { Help } from "./help/HelpPanel";
import logo from "./assets/hammerhead.svg";
import { browserHost, desktopHost, HostContext, inDesktopWindow, suppressPageMenu, tauriApi, useHost, type Host } from "./host";
import { MessageProvider } from "./panels/Messages";
import { Session, SessionContext, useProperty, useSession } from "./session/session";
import { ReviewPage } from "./review/ReviewPage";
import { showPanel } from "./shell/layout";
import { isErrorStatus } from "./shell/messages";
import { OverlayProvider, useOverlays } from "./shell/overlays";
import { PaneContext, type PanePicker } from "./shell/panes";
import { Scrubber } from "./shell/Scrubber";
import { Shell } from "./shell/Shell";
import { TopBar } from "./shell/TopBar";

/** The start screen, which is shown until the session connects. */
function Splash() {
  return (
    <div className="splash" role="status">
      <img src={logo} alt="" />
      <h1>Hammerhead</h1>
      <p>Starting the session…</p>
    </div>
  );
}

/** Ask before a change of the recording type discards the session's work. */
function useSwitchQuestion(): void {
  const session = useSession();
  const overlays = useOverlays();
  const question = useProperty("switchQuestion") ?? "";
  useEffect(() => {
    if (question === "") return;
    overlays.confirm({
      title: "Change the recording type",
      text: question,
      acceptText: "Discard and switch",
      rejectText: "Cancel",
      accept: () => session.call("hh_confirm_switch"),
      reject: () => session.call("hh_cancel_switch"),
    });
  }, [question, overlays, session]);
}

/** Shows a failure of the page, which would otherwise leave the window blank. The session goes on in the server. */
class ErrorPage extends Component<{ children: ReactNode }, { error: string | null }> {
  state = { error: null as string | null };
  static getDerivedStateFromError(error: unknown) {
    return { error: error instanceof Error ? error.message : String(error) };
  }
  render() {
    if (this.state.error === null) return this.props.children;
    return (
      <div className="notice">
        <p>The page stopped on an error: {this.state.error}.</p>
        <p>The session is not affected.</p>
        <button type="button" className="primary" onClick={() => window.location.reload()}>
          Load the page again
        </button>
      </div>
    );
  }
}

/** The newest status line. A click opens the Messages panel, which lists the earlier ones. */
function StatusBar({ onOpen }: { onOpen: () => void }) {
  const status = useProperty("status") ?? "";
  const waiting = useStore(useSession().store, (s) => s.waiting);
  return (
    <footer className="status">
      {waiting && (
        <span className="status-waiting" role="status">
          <span className="spinner" aria-hidden="true" />
          Working
        </span>
      )}
      <button type="button" className={isErrorStatus(status) ? "status-text error" : "status-text"} title="Show messages" onClick={onOpen}>
        {status}
      </button>
    </footer>
  );
}

function Workspace() {
  const session = useSession();
  const connection = useStore(session.store, (s) => s.connection);
  const reason = useStore(session.store, (s) => s.closedReason);
  const title = useProperty("title");
  const review = useProperty("review");
  const host = useHost();
  const [dock, setDock] = useState<DockviewApi | null>(null);
  const [resets, setResets] = useState(0);
  const panes = useMemo<PanePicker>(() => {
    const show = (id: string) => dock !== null && showPanel(dock, id);
    return { showPanel: show, showInspector: () => show("inspector") };
  }, [dock]);
  useSwitchQuestion();
  useEffect(() => {
    if (title !== undefined) host.setTitle(title);
  }, [title, host]);
  if (connection === "connecting") return <Splash />;
  if (title === undefined) return <p className="notice">The page could not connect to the session server: {reason}.</p>;
  const banner = connection === "closed" && <div className="banner">The session ended{reason === "" ? "." : `: ${reason}.`}</div>;
  if (review !== undefined && review !== "") return <ReviewPage banner={banner} />;
  return (
    <PaneContext.Provider value={panes}>
      <div className="workspace">
        {banner}
        <TopBar resetLayout={() => setResets((n) => n + 1)} />
        <main className="dock">
          {/* A reset builds a new dock: dockview cannot remove its edge panes in place. */}
          <Shell key={resets} onDock={setDock} fresh={resets > 0} />
        </main>
        <Scrubber />
        <StatusBar onOpen={() => panes.showPanel("messages")} />
      </div>
    </PaneContext.Provider>
  );
}

/** The page once its host is known: the session and the workspace, or why there is none. */
function Hosted({ host }: { host: Host }) {
  const [session, setSession] = useState<Session | null>(null);
  const { endpoint } = host;
  useEffect(() => {
    if (endpoint === null) return;
    const opened = new Session(endpoint);
    setSession(opened);
    return () => opened.close();
  }, [endpoint]);
  if (endpoint === null) {
    return (
      <p className="notice">
        This page needs a session server. Start one with <code>hammerhead serve</code>, and open this page with the server's <code>port</code> and <code>token</code> as query parameters.
      </p>
    );
  }
  if (session === null) return <Splash />;
  return (
    <HostContext.Provider value={host}>
      <SessionContext.Provider value={session}>
        <MessageProvider>
          <OverlayProvider>
            <ErrorPage>
              <Workspace />
              <Help />
            </ErrorPage>
          </OverlayProvider>
        </MessageProvider>
      </SessionContext.Provider>
    </HostContext.Provider>
  );
}

/**
 * In a browser the host is known immediately. In the desktop window it is known once the
 * shell's session server listens, which takes a while for a server that starts from a
 * checkout.
 */
export function App() {
  const [start, setStart] = useState<{ host: Host } | { error: string } | null>(() => (inDesktopWindow() ? null : { host: browserHost(window.location.search) }));
  useEffect(() => {
    if (!inDesktopWindow()) return;
    suppressPageMenu();
    tauriApi()
      .then(desktopHost)
      .then(
        (host) => setStart({ host }),
        (error: unknown) => setStart({ error: error instanceof Error ? error.message : String(error) }),
      );
  }, []);
  if (start === null) return <Splash />;
  if ("host" in start) return <Hosted host={start.host} />;
  return (
    <div className="notice">
      <p>The session server did not start.</p>
      <pre>{start.error}</pre>
    </div>
  );
}
