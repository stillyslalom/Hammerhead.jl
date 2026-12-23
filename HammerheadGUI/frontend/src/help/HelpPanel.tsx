import { useEffect, useRef, useState } from "react";
import { useStore } from "zustand";
import { closeHelp, helpStore, openHelp, pageOf, searchHelp } from "./help";
import { Markdown } from "./markdown";
import { pages } from "./topics";

/**
 * The Help panel, which floats over the window and leaves the controls beside it usable. It
 * shows the topics of one page, or the topics of every page that contain the words of the
 * search. A request for a topic shows the topic's page and scrolls to the topic.
 */
function HelpPanel() {
  const { topic, request } = useStore(helpStore);
  const [page, setPage] = useState(() => pageOf(topic));
  const [marked, setMarked] = useState(topic);
  const [query, setQuery] = useState("");
  const panel = useRef<HTMLElement>(null);
  const topics = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setQuery("");
    setPage(pageOf(topic));
    setMarked(topic);
    panel.current?.focus();
  }, [topic, request]);

  // Scroll to the marked topic once its page is drawn.
  useEffect(() => {
    if (query.trim() !== "") return;
    const entry = marked === "" ? null : topics.current?.querySelector(`[data-topic="${CSS.escape(marked)}"]`);
    if (entry === null || entry === undefined) topics.current?.scrollTo({ top: 0 });
    else entry.scrollIntoView({ block: "start" });
  }, [marked, page, request, query]);

  const searching = query.trim() !== "";
  const shown = searching ? searchHelp(query).map(({ item, page: title }) => ({ item, title: `${title} ▸ ${item.title}` })) : pages[page].items.map((item) => ({ item, title: item.title }));
  return (
    <aside
      className="help"
      aria-label="Help"
      tabIndex={-1}
      ref={panel}
      onKeyDown={(event) => {
        // Keys pressed in the panel do not reach the window's shortcuts, except F1.
        if (event.key === "Escape") closeHelp();
        if (event.key !== "F1") event.stopPropagation();
      }}
    >
      <header>
        <strong>Help</strong>
        <input type="search" placeholder="Search Help" aria-label="Search Help" value={query} onChange={(event) => setQuery(event.target.value)} />
        <button type="button" className="square" title="Close Help (Escape)" onClick={closeHelp}>
          ✕
        </button>
      </header>
      <nav className="help-pages">
        {pages.map((entry, k) => (
          <button
            key={entry.key}
            type="button"
            className={!searching && k === page ? "current" : undefined}
            onClick={() => {
              setQuery("");
              setPage(k);
              setMarked("");
            }}
          >
            {entry.title}
          </button>
        ))}
      </nav>
      <div className="help-topics" ref={topics}>
        {shown.length === 0 && <p className="muted">No topics match the search.</p>}
        {shown.map(({ item, title }) => (
          <section key={item.key} data-topic={item.key} className={!searching && item.key === marked ? "marked" : undefined}>
            <h3>{title}</h3>
            <Markdown text={item.text} />
          </section>
        ))}
      </div>
    </aside>
  );
}

/** The Help panel while it is open. F1 opens it, and closes it again. */
export function Help() {
  const open = useStore(helpStore, (state) => state.open);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "F1") return;
      event.preventDefault();
      if (helpStore.getState().open) closeHelp();
      else openHelp();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  return open ? <HelpPanel /> : null;
}
