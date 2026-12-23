// The Markdown of the Help entries: paragraphs, bullet and numbered lists, and bold,
// italic, and code spans. The entries use nothing else, so the page needs no Markdown
// library.

import type { ReactNode } from "react";

export interface Span {
  text: string;
  style: "plain" | "bold" | "italic" | "code";
}

export type Block = { kind: "paragraph"; spans: Span[] } | { kind: "bullets" | "numbers"; items: Span[][] };

const SPAN = /(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)/;

/** Split a line into its plain, bold, italic, and code spans. */
export function parseSpans(line: string): Span[] {
  const spans: Span[] = [];
  for (const piece of line.split(SPAN)) {
    if (piece === "") continue;
    if (piece.startsWith("**") && piece.endsWith("**") && piece.length > 4) spans.push({ text: piece.slice(2, -2), style: "bold" });
    else if (piece.startsWith("`") && piece.endsWith("`") && piece.length > 2) spans.push({ text: piece.slice(1, -1), style: "code" });
    else if (piece.startsWith("*") && piece.endsWith("*") && piece.length > 2) spans.push({ text: piece.slice(1, -1), style: "italic" });
    else spans.push({ text: piece, style: "plain" });
  }
  return spans;
}

/** Split a text into paragraphs and lists. A blank line ends a paragraph or a list. */
export function parseMarkdown(text: string): Block[] {
  const blocks: Block[] = [];
  let paragraph: string[] = [];
  const flush = () => {
    if (paragraph.length > 0) blocks.push({ kind: "paragraph", spans: parseSpans(paragraph.join(" ")) });
    paragraph = [];
  };
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    const bullet = /^- (.*)$/.exec(line);
    const number = /^\d+\. (.*)$/.exec(line);
    const item = bullet ?? number;
    if (item === null) {
      if (line === "") flush();
      else paragraph.push(line);
      continue;
    }
    flush();
    const kind = bullet !== null ? "bullets" : "numbers";
    const last = blocks[blocks.length - 1];
    if (last !== undefined && last.kind === kind) last.items.push(parseSpans(item[1]));
    else blocks.push({ kind, items: [parseSpans(item[1])] });
  }
  flush();
  return blocks;
}

function spans(list: Span[]): ReactNode[] {
  return list.map((span, k) =>
    span.style === "bold" ? <strong key={k}>{span.text}</strong> : span.style === "italic" ? <em key={k}>{span.text}</em> : span.style === "code" ? <code key={k}>{span.text}</code> : span.text,
  );
}

export function Markdown({ text }: { text: string }) {
  return (
    <>
      {parseMarkdown(text).map((block, k) => {
        if (block.kind === "paragraph") return <p key={k}>{spans(block.spans)}</p>;
        const items = block.items.map((item, j) => <li key={j}>{spans(item)}</li>);
        return block.kind === "bullets" ? <ul key={k}>{items}</ul> : <ol key={k}>{items}</ol>;
      })}
    </>
  );
}
