import { useLayoutEffect, useRef, useState, type PointerEvent } from "react";
import { EMPTY_VALUE } from "../protocol";
import { floats, text } from "../session/layers";
import { useApp, useLayer } from "../session/session";
import { ticks, tickText } from "./view2d";

/** The SVG path of a profile, with a gap wherever a sample holds no measurement. */
export function profilePath(s: ArrayLike<number>, values: ArrayLike<number>, x: (v: number) => number, y: (v: number) => number): string {
  let path = "";
  let open = false;
  for (let k = 0; k < values.length; k++) {
    const held = values[k] < EMPTY_VALUE;
    if (held) path += `${open ? "L" : "M"}${x(s[k]).toFixed(1)} ${y(values[k]).toFixed(1)}`;
    open = held;
  }
  return path;
}

const HINTS: Record<string, string> = {
  inspect: "Click a vector in the results viewer to read its values.",
  circulation: "Click the vertices of a contour in the results viewer, and right-click to close it.",
};

/** What the results viewer's tool reads: a vector's values, a profile, or the circulation. */
export function ReadingPane() {
  const app = useApp();
  if (app.resultTool === "profile") return <ProfileChart />;
  const text = app.resultTool === "circulation" ? app.toolSummary : app.selectionText;
  return (
    <div className="inspector output">
      {text !== "" ? <p className="output-lines">{text}</p> : <p className="note muted">{HINTS[app.resultTool] ?? ""}</p>}
    </div>
  );
}

/** The shown field along the line of the Profile tool. */
function ProfileChart() {
  const layer = useLayer("profile");
  const box = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [at, setAt] = useState<number | null>(null);
  useLayoutEffect(() => {
    const element = box.current;
    if (element === null) return;
    const observer = new ResizeObserver(() => setSize({ width: element.clientWidth, height: element.clientHeight }));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  const s = floats(layer, "s");
  const values = floats(layer, "values");
  const held = Array.from(values).filter((v) => v < EMPTY_VALUE);
  if (held.length === 0) {
    return (
      <div className="chart" ref={box}>
        <p className="note muted">Click two points in the results viewer to plot the shown field along that line.</p>
      </div>
    );
  }
  const plot = { left: 66, top: 10, width: Math.max(size.width - 82, 10), height: Math.max(size.height - 50, 10) };
  let low = Math.min(...held);
  let high = Math.max(...held);
  const pad = 0.05 * (high - low) || Math.abs(high) * 0.05 || 1;
  [low, high] = [low - pad, high + pad];
  const length = s[s.length - 1] || 1;
  const x = (v: number) => plot.left + (v / length) * plot.width;
  const y = (v: number) => plot.top + plot.height * (1 - (v - low) / (high - low));
  const xs = ticks(0, length, Math.max(plot.width / 90, 2));
  const ys = ticks(low, high, Math.max(plot.height / 40, 2));
  const move = (event: PointerEvent<SVGSVGElement>) => {
    const px = event.clientX - event.currentTarget.getBoundingClientRect().left;
    const wanted = ((px - plot.left) / plot.width) * length;
    let best = 0;
    for (let k = 1; k < s.length; k++) if (Math.abs(s[k] - wanted) < Math.abs(s[best] - wanted)) best = k;
    setAt(best);
  };
  const point = at !== null && at < values.length && values[at] < EMPTY_VALUE ? at : null;
  return (
    <div className="chart" ref={box}>
      <svg width={size.width} height={size.height} onPointerMove={move} onPointerLeave={() => setAt(null)} role="img" aria-label={`${text(layer, "ylabel")} along the line`}>
        {ys.values.map((v) => (
          <g key={v}>
            <line className="chart-grid" x1={plot.left} x2={plot.left + plot.width} y1={y(v)} y2={y(v)} />
            <text x={plot.left - 6} y={y(v)} textAnchor="end" dominantBaseline="middle">
              {tickText(v, ys.step)}
            </text>
          </g>
        ))}
        {xs.values.map((v) => (
          <text key={v} x={x(v)} y={plot.top + plot.height + 14} textAnchor="middle">
            {tickText(v, xs.step)}
          </text>
        ))}
        <text x={plot.left + plot.width / 2} y={size.height - 6} textAnchor="middle">
          {text(layer, "xlabel")}
        </text>
        <text transform={`translate(12 ${plot.top + plot.height / 2}) rotate(-90)`} textAnchor="middle">
          {text(layer, "ylabel")}
        </text>
        <path className="chart-line" d={profilePath(s, values, x, y)} />
        {point !== null && (
          <>
            <line className="chart-cursor" x1={x(s[point])} x2={x(s[point])} y1={plot.top} y2={plot.top + plot.height} />
            <circle className="chart-point" cx={x(s[point])} cy={y(values[point])} r={4} />
            <text className="chart-value" x={Math.min(x(s[point]) + 8, plot.left + plot.width)} y={plot.top + 10} textAnchor={x(s[point]) > plot.left + plot.width - 160 ? "end" : "start"}>
              {`${s[point].toPrecision(4)}, ${values[point].toPrecision(4)}`}
            </text>
          </>
        )}
      </svg>
    </div>
  );
}
