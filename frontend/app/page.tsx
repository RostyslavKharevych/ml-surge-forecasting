"use client";

import Link from "next/link";
import { FormEvent, PointerEvent, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import MetricsPanel from "./metrics-panel";
import HistoryMap from "./history-map";
import RiderView from "./rider-view";
import DriverView from "./driver-view";
import DemoNightView from "./demo-night-view";
import EgressZoneMap from "./egress-zone-map";
import SiteFooter from "./site-footer";
import {
  computeEmpiricalZoneProfile,
  computeZoomedYDomain,
  formatCurrency,
  formatMinutesOffsetClock,
  HistoryPayload,
  ScenarioPresetPayload,
  VenueMapConfig,
} from "@/lib/showcase";
import {
  apiGet,
  apiPost,
  clampAttendanceForVenue,
  DemandBucket,
  FALLBACK_SIMULATE_OPTIONS,
  formatClock,
  formatDate,
  formatOffset,
  SimulationResponse,
  SimulateOptions,
  VenueEvent,
  VenueZoneId,
  VENUES,
} from "@/lib/contracts";

type View = "rider" | "driver" | "simulate" | "demo" | "events" | "metrics";
type ExplorerMetric = "demand" | "fare" | "pay";

const VIEW_TO_PARAM: Record<View, string> = {
  rider: "rider",
  driver: "driver",
  simulate: "simulate",
  demo: "demo-night",
  events: "events",
  metrics: "performance",
};

function parseViewParam(raw: string | null): View | null {
  if (!raw) return null;
  const value = raw.toLowerCase();
  if (value === "rider" || value === "driver" || value === "simulate" || value === "events") {
    return value;
  }
  if (value === "demo" || value === "demo-night" || value === "demo_night") {
    return "demo";
  }
  if (value === "performance" || value === "metrics") {
    return "metrics";
  }
  return null;
}

function Icon({ name, size = 18 }: { name: string; size?: number }) {
  const common = { width: size, height: size, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.7, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };
  if (name === "arrow") return <svg {...common}><path d="M5 12h14M13 6l6 6-6 6" /></svg>;
  if (name === "calendar") return <svg {...common}><rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 10h18"/></svg>;
  if (name === "pin") return <svg {...common}><path d="M20 10c0 5-8 11-8 11S4 15 4 10a8 8 0 1 1 16 0Z"/><circle cx="12" cy="10" r="2.5"/></svg>;
  if (name === "spark") return <svg {...common}><path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3Z"/><path d="m19 16 .8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16Z"/></svg>;
  if (name === "cloud") return <svg {...common}><path d="M20 16.5A4.5 4.5 0 0 0 17 8a6 6 0 0 0-11.4 1.8A4 4 0 0 0 6 17h13"/><path d="M8 21v-2m4 2v-2m4 2v-2"/></svg>;
  if (name === "activity") return <svg {...common}><path d="M3 12h4l3-8 4 16 3-8h4"/></svg>;
  if (name === "clock") return <svg {...common}><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>;
  if (name === "chevron") return <svg {...common}><path d="m7 10 5 5 5-5"/></svg>;
  if (name === "menu") return <svg {...common}><path d="M4 7h16M4 12h16M4 17h16"/></svg>;
  if (name === "close") return <svg {...common}><path d="M6 6l12 12M18 6 6 18"/></svg>;
  return <svg {...common}><circle cx="12" cy="12" r="9"/><path d="M12 8v4m0 4h.01"/></svg>;
}

function SectionLabel({ children, right }: { children: React.ReactNode; right?: React.ReactNode }) {
  return <div className="section-label"><span>{children}</span>{right && <span className="section-label-right">{right}</span>}</div>;
}

function MetricCard({ label, value, detail, tone = "default" }: { label: string; value: string; detail: string; tone?: "default" | "lime" }) {
  return <article className={`metric-card ${tone === "lime" ? "metric-lime" : ""}`}><span className="metric-label">{label}</span><strong>{value}</strong><span className="metric-detail">{detail}</span></article>;
}

function DemandChart({
  buckets,
  mode,
  metric = "demand",
}: {
  buckets: DemandBucket[];
  mode: "observed" | "simulated";
  metric?: ExplorerMetric;
}) {
  const [activeIdx, setActiveIdx] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const width = 900;
  const height = 300;
  const left = 54;
  const right = 14;
  const top = 18;
  const bottom = 38;
  const plotW = width - left - right;
  const plotH = height - top - bottom;

  const isCurrency = metric !== "demand";
  const getBase = (bucket: DemandBucket): number | null =>
    metric === "fare"
      ? (bucket.fare_baseline ?? null)
      : metric === "pay"
        ? (bucket.pay_baseline ?? null)
        : bucket.baseline;
  const getPred = (bucket: DemandBucket): number | null =>
    metric === "fare"
      ? (bucket.fare_predicted ?? null)
      : metric === "pay"
        ? (bucket.pay_predicted ?? null)
        : bucket.predicted;
  const getAct = (bucket: DemandBucket): number | null =>
    metric === "fare"
      ? (bucket.fare_actual ?? null)
      : metric === "pay"
        ? (bucket.pay_actual ?? null)
        : (bucket.actual ?? null);

  const values = buckets
    .flatMap((bucket) => [
      getBase(bucket),
      getPred(bucket),
      ...(mode === "observed" ? [getAct(bucket)] : []),
    ])
    .filter((v): v is number => v !== null && v !== undefined && Number.isFinite(v));

  const { yMin, yMax, ticks: gridValues } = computeZoomedYDomain(values, {
    isCurrency,
    intervals: 4,
  });
  const span = Math.max(1e-6, yMax - yMin);

  const x = (index: number) => left + (buckets.length <= 1 ? 0 : (index * plotW) / (buckets.length - 1));
  const y = (value: number) => top + plotH * (1 - (value - yMin) / span);

  const buildPath = (select: (bucket: DemandBucket) => number | null) => {
    const pts: string[] = [];
    buckets.forEach((bucket, index) => {
      const value = select(bucket);
      if (value !== null && Number.isFinite(value)) {
        pts.push(`${pts.length === 0 ? "M" : "L"}${x(index).toFixed(1)},${y(value).toFixed(1)}`);
      }
    });
    return pts.join(" ");
  };

  const actualPath = mode === "observed" ? buildPath(getAct) : "";
  const predPath = buildPath(getPred);
  const basePath = buildPath(getBase);

  const handlePointer = (e: PointerEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    if (!svg || !buckets.length) return;
    const ctm = svg.getScreenCTM();
    let svgX: number;
    if (ctm) {
      const pt = svg.createSVGPoint();
      pt.x = e.clientX;
      pt.y = e.clientY;
      svgX = pt.matrixTransform(ctm.inverse()).x;
    } else {
      const rect = svg.getBoundingClientRect();
      if (rect.width <= 0) return;
      svgX = ((e.clientX - rect.left) / rect.width) * width;
    }
    const clamped = Math.max(left, Math.min(width - right, svgX));
    const idx =
      buckets.length <= 1
        ? 0
        : Math.round(((clamped - left) / plotW) * (buckets.length - 1));
    setActiveIdx(Math.max(0, Math.min(buckets.length - 1, idx)));
  };

  const fmtVal = (v: number | null) => {
    if (v === null || !Number.isFinite(v)) return "—";
    return isCurrency ? formatCurrency(v) : `${Math.round(v)} pickups`;
  };

  const activeBucket = activeIdx !== null ? buckets[activeIdx] ?? null : null;
  const gradSuffix = `${mode}-${metric}`;
  const ariaMetric =
    metric === "fare"
      ? "15-minute passenger fare curve"
      : metric === "pay"
        ? "15-minute driver pay curve"
        : "15-minute pickup demand curve";

  return <div className="chart-wrap">
    <svg
      ref={svgRef}
      className="demand-chart demand-chart-interactive"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={ariaMetric}
      onPointerMove={handlePointer}
      onPointerDown={handlePointer}
      onPointerLeave={() => setActiveIdx(null)}
    >
      <defs>
        <linearGradient id={`actualFill-${gradSuffix}`} x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stopColor="#afe57b" stopOpacity=".28"/><stop offset="100%" stopColor="#afe57b" stopOpacity="0"/></linearGradient>
        <linearGradient id={`predFill-${gradSuffix}`} x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stopColor="#71a8ff" stopOpacity=".18"/><stop offset="100%" stopColor="#71a8ff" stopOpacity="0"/></linearGradient>
      </defs>
      {gridValues.map((value) => <g key={value}><line x1={left} x2={width-right} y1={y(value)} y2={y(value)} className="chart-grid"/><text x={left-10} y={y(value)+4} textAnchor="end" className="chart-axis">{isCurrency ? `$${value}` : value}</text></g>)}
      {actualPath && <path d={`${actualPath} L${x(buckets.length-1)},${height-bottom} L${x(0)},${height-bottom} Z`} fill={`url(#actualFill-${gradSuffix})`}/>}
      {predPath && <path d={`${predPath} L${x(buckets.length-1)},${height-bottom} L${x(0)},${height-bottom} Z`} fill={`url(#predFill-${gradSuffix})`}/>}
      {basePath && <path d={basePath} className="chart-line baseline-line"/>}
      {predPath && <path d={predPath} className="chart-line predicted-line"/>}
      {actualPath && <path d={actualPath} className="chart-line actual-line"/>}
      {buckets.map((bucket, index) => {
        const pv = getPred(bucket);
        const av = mode === "observed" ? getAct(bucket) : null;
        return <g key={`${bucket.mins_since_end}-${index}`}>
          {pv !== null && <circle cx={x(index)} cy={y(pv)} r={activeIdx === index ? 6 : 4.5} className="point-predicted"/>}
          {av !== null && <circle cx={x(index)} cy={y(av)} r={activeIdx === index ? 5.5 : 4} className="point-actual"/>}
          <text x={x(index)} y={height-12} textAnchor="middle" className="chart-axis">{bucket.mins_since_end > 0 ? `+${bucket.mins_since_end}` : bucket.mins_since_end}</text>
        </g>;
      })}
      {activeBucket !== null && activeIdx !== null && (() => {
        const cx = x(activeIdx);
        const bv = getBase(activeBucket);
        const pv = getPred(activeBucket);
        const av = mode === "observed" ? getAct(activeBucket) : null;
        const rows: { color: string; label: string; value: string }[] = [
          ...(mode === "observed" ? [{ color: "#8fbd53", label: "Observed", value: fmtVal(av) }] : []),
          { color: "#6595ed", label: "LightGBM forecast", value: fmtVal(pv) },
          { color: "#aab2aa", label: "Typical baseline", value: fmtVal(bv) },
        ];
        const maxChars = Math.max(
          16,
          ...rows.map((r) => `${r.label}: ${r.value}`.length),
        );
        const tipW = Math.max(224, Math.round(maxChars * 6.6 + 42));
        const tipH = 26 + rows.length * 19;
        const placeLeft = cx + 16 + tipW > width - right;
        const tipX = placeLeft ? Math.max(left + 4, cx - tipW - 14) : cx + 14;
        const tipY = top + 6;
        const offsetText = activeBucket.mins_since_end > 0 ? `+${activeBucket.mins_since_end}m` : `${activeBucket.mins_since_end}m`;

        return (
          <g pointerEvents="none">
            <line
              x1={cx}
              x2={cx}
              y1={top}
              y2={height - bottom}
              stroke="#18221d"
              strokeWidth="1.2"
              strokeDasharray="3 3"
              strokeOpacity="0.55"
            />
            {bv !== null && <circle cx={cx} cy={y(bv)} r="4" fill="#aab2aa" stroke="#fff" strokeWidth="1.6" />}
            <rect
              x={tipX}
              y={tipY}
              width={tipW}
              height={tipH}
              rx="6"
              fill="#18221d"
              fillOpacity="0.95"
            />
            <text
              x={tipX + 12}
              y={tipY + 17}
              fill="#a8b8aa"
              style={{ fontSize: "9.5px", fontFamily: "var(--mono)", letterSpacing: "0.04em" }}
            >
              {`${offsetText} · ${formatClock(activeBucket.time_bin)}`}
            </text>
            {rows.map((row, ri) => (
              <g key={row.label}>
                <circle cx={tipX + 16} cy={tipY + 32 + ri * 19} r="3.5" fill={row.color} />
                <text
                  x={tipX + 26}
                  y={tipY + 35.5 + ri * 19}
                  fill="#eef3ee"
                  style={{ fontSize: "10.5px", fontFamily: "var(--mono)" }}
                >
                  {`${row.label}: ${row.value}`}
                </text>
              </g>
            ))}
          </g>
        );
      })()}
      <text x={width-right} y={height-1} textAnchor="end" className="chart-axis">MINUTES FROM EVENT END</text>
    </svg>
    <div className="chart-legend">
      {mode === "observed" && <span><i className="legend-dot actual-dot"/>Observed</span>}
      <span><i className="legend-dot predicted-dot"/>LightGBM forecast</span>
      <span><i className="legend-dot baseline-dot"/>Typical baseline</span>
    </div>
  </div>;
}

function EmptyCurve({ text }: { text: string }) {
  return <div className="empty-curve"><div className="empty-wave"><span/><span/><span/><span/><span/><span/><span/></div><p>{text}</p></div>;
}

function EventRow({ event, selected, onClick }: { event: VenueEvent; selected: boolean; onClick: () => void }) {
  const venue = VENUES[event.venue_zone_id];
  return <button className={`event-row ${selected ? "event-row-selected" : ""}`} onClick={onClick}>
    <span className={`event-date-tile ${event.venue_zone_id === 181 ? "tile-blue" : "tile-lime"}`}><small>{new Intl.DateTimeFormat("en-US", { month: "short" }).format(new Date(event.event_start)).toUpperCase()}</small><b>{new Intl.DateTimeFormat("en-US", { day: "2-digit" }).format(new Date(event.event_start))}</b></span>
    <span className="event-copy"><strong>{event.event_type.replaceAll("_", " ").replace(/\b\w/g, (character) => character.toUpperCase())}</strong><span><Icon name="pin" size={13}/>{venue.name} <i/> {formatClock(event.event_start)}</span></span>
    <span className="event-row-arrow"><Icon name="arrow" size={16}/></span>
  </button>;
}

function EventDetail({ event, buckets, loading, error }: { event: VenueEvent | null; buckets: DemandBucket[]; loading: boolean; error: string; }) {
  const [explorerMetric, setExplorerMetric] = useState<ExplorerMetric>("demand");
  if (!event) return <div className="detail-empty"><div className="detail-empty-icon"><Icon name="calendar" size={24}/></div><h3>Choose an event to inspect</h3><p>Select an event from the list to load its eight-bucket observed and forecast demand curve.</p></div>;
  const venue = VENUES[event.venue_zone_id];
  const peakPred = buckets.length ? Math.max(...buckets.map((bucket) => bucket.predicted)) : null;
  const peakSurge = buckets.length ? Math.max(...buckets.map((bucket) => bucket.surge_predicted)) : null;
  const peakOffset = buckets.find((bucket) => bucket.surge_predicted === peakSurge)?.mins_since_end;

  const isCurrencyMetric = explorerMetric !== "demand";
  const formatTableVal = (value: number | null | undefined) => {
    if (value == null || !Number.isFinite(value)) return "—";
    return isCurrencyMetric ? formatCurrency(value) : `${Math.round(value)}`;
  };
  const formatTableDelta = (pred: number | null | undefined, base: number | null | undefined) => {
    if (pred == null || base == null || !Number.isFinite(pred) || !Number.isFinite(base)) return "—";
    const diff = pred - base;
    if (isCurrencyMetric) {
      return `${diff >= 0 ? "+" : "-"}${formatCurrency(Math.abs(diff))}`;
    }
    return `${diff >= 0 ? "+" : ""}${Math.round(diff)}`;
  };
  const curveTitle =
    explorerMetric === "fare"
      ? "EGRESS PASSENGER FARE CURVE"
      : explorerMetric === "pay"
        ? "EGRESS DRIVER PAY CURVE"
        : "EGRESS DEMAND CURVE";

  return <>
    <div className="detail-head">
      <div><div className="eyebrow"><span className="eyebrow-dot"/>HELD-OUT EVENT · JUL—DEC 2025</div><h2>{event.event_type.replaceAll("_", " ").replace(/\b\w/g, (character) => character.toUpperCase())}</h2><p><Icon name="pin" size={14}/>{venue.name}<i/> <Icon name="calendar" size={14}/>{formatDate(event.event_start)}</p></div>
      <div className="detail-event-end"><span>EVENT END</span><strong>{formatClock(event.event_end)}</strong><small>{event.end_time_basis?.replaceAll("_", " ") || "Calibrated estimate"}</small></div>
    </div>
    <div className="metrics-grid">
      <MetricCard label="PEAK FORECAST" value={peakPred === null ? "—" : `${Math.round(peakPred)}`} detail="pickups / 15 min" tone="lime"/>
      <MetricCard label="PEAK SURGE" value={peakSurge === null ? "—" : `${peakSurge >= 0 ? "+" : ""}${Math.round(peakSurge)}`} detail={peakOffset === undefined ? "above baseline" : `${formatOffset(peakOffset)} · above baseline`}/>
      <MetricCard label="ATTENDANCE" value={event.attendance == null ? "Not listed" : event.attendance.toLocaleString()} detail="reported event attendance"/>
      <MetricCard label="WEATHER" value={event.temp_f == null ? "—" : `${Math.round(event.temp_f)}°F`} detail={event.precipitation_mm == null ? "conditions unavailable" : `${event.precipitation_mm.toFixed(1)} mm precipitation`}/>
    </div>
    <div className="chart-panel">
      <div className="explorer-chart-head">
        <SectionLabel right={buckets.length ? "8 × 15 MIN BUCKETS" : "WAITING FOR EVENT DATA"}>{curveTitle}</SectionLabel>
        <div className="sim-persona-toggle explorer-metric-toggle" role="group" aria-label="Event Explorer metric">
          <button
            type="button"
            aria-pressed={explorerMetric === "demand"}
            className={explorerMetric === "demand" ? "sim-persona-active" : ""}
            onClick={() => setExplorerMetric("demand")}
          >
            Pickups / 15m
          </button>
          <button
            type="button"
            aria-pressed={explorerMetric === "fare"}
            className={explorerMetric === "fare" ? "sim-persona-active" : ""}
            onClick={() => setExplorerMetric("fare")}
          >
            Passenger Fare ($)
          </button>
          <button
            type="button"
            aria-pressed={explorerMetric === "pay"}
            className={explorerMetric === "pay" ? "sim-persona-active" : ""}
            onClick={() => setExplorerMetric("pay")}
          >
            Driver Pay ($)
          </button>
        </div>
      </div>
      {loading ? <EmptyCurve text="Loading the event curve…"/> : error ? <div className="inline-error">{error}</div> : buckets.length ? <DemandChart buckets={buckets} mode="observed" metric={explorerMetric}/> : <EmptyCurve text="No curve is available for this event."/>}
    </div>
    <HistoryMap key={event.event_id} event={event}/>
    {buckets.length > 0 && <div className="bucket-strip"><SectionLabel right={explorerMetric === "fare" ? "PASSENGER FARE ($)" : explorerMetric === "pay" ? "DRIVER PAY ($)" : "PICKUPS / 15M"}>BUCKET SNAPSHOT</SectionLabel><div className="table-scroll"><table><thead><tr><th>FROM EVENT END</th><th>BASELINE</th><th>OBSERVED</th><th>FORECAST</th><th>SURGE FORECAST</th></tr></thead><tbody>{buckets.map((bucket) => {
      const baseVal = explorerMetric === "fare" ? bucket.fare_baseline : explorerMetric === "pay" ? bucket.pay_baseline : bucket.baseline;
      const obsVal = explorerMetric === "fare" ? bucket.fare_actual : explorerMetric === "pay" ? bucket.pay_actual : bucket.actual;
      const predVal = explorerMetric === "fare" ? bucket.fare_predicted : explorerMetric === "pay" ? bucket.pay_predicted : bucket.predicted;
      const diff = predVal != null && baseVal != null ? predVal - baseVal : null;
      return <tr key={`${bucket.time_bin}-${bucket.mins_since_end}`}><td>{formatOffset(bucket.mins_since_end)}</td><td>{formatTableVal(baseVal)}</td><td>{formatTableVal(obsVal)}</td><td>{formatTableVal(predVal)}</td><td className={diff !== null && diff >= 0 ? "positive" : diff !== null ? "negative" : ""}>{formatTableDelta(predVal, baseVal)}</td></tr>;
    })}</tbody></table></div></div>}
  </>;
}

function friendlyWarning(warning: string) {
  const messages: Record<string, string> = {
    low_data_event_type: "This venue and event type has limited training examples. Treat the curve as exploratory.",
    school_holidays_unknown: "The event is after 2025; school holiday context is unavailable.",
  };
  return messages[warning] ?? warning.replaceAll("_", " ");
}

const DEFAULT_SIM_VENUE: VenueZoneId = 93;
const DEFAULT_SIM_END = "2025-10-11T22:30";
const SAMPLE_SCENARIOS: { label: string; preset: ScenarioPresetPayload }[] = [
  { label: "Citi Field concert · dry July", preset: { venue_zone_id: 93, event_type: "concert", estimated_event_end: "2025-07-26T23:00", attendance: null, rain: false } },
  { label: "Barclays basketball · rainy December", preset: { venue_zone_id: 181, event_type: "basketball", estimated_event_end: "2025-12-20T22:00", attendance: null, rain: true } },
];

function SimMetricChart({
  title,
  ariaLabel,
  buckets,
  getBaseline,
  getPredicted,
  isCurrency = false,
  predColor = "#6595ed",
  predLabel = "LightGBM forecast",
  baseLabel = "Typical baseline",
}: {
  title: string;
  ariaLabel: string;
  buckets: DemandBucket[];
  getBaseline: (b: DemandBucket) => number | null | undefined;
  getPredicted: (b: DemandBucket) => number | null | undefined;
  isCurrency?: boolean;
  predColor?: string;
  predLabel?: string;
  baseLabel?: string;
}) {
  const [activeIdx, setActiveIdx] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const width = 900;
  const height = 250;
  const left = 54;
  const right = 14;
  const top = 16;
  const bottom = 36;
  const plotW = width - left - right;
  const plotH = height - top - bottom;
  const vals = buckets
    .flatMap((b) => [getBaseline(b), getPredicted(b)])
    .filter((v): v is number => v !== null && v !== undefined && Number.isFinite(v));
  const { yMin, yMax, ticks: gridValues } = computeZoomedYDomain(vals, {
    isCurrency,
    intervals: 4,
  });
  const span = Math.max(1e-6, yMax - yMin);

  const x = (index: number) =>
    left + (buckets.length <= 1 ? 0 : (index * plotW) / (buckets.length - 1));
  const y = (value: number) =>
    top + plotH * (1 - (value - yMin) / span);

  const buildPath = (select: (b: DemandBucket) => number | null | undefined) => {
    const pts: string[] = [];
    buckets.forEach((b, i) => {
      const v = select(b);
      if (v !== null && v !== undefined && Number.isFinite(v)) {
        pts.push(`${pts.length === 0 ? "M" : "L"}${x(i).toFixed(1)},${y(v).toFixed(1)}`);
      }
    });
    return pts.join(" ");
  };

  // Shaded surge band between baseline and predicted curves
  const surgeBandPath = (() => {
    const topPts: string[] = [];
    const botPts: string[] = [];
    buckets.forEach((b, i) => {
      const pv = getPredicted(b);
      const bv = getBaseline(b);
      if (pv != null && bv != null && Number.isFinite(pv) && Number.isFinite(bv)) {
        topPts.push(`${topPts.length === 0 ? "M" : "L"}${x(i).toFixed(1)},${y(pv).toFixed(1)}`);
        botPts.unshift(`L${x(i).toFixed(1)},${y(bv).toFixed(1)}`);
      }
    });
    return topPts.length >= 2 ? `${topPts.join(" ")} ${botPts.join(" ")} Z` : "";
  })();

  const handlePointer = (e: PointerEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    if (!svg || !buckets.length) return;
    const ctm = svg.getScreenCTM();
    let svgX: number;
    if (ctm) {
      const pt = svg.createSVGPoint();
      pt.x = e.clientX;
      pt.y = e.clientY;
      svgX = pt.matrixTransform(ctm.inverse()).x;
    } else {
      const rect = svg.getBoundingClientRect();
      if (rect.width <= 0) return;
      svgX = ((e.clientX - rect.left) / rect.width) * width;
    }
    const clamped = Math.max(left, Math.min(width - right, svgX));
    const idx =
      buckets.length <= 1
        ? 0
        : Math.round(((clamped - left) / plotW) * (buckets.length - 1));
    setActiveIdx(Math.max(0, Math.min(buckets.length - 1, idx)));
  };

  const predPath = buildPath(getPredicted);
  const basePath = buildPath(getBaseline);
  const fmt = (v: number | null | undefined) =>
    v == null || !Number.isFinite(v) ? "—" : isCurrency ? `$${v.toFixed(2)}` : `${Math.round(v)}`;
  const gradId = `simBand-${title.replaceAll(/[^a-zA-Z0-9]/g, "")}`;
  const activeBucket = activeIdx !== null ? buckets[activeIdx] ?? null : null;

  return (
    <div className="chart-wrap">
      <div className="section-label" style={{ marginBottom: 6 }}>
        <span>{title}</span>
      </div>
      <svg
        ref={svgRef}
        className="demand-chart demand-chart-interactive"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={ariaLabel}
        onPointerMove={handlePointer}
        onPointerDown={handlePointer}
        onPointerLeave={() => setActiveIdx(null)}
      >
        <defs>
          <linearGradient id={gradId} x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor={predColor} stopOpacity="0.28" />
            <stop offset="100%" stopColor={predColor} stopOpacity="0.06" />
          </linearGradient>
        </defs>
        {gridValues.map((value) => (
          <g key={value}>
            <line x1={left} x2={width - right} y1={y(value)} y2={y(value)} className="chart-grid" />
            <text x={left - 10} y={y(value) + 4} textAnchor="end" className="chart-axis">
              {isCurrency ? `$${value}` : value}
            </text>
          </g>
        ))}
        {surgeBandPath && <path d={surgeBandPath} fill={`url(#${gradId})`} />}
        {basePath && <path d={basePath} className="chart-line baseline-line" />}
        {predPath && <path d={predPath} className="chart-line" style={{ stroke: predColor }} />}
        {buckets.map((bucket, index) => {
          const pv = getPredicted(bucket);
          const bv = getBaseline(bucket);
          return (
            <g key={`${bucket.mins_since_end}-${index}`}>
              {bv != null && (
                <circle cx={x(index)} cy={y(bv)} r={activeIdx === index ? 4.4 : 3.2} fill="#aab2aa" stroke="#fff" strokeWidth="1.5" />
              )}
              {pv != null && (
                <circle cx={x(index)} cy={y(pv)} r={activeIdx === index ? 6 : 4.6} fill="#fff" stroke={predColor} strokeWidth="2.2" />
              )}
              <text x={x(index)} y={height - 12} textAnchor="middle" className="chart-axis">
                {bucket.mins_since_end > 0 ? `+${bucket.mins_since_end}` : bucket.mins_since_end}
              </text>
            </g>
          );
        })}
        {activeBucket !== null && activeIdx !== null && (() => {
          const cx = x(activeIdx);
          const pv = getPredicted(activeBucket);
          const bv = getBaseline(activeBucket);
          const predRowText = `${predLabel}: ${fmt(pv)}`;
          const baseRowText = `${baseLabel}: ${fmt(bv)}`;
          const tipW = Math.max(
            224,
            Math.round(Math.max(predRowText.length, baseRowText.length) * 6.6 + 42),
          );
          const tipH = 64;
          const placeLeft = cx + 16 + tipW > width - right;
          const tipX = placeLeft ? Math.max(left + 4, cx - tipW - 14) : cx + 14;
          const tipY = top + 6;
          const offsetText = activeBucket.mins_since_end > 0 ? `+${activeBucket.mins_since_end}m` : `${activeBucket.mins_since_end}m`;
          return (
            <g pointerEvents="none">
              <line
                x1={cx}
                x2={cx}
                y1={top}
                y2={height - bottom}
                stroke="#18221d"
                strokeWidth="1.2"
                strokeDasharray="3 3"
                strokeOpacity="0.55"
              />
              <rect x={tipX} y={tipY} width={tipW} height={tipH} rx="6" fill="#18221d" fillOpacity="0.95" />
              <text x={tipX + 12} y={tipY + 17} fill="#a8b8aa" style={{ fontSize: "9.5px", fontFamily: "var(--mono)" }}>
                {`${offsetText} · ${formatClock(activeBucket.time_bin)}`}
              </text>
              <circle cx={tipX + 16} cy={tipY + 32} r="3.5" fill={predColor} />
              <text x={tipX + 26} y={tipY + 35.5} fill="#eef3ee" style={{ fontSize: "10.5px", fontFamily: "var(--mono)" }}>
                {`${predLabel}: ${fmt(pv)}`}
              </text>
              <circle cx={tipX + 16} cy={tipY + 51} r="3.5" fill="#aab2aa" />
              <text x={tipX + 26} y={tipY + 54.5} fill="#eef3ee" style={{ fontSize: "10.5px", fontFamily: "var(--mono)" }}>
                {`${baseLabel}: ${fmt(bv)}`}
              </text>
            </g>
          );
        })()}
        <text x={width - right} y={height - 1} textAnchor="end" className="chart-axis">
          MINUTES FROM EVENT END
        </text>
      </svg>
      <div className="chart-legend">
        <span><i className="legend-dot" style={{ background: predColor }} />{predLabel}</span>
        <span><i className="legend-dot baseline-dot" />{baseLabel}</span>
      </div>
    </div>
  );
}

function SimulationForm({ options, preset, result, simulatedVenueId, resultError, busy, onSubmit, onReset }: { options: SimulateOptions; preset: ScenarioPresetPayload | null; result: SimulationResponse | null; simulatedVenueId: VenueZoneId; resultError: string; busy: boolean; onSubmit: (payload: { venue_zone_id: VenueZoneId; event_type: string; estimated_event_end: string; attendance: number | null; rain: boolean }) => Promise<string | null>; onReset: () => void }) {
  const initialVenue: VenueZoneId = preset?.venue_zone_id ?? DEFAULT_SIM_VENUE;
  const [venueId, setVenueId] = useState<VenueZoneId>(initialVenue);
  const [eventType, setEventType] = useState(preset?.event_type ?? "");
  const [eventEnd, setEventEnd] = useState(preset?.estimated_event_end ?? DEFAULT_SIM_END);
  const [attendance, setAttendance] = useState<number>(() =>
    clampAttendanceForVenue(initialVenue, preset?.attendance),
  );
  const [rain, setRain] = useState(preset?.rain ?? false);
  const [simPersona, setSimPersona] = useState<"rider" | "driver">("rider");
  const [formError, setFormError] = useState("");
  const eventTypes = options.event_types[String(venueId)] ?? [];
  const attendanceBounds = VENUES[venueId].attendance;
  const capacityPct = Math.round((attendance / attendanceBounds.max) * 100);

  function applyPreset(next: ScenarioPresetPayload) {
    setVenueId(next.venue_zone_id);
    setEventType(next.event_type);
    setEventEnd(next.estimated_event_end);
    setAttendance(clampAttendanceForVenue(next.venue_zone_id, next.attendance));
    setRain(next.rain);
    setFormError("");
  }

  useEffect(() => {
    if (preset) applyPreset(preset);
  }, [preset]);

  useEffect(() => {
    if (eventTypes.length && !eventTypes.includes(eventType)) setEventType(eventTypes[0]);
  }, [eventTypes, eventType]);

  function handleVenueChange(nextVenueId: VenueZoneId) {
    setVenueId(nextVenueId);
    setAttendance(VENUES[nextVenueId].attendance.fallbackAttendance);
    setFormError("");
  }

  function handleReset() {
    const defaultTypes = options.event_types[String(DEFAULT_SIM_VENUE)] ?? [];
    setVenueId(DEFAULT_SIM_VENUE);
    setEventType(defaultTypes[0] ?? "");
    setEventEnd(DEFAULT_SIM_END);
    setAttendance(VENUES[DEFAULT_SIM_VENUE].attendance.fallbackAttendance);
    setRain(false);
    setFormError("");
    onReset();
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setFormError("");
    const clampedAttendance = clampAttendanceForVenue(venueId, attendance);
    setAttendance(clampedAttendance);
    const errorMessage = await onSubmit({
      venue_zone_id: venueId,
      event_type: eventType,
      estimated_event_end: eventEnd,
      attendance: clampedAttendance,
      rain,
    });
    if (errorMessage) setFormError(errorMessage);
  }

  return <div className="sim-layout">
    <form className="sim-form" onSubmit={submit}>
      <div className="sim-form-intro"><span className="eyebrow"><Icon name="spark" size={14}/> SCENARIO BUILDER</span><h2>Test a what-if event.</h2><p>Set a venue, event end time, and expected attendance to simulate demand, passenger fares, and driver payouts.</p><div className="sim-actions sim-samples">{SAMPLE_SCENARIOS.map(({ label, preset: sample }, index) => <button key={label} type="button" className="secondary-button" onClick={() => applyPreset(sample)}>Use case {index + 1}: {label}</button>)}</div></div>
      <div className="form-grid">
        <label className="field span-2"><span>VENUE</span><select value={venueId} onChange={(event) => handleVenueChange(Number(event.target.value) as VenueZoneId)}><option value={93}>Citi Field · Queens</option><option value={181}>Barclays Center · Brooklyn</option></select><small>Forecast covers the complete venue catchment.</small></label>
        <label className="field"><span>EVENT TYPE</span><select value={eventType} onChange={(event) => setEventType(event.target.value)} disabled={!eventTypes.length}>{eventTypes.map((type) => <option key={type} value={type}>{type.replaceAll("_", " ").replace(/\b\w/g, (character) => character.toUpperCase())}</option>)}</select></label>
        <label className="field"><span>ESTIMATED EVENT END <b>REQUIRED</b></span><input type="datetime-local" required value={eventEnd} onChange={(event) => setEventEnd(event.target.value)}/><small>Use New York local time.</small></label>
        <div className="field span-2 attendance-field">
          <div className="attendance-head">
            <label htmlFor="scenario-attendance-slider">EXPECTED ATTENDANCE</label>
            <div className="attendance-readout" aria-live="polite">
              <strong>{attendance.toLocaleString()}</strong>
              <span>{capacityPct}% capacity</span>
            </div>
          </div>
          <input
            id="scenario-attendance-slider"
            className="attendance-range"
            type="range"
            min={attendanceBounds.min}
            max={attendanceBounds.max}
            step={attendanceBounds.step}
            value={attendance}
            onChange={(event) => setAttendance(Number(event.target.value))}
          />
          <div className="attendance-scale">
            <span>{attendanceBounds.min.toLocaleString()}</span>
            <button
              type="button"
              className="attendance-typical-btn"
              onClick={() => setAttendance(attendanceBounds.fallbackAttendance)}
            >
              Typical: {attendanceBounds.fallbackAttendance.toLocaleString()}
            </button>
            <span>{attendanceBounds.max.toLocaleString()} max</span>
          </div>
        </div>
        <div className="field span-2"><span>RAIN</span><div className="venue-switch" role="group" aria-label="Rain">{([false, true] as const).map((value) => <button key={String(value)} type="button" aria-pressed={rain === value} className={rain === value ? "venue-selected" : ""} onClick={() => setRain(value)}>{value ? "Raining" : "Not raining"}</button>)}</div></div>
      </div>
      {formError && <div className="inline-error" role="alert">{formError}</div>}
      <div className="sim-submit-row"><span><Icon name="info" size={15}/> Temperature uses venue–month medians automatically.</span><div className="sim-actions"><button type="button" className="secondary-button" onClick={handleReset}>Reset</button><button type="submit" className="primary-button" disabled={busy || !eventTypes.length}>{busy ? "Running…" : "Generate forecast"}<Icon name="arrow" size={16}/></button></div></div>
    </form>
    <div className="sim-result">
      <div className="sim-result-head">
        <SectionLabel right="WHAT-IF">SIMULATION OUTPUT</SectionLabel>
        <div className="sim-persona-toggle" role="group" aria-label="Scenario persona toggle">
          <button
            type="button"
            aria-pressed={simPersona === "rider"}
            className={simPersona === "rider" ? "sim-persona-active" : ""}
            onClick={() => setSimPersona("rider")}
          >
            Rider What-If
          </button>
          <button
            type="button"
            aria-pressed={simPersona === "driver"}
            className={simPersona === "driver" ? "sim-persona-active" : ""}
            onClick={() => setSimPersona("driver")}
          >
            Driver What-If
          </button>
        </div>
      </div>
      <SimulationResultPanel result={result} venueZoneId={simulatedVenueId} persona={simPersona} busy={busy} error={resultError}/>
    </div>
  </div>;
}

function SimulationResultPanel({
  result,
  venueZoneId,
  persona,
  busy,
  error,
}: {
  result: SimulationResponse | null;
  venueZoneId: VenueZoneId;
  persona: "rider" | "driver";
  busy: boolean;
  error: string;
}) {
  const [history, setHistory] = useState<HistoryPayload | null>(null);
  const [venues, setVenues] = useState<VenueMapConfig | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([
      fetch("/maps/history.json").then((r) => (r.ok ? (r.json() as Promise<HistoryPayload>) : null)),
      fetch("/maps/venues.json").then((r) => (r.ok ? (r.json() as Promise<VenueMapConfig>) : null)),
    ])
      .then(([h, v]) => {
        if (!active) return;
        if (h) setHistory(h);
        if (v) setVenues(v);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  const data = result;
  if (busy) return <EmptyCurve text="The model is building your scenario curves…"/>;
  if (!data && error) return <div className="sim-placeholder"><div className="inline-error">{error}</div></div>;
  if (!data) return <div className="sim-placeholder"><div className="placeholder-glyph"><Icon name="activity" size={25}/></div><h3>Your forecast will appear here</h3><p>Choose a venue, event type, and estimated end time, then generate predicted Demand, Passenger Fare, Driver Pay, and live catchment zone dynamics.</p><div className="placeholder-steps"><span>01 <b>Set the scenario</b></span><span>02 <b>Toggle Rider vs. Driver What-If</b></span><span>03 <b>Scrub the 1-min egress zone radar</b></span></div></div>;

  const peakSurge = Math.max(...data.buckets.map((bucket) => bucket.surge_predicted));
  const peakDemand = Math.max(...data.buckets.map((bucket) => bucket.predicted));
  const peakDemandBucket = data.buckets.find((bucket) => bucket.predicted === peakDemand);
  const eventEndIso = data.buckets.find((b) => b.mins_since_end === 0)?.time_bin ?? data.buckets[0]?.time_bin ?? "2025-10-11T22:30:00";

  const farePairs = data.buckets
    .map((b) => ({ pred: b.fare_predicted, base: b.fare_baseline }))
    .filter((x): x is { pred: number; base: number } => x.pred != null && x.base != null);
  const payPairs = data.buckets
    .map((b) => ({ pred: b.pay_predicted, base: b.pay_baseline }))
    .filter((x): x is { pred: number; base: number } => x.pred != null && x.base != null);

  const peakFareRow = farePairs.reduce<{ pred: number; base: number } | null>(
    (best, cur) => (!best || cur.pred > best.pred ? cur : best),
    null,
  );
  const peakPayRow = payPairs.reduce<{ pred: number; base: number } | null>(
    (best, cur) => (!best || cur.pred > best.pred ? cur : best),
    null,
  );

  const zoneList = venues?.[String(venueZoneId)]?.zones ?? [venueZoneId];
  const zoneProfile = computeEmpiricalZoneProfile(history, venueZoneId, zoneList);
  const estWalkSavings =
    peakFareRow && zoneProfile.bestSpilloverZoneId !== null && zoneProfile.bestDiscountRatio < 1
      ? peakFareRow.pred * (1 - zoneProfile.bestDiscountRatio)
      : null;

  return <div className="sim-result-content">
    {persona === "rider" ? (
      <div className="sim-kpis sim-kpis-3">
        <div>
          <small>PEAK PREDICTED FARE</small>
          <strong>{peakFareRow ? formatCurrency(peakFareRow.pred) : "—"}</strong>
          <span>{peakFareRow ? `vs. ${formatCurrency(peakFareRow.base)} baseline` : "pricing unavailable"}</span>
        </div>
        <div>
          <small>FARE SURGE MULTIPLIER</small>
          <strong className="positive">
            {peakFareRow ? `${(peakFareRow.pred / Math.max(0.01, peakFareRow.base)).toFixed(1)}×` : "—"}
          </strong>
          <span>vs. clean-week baseline</span>
        </div>
        <div>
          <small>EST. SPILLOVER WALK SAVINGS</small>
          <strong>
            {estWalkSavings !== null && zoneProfile.bestSpilloverZoneId !== null
              ? `Save ${formatCurrency(estWalkSavings)}`
              : "—"}
          </strong>
          <span>
            {zoneProfile.bestSpilloverZoneId !== null
              ? `walk to Zone ${zoneProfile.bestSpilloverZoneId} vs. front door`
              : "empirical zone ratio"}
          </span>
        </div>
      </div>
    ) : (
      <div className="sim-kpis sim-kpis-3">
        <div>
          <small>PEAK DRIVER PAY</small>
          <strong>{peakPayRow ? `${formatCurrency(peakPayRow.pred)}/trip` : "—"}</strong>
          <span>{peakPayRow ? `vs. ${formatCurrency(peakPayRow.base)} baseline` : "pricing unavailable"}</span>
        </div>
        <div>
          <small>PEAK TOTAL DEMAND</small>
          <strong>{Math.round(peakDemand)} pickups/15m</strong>
          <span className={peakSurge >= 0 ? "positive" : "negative"}>
            {peakSurge >= 0 ? "+" : ""}{Math.round(peakSurge)} above baseline
          </span>
        </div>
        <div>
          <small>OPTIMAL STAGING WINDOW</small>
          <strong>{formatMinutesOffsetClock(eventEndIso, -15).split(" · ")[0]}</strong>
          <span>15 min before event end ({peakDemandBucket ? `peak ${peakDemandBucket.mins_since_end >= 0 ? `+${peakDemandBucket.mins_since_end}m` : `${peakDemandBucket.mins_since_end}m`}` : "egress"})</span>
        </div>
      </div>
    )}

    {persona === "rider" ? (
      farePairs.length > 0 && (
        <SimMetricChart
          title="PASSENGER FARE CURVE ($ · ZOOMED)"
          ariaLabel="Predicted passenger fare curve"
          buckets={data.buckets}
          getBaseline={(b) => b.fare_baseline}
          getPredicted={(b) => b.fare_predicted}
          isCurrency
          predColor="#d18f2b"
          predLabel="Predicted fare ($)"
          baseLabel="Baseline fare ($)"
        />
      )
    ) : (
      payPairs.length > 0 && (
        <SimMetricChart
          title="DRIVER PAY CURVE ($/TRIP · ZOOMED)"
          ariaLabel="Predicted driver pay curve"
          buckets={data.buckets}
          getBaseline={(b) => b.pay_baseline}
          getPredicted={(b) => b.pay_predicted}
          isCurrency
          predColor="#628a3c"
          predLabel="Predicted driver pay ($)"
          baseLabel="Baseline driver pay ($)"
        />
      )
    )}

    <div className="section-label" style={{ marginTop: 8 }}>
      <span>{persona === "rider" ? "PICKUP DEMAND CURVE" : "PICKUP DEMAND SURGE CURVE"}</span>
    </div>
    <DemandChart buckets={data.buckets} mode="simulated"/>

    <div className="sim-map-wrap">
      <div className="section-label" style={{ marginBottom: 10 }}>
        <span>SCENARIO ZONE RADAR · 1-MIN AUTO-PLAY</span>
        <span className="section-label-right">{persona === "rider" ? "CHEAPEST WALK ZONES" : "HIGHEST STAGING VOLUME"}</span>
      </div>
      <EgressZoneMap
        venueZoneId={venueZoneId}
        eventEndIso={eventEndIso}
        eventTitle={`${VENUES[venueZoneId].name} Scenario`}
        mode={persona}
        simulatedBuckets={data.buckets}
        externalHistory={history}
      />
    </div>

    <div className="sim-meta"><span><Icon name="calendar" size={15}/>{data.is_weekend ? "Weekend" : "Weekday"}</span><span><Icon name="cloud" size={15}/>{data.precipitation_mm === 0 ? "No rain" : `${data.precipitation_mm} mm/hr rain`}</span></div>
    {!!data.defaults_used.length && <div className="notice-box notice-default"><strong>Defaults applied</strong><span>{data.defaults_used.map((name) => name.replaceAll("_", " ")).join(" · ")}</span></div>}
    {!!data.warnings.length && <div className="notice-stack">{data.warnings.map((warning) => <div className="notice-box notice-warning" key={warning}><Icon name="info" size={16}/><span>{friendlyWarning(warning)}</span></div>)}</div>}
  </div>;
}

function DashboardContent() {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const urlViewParam = searchParams.get("view");

  const [view, setView] = useState<View>(() => parseViewParam(urlViewParam) ?? "rider");
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [venueId, setVenueId] = useState<VenueZoneId>(93);
  const [eventType, setEventType] = useState("all");
  const [venueEvents, setVenueEvents] = useState<VenueEvent[]>([]);
  const eventsRequest = useRef(0);
  const pendingInspectRef = useRef<{ venueZoneId: VenueZoneId; eventType: string; eventId?: string } | null>(null);
  const [selectedId, setSelectedId] = useState("");
  const [buckets, setBuckets] = useState<DemandBucket[]>([]);
  const [options, setOptions] = useState<SimulateOptions>(FALLBACK_SIMULATE_OPTIONS);
  const [eventsLoading, setEventsLoading] = useState(true);
  const [curveLoading, setCurveLoading] = useState(false);
  const [eventsError, setEventsError] = useState("");
  const [curveError, setCurveError] = useState("");
  const [simPreset, setSimPreset] = useState<ScenarioPresetPayload | null>(null);
  const [simulation, setSimulation] = useState<SimulationResponse | null>(null);
  const [simulatedVenueId, setSimulatedVenueId] = useState<VenueZoneId>(DEFAULT_SIM_VENUE);
  const [simulationLoading, setSimulationLoading] = useState(false);
  const [simulationError, setSimulationError] = useState("");
  const simRequestRef = useRef(0);
  const [dateFrom, setDateFrom] = useState("");
  const [dateTo, setDateTo] = useState("");

  const loadOptions = useCallback(async () => {
    try {
      const [nextOptions] = await Promise.all([
        apiGet<SimulateOptions>("simulate/options"),
      ]);
      setOptions(nextOptions);
    } catch { setOptions(FALLBACK_SIMULATE_OPTIONS); }
  }, []);

  const loadEvents = useCallback(async () => {
    const requestId = ++eventsRequest.current;
    setEventsLoading(true); setEventsError(""); setVenueEvents([]); setSelectedId("");
    try {
      const nextEvents = await apiGet<VenueEvent[]>(`events?venue_zone_id=${venueId}`);
      if (requestId !== eventsRequest.current) return;
      nextEvents.sort((a, b) => a.event_start.localeCompare(b.event_start));
      setVenueEvents(nextEvents);
      const pending = pendingInspectRef.current;
      if (pending && pending.venueZoneId === venueId) {
        pendingInspectRef.current = null;
        const exact = pending.eventId ? nextEvents.find((e) => e.event_id === pending.eventId) : undefined;
        if (exact) {
          setEventType("all");
          setSelectedId(exact.event_id);
        } else if (nextEvents.some((e) => e.event_type === pending.eventType)) {
          setEventType(pending.eventType);
        } else {
          setEventType("all");
        }
      }
    } catch (caught) {
      if (requestId !== eventsRequest.current) return;
      setEventsError(caught instanceof Error ? caught.message : "Could not load events.");
    } finally { if (requestId === eventsRequest.current) setEventsLoading(false); }
  }, [venueId]);

  useEffect(() => { void loadOptions(); }, [loadOptions]);
  useEffect(() => {
    void loadEvents();
    return () => { ++eventsRequest.current; };
  }, [loadEvents]);

  const events = useMemo(() => venueEvents.filter((event) => {
    const day = event.event_start.slice(0, 10);
    return event.venue_zone_id === venueId
      && (eventType === "all" || event.event_type === eventType)
      && (!dateFrom || day >= dateFrom) && (!dateTo || day <= dateTo);
  }), [venueEvents, venueId, eventType, dateFrom, dateTo]);

  useEffect(() => {
    setSelectedId((current) => events.some((event) => event.event_id === current) ? current : events[0]?.event_id ?? "");
  }, [events]);

  const selectedEvent = useMemo(() => events.find((event) => event.event_id === selectedId) ?? null, [events, selectedId]);

  useEffect(() => {
    if (!selectedId) { setBuckets([]); return; }
    let cancelled = false;
    setCurveLoading(true); setCurveError(""); setBuckets([]);
    apiGet<DemandBucket[]>(`demands/${encodeURIComponent(selectedId)}`)
      .then((result) => { if (!cancelled) setBuckets(result); })
      .catch((caught) => { if (!cancelled) setCurveError(caught instanceof Error ? caught.message : "Could not load the demand curve."); })
      .finally(() => { if (!cancelled) setCurveLoading(false); });
    return () => { cancelled = true; };
  }, [selectedId]);

  const eventTypesForVenue = [...new Set(venueEvents.filter((event) => event.venue_zone_id === venueId).map((event) => event.event_type))].sort();

  function handleVenue(nextVenue: VenueZoneId) {
    setVenueId(nextVenue); setEventType("all"); setSelectedId("");
  }

  const resetScenarioLab = useCallback(() => {
    ++simRequestRef.current;
    setSimPreset(null);
    setSimulation(null);
    setSimulatedVenueId(DEFAULT_SIM_VENUE);
    setSimulationError("");
    setSimulationLoading(false);
  }, []);

  const submitSimulation = useCallback(async (payload: {
    venue_zone_id: VenueZoneId;
    event_type: string;
    estimated_event_end: string;
    attendance: number | null;
    rain: boolean;
  }) => {
    const requestId = ++simRequestRef.current;
    setSimulation(null);
    setSimulationError("");
    setSimulationLoading(true);
    try {
      const result = await apiPost<SimulationResponse>("simulate", payload);
      if (requestId !== simRequestRef.current) return null;
      setSimulatedVenueId(payload.venue_zone_id);
      setSimulation(result);
      return null;
    } catch (caught) {
      if (requestId !== simRequestRef.current) return null;
      const message = caught instanceof Error ? caught.message : "Simulation failed.";
      setSimulationError(message);
      return message;
    } finally {
      if (requestId === simRequestRef.current) setSimulationLoading(false);
    }
  }, []);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const parsed = parseViewParam(new URLSearchParams(window.location.search).get("view"));
    if (parsed) {
      setView(parsed);
    }
  }, []);

  useEffect(() => {
    if (!drawerOpen) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setDrawerOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [drawerOpen]);

  useEffect(() => {
    const parsed = parseViewParam(urlViewParam);
    if (parsed) {
      setView(parsed);
    }
  }, [urlViewParam]);

  const syncViewUrl = useCallback(
    (nextView: View) => {
      const params = new URLSearchParams(searchParams.toString());
      params.set("view", VIEW_TO_PARAM[nextView]);
      router.replace(`${pathname}?${params.toString()}`, { scroll: false });
    },
    [pathname, router, searchParams],
  );

  function handleViewChange(nextView: View) {
    setDrawerOpen(false);
    if (nextView === view) {
      if (urlViewParam !== VIEW_TO_PARAM[nextView]) syncViewUrl(nextView);
      return;
    }
    if (view === "simulate" || nextView === "simulate") resetScenarioLab();
    setView(nextView);
    syncViewUrl(nextView);
  }

  const handleSimulatePreset = useCallback((preset: ScenarioPresetPayload) => {
    setDrawerOpen(false);
    resetScenarioLab();
    setSimPreset({ ...preset });
    setSimulatedVenueId(preset.venue_zone_id);
    setView("simulate");
    syncViewUrl("simulate");
  }, [resetScenarioLab, syncViewUrl]);

  return <main className="dashboard-shell">
    <header className="topbar">
      <div className="brand"><span>SURGE<span className="brand-light">EGRESS</span></span><span className="brand-tag">DEMAND INTELLIGENCE</span></div>
      <div className="topbar-right">
        <span className="topbar-date">NYC · 2025 HOLDOUT</span>
        <div className="avatar">SE</div>
        <button
          type="button"
          className={`topbar-demo-pill${view === "demo" ? " topbar-demo-pill-active" : ""}`}
          aria-pressed={view === "demo"}
          onClick={() => handleViewChange("demo")}
        >
          <span className="demo-pill-dot" aria-hidden="true" />
          Demo Night
        </button>
        <Link href="/team" className="topbar-team-pill">
          Team
        </Link>
        <button
          type="button"
          className="drawer-toggle"
          aria-label="Open navigation menu"
          aria-expanded={drawerOpen}
          onClick={() => setDrawerOpen(true)}
        >
          <Icon name="menu" size={19}/>
        </button>
      </div>
    </header>

    {drawerOpen && (
      <div className="drawer-backdrop" onClick={() => setDrawerOpen(false)} role="presentation">
        <aside
          className="nav-drawer"
          role="dialog"
          aria-modal="true"
          aria-label="Navigation drawer"
          onClick={(e) => e.stopPropagation()}
        >
          <div className="drawer-head">
            <div>
              <span className="eyebrow"><span className="eyebrow-dot"/>NAVIGATION</span>
              <strong>SurgeEgress Views</strong>
            </div>
            <button type="button" className="drawer-close" aria-label="Close navigation menu" onClick={() => setDrawerOpen(false)}>
              <Icon name="close" size={18}/>
            </button>
          </div>

          <div className="drawer-section">
            <span className="drawer-label">TONIGHT&apos;S SHOWCASE</span>
            <button type="button" className={view === "demo" ? "drawer-item drawer-item-active" : "drawer-item"} onClick={() => handleViewChange("demo")}>
              <span className="tab-index">★</span>
              <div><strong>Demo Night Egress</strong><small>Empire State Bldg (Zone 164) · Dec Mon baseline + 8:30 PM exit sim</small></div>
            </button>
          </div>

          <div className="drawer-section">
            <span className="drawer-label">PRODUCT VIEWS</span>
            <button type="button" className={view === "rider" ? "drawer-item drawer-item-active" : "drawer-item"} onClick={() => handleViewChange("rider")}>
              <span className="tab-index">01</span>
              <div><strong>Rider View</strong><small>Passenger fare spikes &amp; cheapest pickup zones</small></div>
            </button>
            <button type="button" className={view === "driver" ? "drawer-item drawer-item-active" : "drawer-item"} onClick={() => handleViewChange("driver")}>
              <span className="tab-index">02</span>
              <div><strong>Driver View</strong><small>Pickup demand surges &amp; driver payouts</small></div>
            </button>
            <button type="button" className={view === "simulate" ? "drawer-item drawer-item-active" : "drawer-item"} onClick={() => handleViewChange("simulate")}>
              <span className="tab-index">03</span>
              <div><strong>Scenario Lab</strong><small>What-if demand, fare &amp; pay simulator</small></div>
            </button>
          </div>

          <div className="drawer-section">
            <span className="drawer-label">TECHNICAL BENCHMARKS</span>
            <button type="button" className={view === "events" ? "drawer-item drawer-item-active" : "drawer-item"} onClick={() => handleViewChange("events")}>
              <span className="tab-index">04</span>
              <div><strong>Event Explorer (99 Holdout Events)</strong><small>Jul–Dec 2025 test split &amp; zone choropleths</small></div>
            </button>
            <button type="button" className={view === "metrics" ? "drawer-item drawer-item-active" : "drawer-item"} onClick={() => handleViewChange("metrics")}>
              <span className="tab-index">05</span>
              <div><strong>Model Performance &amp; SHAP</strong><small>LightGBM vs. baselines &amp; feature attribution</small></div>
            </button>
          </div>

          <div className="drawer-section">
            <span className="drawer-label">PROJECT &amp; CREDITS</span>
            <Link href="/team" className="drawer-item" onClick={() => setDrawerOpen(false)}>
              <span className="tab-index">06</span>
              <div><strong>Meet the Team</strong><small>The four builders behind SurgeEgress</small></div>
            </Link>
          </div>
        </aside>
      </div>
    )}

    <div className="page-wrap">
      {view === "rider" && (
        <section className="hero-row hero-compact"><div><div className="eyebrow"><span className="eyebrow-dot"/>VENUE-SCALE FORECASTING</div><h1>Know the <em>egress.</em></h1><p>Forecast arena egress surges before doors open — see when fares spike and where to walk to pay less.</p></div><div className="hero-note"><span>01 — 08</span><p>Eight 15-minute buckets<br/>from 30 min before to 90 min after event end.</p></div></section>
      )}
      {view === "demo" && (
        <section className="hero-row hero-compact"><div><div className="eyebrow"><span className="eyebrow-dot"/>CUNY TECH PREP · EMPIRE STATE BUILDING</div><h1>Know the <em>egress.</em></h1><p>Real December Monday Midtown South TLC baselines paired with tonight&apos;s interactive 8:30 PM exit wave at 350 Fifth Ave.</p></div><div className="hero-note"><span>ZONE 164</span><p>7:30 PM – 9:30 PM evening window<br/>9 × 15-min Midtown buckets.</p></div></section>
      )}
      {view !== "rider" && view !== "demo" && (
        <section className="hero-row hero-compact"><div><div className="eyebrow"><span className="eyebrow-dot"/>VENUE-SCALE FORECASTING</div><h1>Know the <em>egress.</em></h1><p>Advance 15-minute demand, fare, and driver-payout forecasts across Barclays Center and Citi Field.</p></div><div className="hero-note"><span>01 — 08</span><p>Eight 15-minute buckets<br/>from 30 min before to 90 min after event end.</p></div></section>
      )}

      <div className="workspace-tabs">
        <button className={view === "rider" ? "tab-active" : ""} onClick={() => handleViewChange("rider")}><span className="tab-index">01</span>Rider View</button>
        <button className={view === "driver" ? "tab-active" : ""} onClick={() => handleViewChange("driver")}><span className="tab-index">02</span>Driver View</button>
        <button className={view === "simulate" ? "tab-active" : ""} onClick={() => handleViewChange("simulate")}><span className="tab-index">03</span>Scenario Lab<span className="tab-new">WHAT-IF</span></button>
        <button className={view === "demo" ? "tab-active" : ""} onClick={() => handleViewChange("demo")}><span className="tab-index">★</span>Demo Night<span className="tab-new tab-demo-tag">ESB</span></button>
        <span className="tab-rule"/>
        {(view === "events" || view === "metrics") && (
          <button type="button" className="drawer-active-badge" onClick={() => setDrawerOpen(true)}>
            {view === "events" ? "04 · Event Explorer" : "05 · Model Performance & SHAP"} ☰
          </button>
        )}
        <span className="model-tag"><i/>{view === "demo" ? "MIDTOWN TLC BASELINE · EXIT SIM" : "LIGHTGBM · PRIMARY MODEL"}</span>
      </div>

      {view === "rider" ? <RiderView onSimulatePreset={handleSimulatePreset}/> : view === "driver" ? <DriverView onSimulatePreset={handleSimulatePreset}/> : view === "demo" ? <DemoNightView/> : view === "metrics" ? <MetricsPanel/> : view === "events" ? <>
        <section className="control-bar">
          <div className="venue-switch" role="group" aria-label="Venue selector"><button className={venueId === 93 ? "venue-selected" : ""} onClick={() => handleVenue(93)}><span className="venue-pip pip-citi"/>Citi Field</button><button className={venueId === 181 ? "venue-selected" : ""} onClick={() => handleVenue(181)}><span className="venue-pip pip-barclays"/>Barclays Center</button></div>
          <div className="filter-divider"/>
          <label className="filter-control"><span>EVENT TYPE</span><select value={eventType} onChange={(event) => setEventType(event.target.value)}><option value="all">All types</option>{eventTypesForVenue.map((type) => <option key={type} value={type}>{type.replaceAll("_", " ")}</option>)}</select><Icon name="chevron" size={14}/></label>
          <label className="filter-control date-filter"><span>FROM</span><input aria-label="Start date" type="date" value={dateFrom} onChange={(event) => setDateFrom(event.target.value)}/></label>
          <label className="filter-control date-filter"><span>TO</span><input aria-label="End date" type="date" value={dateTo} onChange={(event) => setDateTo(event.target.value)}/></label>
          <button className="refresh-button" aria-label="Refresh event list" onClick={() => {void loadEvents();}}><Icon name="activity" size={17}/></button>
        </section>
        {eventsError && <div className="connection-banner"><div><strong>Couldn’t reach the forecasting API.</strong><span>{eventsError}</span></div><button onClick={() => {void Promise.all([loadOptions(),loadEvents()]);}}>Retry <Icon name="arrow" size={15}/></button></div>}
        <section className="explorer-grid">
          <aside className="event-list-panel"><div className="panel-heading"><SectionLabel right={eventsLoading ? "LOADING" : `${events.length} EVENTS`}>HELD-OUT EVENTS</SectionLabel><p>July — December 2025 · test split</p></div><div className="event-list">{eventsLoading ? <EmptyCurve text="Loading venue events…"/> : eventsError ? <div className="event-empty">Check that the API is running, then retry.</div> : events.length ? events.map((event) => <EventRow key={event.event_id} event={event} selected={event.event_id === selectedId} onClick={() => setSelectedId(event.event_id)} />) : <div className="event-empty">No events match these filters.</div>}</div><div className="event-list-foot"><span>VENUE ZONE <b>{venueId}</b></span><span>TEST EVENTS ONLY</span></div></aside>
          <section className="event-detail-panel"><EventDetail event={selectedEvent} buckets={buckets} loading={curveLoading} error={curveError}/><div className="detail-foot"><span><i className="foot-status"/>ACTUALS FROM HELD-OUT TEST SET</span><span>PREDICTIONS PRECOMPUTED · NO LIVE INFERENCE</span></div></section>
        </section>
      </> : <section className="sim-section"><SimulationForm options={options} preset={simPreset} result={simulation} simulatedVenueId={simulatedVenueId} resultError={simulationError} busy={simulationLoading} onSubmit={submitSimulation} onReset={resetScenarioLab}/><div className="sim-footnote">SIMULATIONS ARE WHAT-IF ESTIMATES · NOT OBSERVED EVENTS <span>·</span> MODEL WARNINGS AND DEFAULTS ARE SHOWN WITH THE RESULT</div></section>}
      <SiteFooter />
    </div>
  </main>;
}

export default function DashboardPage() {
  return (
    <Suspense fallback={null}>
      <DashboardContent />
    </Suspense>
  );
}
