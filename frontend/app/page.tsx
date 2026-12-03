"use client";

import { FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import MetricsPanel from "./metrics-panel";
import HistoryMap from "./history-map";
import {
  apiGet,
  apiPost,
  DemandBucket,
  formatClock,
  formatDate,
  formatOffset,
  SimulationResponse,
  SimulateOptions,
  VenueEvent,
  VenueZoneId,
  VENUES,
} from "@/lib/contracts";

type View = "events" | "simulate" | "metrics";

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
  return <svg {...common}><circle cx="12" cy="12" r="9"/><path d="M12 8v4m0 4h.01"/></svg>;
}

function SectionLabel({ children, right }: { children: React.ReactNode; right?: React.ReactNode }) {
  return <div className="section-label"><span>{children}</span>{right && <span className="section-label-right">{right}</span>}</div>;
}

function MetricCard({ label, value, detail, tone = "default" }: { label: string; value: string; detail: string; tone?: "default" | "lime" }) {
  return <article className={`metric-card ${tone === "lime" ? "metric-lime" : ""}`}><span className="metric-label">{label}</span><strong>{value}</strong><span className="metric-detail">{detail}</span></article>;
}

function DemandChart({ buckets, mode }: { buckets: DemandBucket[]; mode: "observed" | "simulated" }) {
  const width = 900;
  const height = 300;
  const left = 46;
  const right = 12;
  const top = 16;
  const bottom = 38;
  const values = buckets.flatMap((bucket) => [bucket.baseline, bucket.predicted, ...(bucket.actual === undefined ? [] : [bucket.actual])]);
  const max = Math.max(10, Math.ceil((Math.max(...values, 0) * 1.12) / 10) * 10);
  const x = (index: number) => left + (buckets.length <= 1 ? 0 : index * (width - left - right) / (buckets.length - 1));
  const y = (value: number) => top + (height - top - bottom) * (1 - value / max);
  const path = (select: (bucket: DemandBucket) => number | undefined) => buckets.map((bucket, index) => {
    const value = select(bucket);
    return value === undefined ? "" : `${index === 0 ? "M" : "L"}${x(index)},${y(value)}`;
  }).filter(Boolean).join(" ");
  const gridValues = [0, Math.round(max / 2), max];

  return <div className="chart-wrap">
    <svg className="demand-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="15-minute pickup demand curve">
      <defs>
        <linearGradient id="actualFill" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stopColor="#afe57b" stopOpacity=".28"/><stop offset="100%" stopColor="#afe57b" stopOpacity="0"/></linearGradient>
        <linearGradient id="predFill" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stopColor="#71a8ff" stopOpacity=".18"/><stop offset="100%" stopColor="#71a8ff" stopOpacity="0"/></linearGradient>
      </defs>
      {gridValues.map((value) => <g key={value}><line x1={left} x2={width-right} y1={y(value)} y2={y(value)} className="chart-grid"/><text x={left-12} y={y(value)+4} textAnchor="end" className="chart-axis">{value}</text></g>)}
      {mode === "observed" && path((bucket) => bucket.actual) && <path d={`${path((bucket) => bucket.actual)} L${x(buckets.length-1)},${height-bottom} L${x(0)},${height-bottom} Z`} fill="url(#actualFill)"/>}
      {path((bucket) => bucket.predicted) && <path d={`${path((bucket) => bucket.predicted)} L${x(buckets.length-1)},${height-bottom} L${x(0)},${height-bottom} Z`} fill="url(#predFill)"/>}
      <path d={path((bucket) => bucket.baseline)} className="chart-line baseline-line"/>
      <path d={path((bucket) => bucket.predicted)} className="chart-line predicted-line"/>
      {mode === "observed" && <path d={path((bucket) => bucket.actual)} className="chart-line actual-line"/>}
      {buckets.map((bucket, index) => <g key={`${bucket.mins_since_end}-${index}`}>
        <circle cx={x(index)} cy={y(bucket.predicted)} r="4.5" className="point-predicted"><title>{`Forecast ${Math.round(bucket.predicted)} pickups`}</title></circle>
        {mode === "observed" && bucket.actual !== undefined && <circle cx={x(index)} cy={y(bucket.actual)} r="4" className="point-actual"><title>{`Observed ${Math.round(bucket.actual)} pickups`}</title></circle>}
        <text x={x(index)} y={height-12} textAnchor="middle" className="chart-axis">{bucket.mins_since_end > 0 ? `+${bucket.mins_since_end}` : bucket.mins_since_end}</text>
      </g>)}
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
    <span className={`event-date-tile ${event.venue_zone_id === 189 ? "tile-blue" : "tile-lime"}`}><small>{new Intl.DateTimeFormat("en-US", { month: "short" }).format(new Date(event.event_start)).toUpperCase()}</small><b>{new Intl.DateTimeFormat("en-US", { day: "2-digit" }).format(new Date(event.event_start))}</b></span>
    <span className="event-copy"><strong>{event.event_type.replaceAll("_", " ").replace(/\b\w/g, (character) => character.toUpperCase())}</strong><span><Icon name="pin" size={13}/>{venue.name} <i/> {formatClock(event.event_start)}</span></span>
    <span className="event-row-arrow"><Icon name="arrow" size={16}/></span>
  </button>;
}

function EventDetail({ event, buckets, loading, error }: { event: VenueEvent | null; buckets: DemandBucket[]; loading: boolean; error: string; }) {
  if (!event) return <div className="detail-empty"><div className="detail-empty-icon"><Icon name="calendar" size={24}/></div><h3>Choose an event to inspect</h3><p>Select an event from the list to load its eight-bucket observed and forecast demand curve.</p></div>;
  const venue = VENUES[event.venue_zone_id];
  const peakPred = buckets.length ? Math.max(...buckets.map((bucket) => bucket.predicted)) : null;
  const peakSurge = buckets.length ? Math.max(...buckets.map((bucket) => bucket.surge_predicted)) : null;
  const peakOffset = buckets.find((bucket) => bucket.surge_predicted === peakSurge)?.mins_since_end;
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
      <SectionLabel right={buckets.length ? "8 × 15 MIN BUCKETS" : "WAITING FOR EVENT DATA"}>EGRESS DEMAND CURVE</SectionLabel>
      {loading ? <EmptyCurve text="Loading the event curve…"/> : error ? <div className="inline-error">{error}</div> : buckets.length ? <DemandChart buckets={buckets} mode="observed"/> : <EmptyCurve text="No curve is available for this event."/>}
    </div>
    <HistoryMap key={event.event_id} event={event}/>
    {buckets.length > 0 && <div className="bucket-strip"><SectionLabel>BUCKET SNAPSHOT</SectionLabel><div className="table-scroll"><table><thead><tr><th>FROM EVENT END</th><th>BASELINE</th><th>OBSERVED</th><th>FORECAST</th><th>SURGE FORECAST</th></tr></thead><tbody>{buckets.map((bucket) => <tr key={`${bucket.time_bin}-${bucket.mins_since_end}`}><td>{formatOffset(bucket.mins_since_end)}</td><td>{Math.round(bucket.baseline)}</td><td>{bucket.actual == null ? "—" : Math.round(bucket.actual)}</td><td>{Math.round(bucket.predicted)}</td><td className={bucket.surge_predicted >= 0 ? "positive" : "negative"}>{bucket.surge_predicted >= 0 ? "+" : ""}{Math.round(bucket.surge_predicted)}</td></tr>)}</tbody></table></div></div>}
  </>;
}

function friendlyWarning(warning: string) {
  const messages: Record<string, string> = {
    low_data_event_type: "This venue and event type has limited training examples. Treat the curve as exploratory.",
    temp_outside_training: "The selected temperature is outside the model’s common training range.",
    school_holidays_unknown: "The event is after 2025; school holiday context is unavailable.",
  };
  return messages[warning] ?? warning.replaceAll("_", " ");
}

const DEFAULT_SIM_VENUE: VenueZoneId = 253;
const DEFAULT_SIM_END = "2025-10-11T22:30";

function SimulationForm({ options, result, resultError, busy, onSubmit, onReset }: { options: SimulateOptions | null; result: SimulationResponse | null; resultError: string; busy: boolean; onSubmit: (payload: { venue_zone_id: VenueZoneId; event_type: string; estimated_event_end: string; attendance: number | null; rain: string | null; temp_f: number | null }) => Promise<string | null>; onReset: () => void }) {
  const [venueId, setVenueId] = useState<VenueZoneId>(DEFAULT_SIM_VENUE);
  const [eventType, setEventType] = useState("");
  const [eventEnd, setEventEnd] = useState(DEFAULT_SIM_END);
  const [attendance, setAttendance] = useState("");
  const [rain, setRain] = useState("");
  const [temperature, setTemperature] = useState("");
  const [formError, setFormError] = useState("");
  const eventTypes = options?.event_types[String(venueId)] ?? [];

  useEffect(() => {
    if (eventTypes.length && !eventTypes.includes(eventType)) setEventType(eventTypes[0]);
  }, [eventTypes, eventType]);

  function handleReset() {
    const defaultTypes = options?.event_types[String(DEFAULT_SIM_VENUE)] ?? [];
    setVenueId(DEFAULT_SIM_VENUE);
    setEventType(defaultTypes[0] ?? "");
    setEventEnd(DEFAULT_SIM_END);
    setAttendance("");
    setRain("");
    setTemperature("");
    setFormError("");
    onReset();
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setFormError("");
    const errorMessage = await onSubmit({
      venue_zone_id: venueId,
      event_type: eventType,
      estimated_event_end: eventEnd,
      attendance: attendance.trim() ? Number(attendance) : null,
      rain: rain || null,
      temp_f: temperature.trim() ? Number(temperature) : null,
    });
    if (errorMessage) setFormError(errorMessage);
  }

  return <div className="sim-layout">
    <form className="sim-form" onSubmit={submit}>
      <div className="sim-form-intro"><span className="eyebrow"><Icon name="spark" size={14}/> SCENARIO BUILDER</span><h2>Test a what-if event.</h2><p>Set a venue and event end time. Leave any other field blank to use the backend’s default.</p></div>
      <div className="form-grid">
        <label className="field span-2"><span>VENUE</span><select value={venueId} onChange={(event) => {setVenueId(Number(event.target.value) as VenueZoneId); setFormError("");}}><option value={253}>Citi Field · Queens</option><option value={189}>Barclays Center · Brooklyn</option></select><small>Forecast covers the complete venue catchment.</small></label>
        <label className="field"><span>EVENT TYPE</span><select value={eventType} onChange={(event) => setEventType(event.target.value)} disabled={!eventTypes.length}>{eventTypes.map((type) => <option key={type} value={type}>{type.replaceAll("_", " ").replace(/\b\w/g, (character) => character.toUpperCase())}</option>)}</select></label>
        <label className="field"><span>ESTIMATED EVENT END <b>REQUIRED</b></span><input type="datetime-local" required value={eventEnd} onChange={(event) => setEventEnd(event.target.value)}/><small>Use New York local time.</small></label>
        <label className="field"><span>ATTENDANCE <em>OPTIONAL</em></span><input type="number" min="1" max={venueId === 189 ? 19000 : 42000} placeholder="Use model default" value={attendance} onChange={(event) => setAttendance(event.target.value)}/></label>
        <label className="field"><span>RAIN <em>OPTIONAL</em></span><select value={rain} onChange={(event) => setRain(event.target.value)}><option value="">Use model default</option>{(options?.rain ?? ["none", "light", "heavy"]).map((value) => <option key={value} value={value}>{value[0].toUpperCase()+value.slice(1)}</option>)}</select></label>
        <label className="field"><span>TEMPERATURE <em>OPTIONAL · °F</em></span><div className="input-suffix"><input type="number" min="0" max="105" step="0.1" placeholder="Use venue-month median" value={temperature} onChange={(event) => setTemperature(event.target.value)}/><span>°F</span></div></label>
      </div>
      {formError && <div className="inline-error" role="alert">{formError}</div>}
      <div className="sim-submit-row"><span><Icon name="info" size={15}/> Missing optional values fall back automatically.</span><div className="sim-actions"><button type="button" className="secondary-button" onClick={handleReset}>Reset</button><button type="submit" className="primary-button" disabled={busy || !eventTypes.length}>{busy ? "Running…" : "Generate forecast"}<Icon name="arrow" size={16}/></button></div></div>
    </form>
    <div className="sim-result">
      <div className="sim-result-head"><SectionLabel right={"WHAT-IF"}>SIMULATION OUTPUT</SectionLabel><span className="model-pill">PRIMARY MODEL · LIGHTGBM</span></div>
      <SimulationResultPanel result={result} busy={busy} error={resultError}/>
    </div>
  </div>;
}

function SimulationResultPanel({ result, busy, error }: { result: SimulationResponse | null; busy: boolean; error: string }) {
  const data = result;
  if (busy) return <EmptyCurve text="The model is building your scenario curve…"/>;
  if (!data && error) return <div className="sim-placeholder"><div className="inline-error">{error}</div></div>;
  if (!data) return <div className="sim-placeholder"><div className="placeholder-glyph"><Icon name="activity" size={25}/></div><h3>Your forecast will appear here</h3><p>Choose a venue, event type, and estimated end time, then generate the 8-bucket demand curve.</p><div className="placeholder-steps"><span>01 <b>Set the scenario</b></span><span>02 <b>Generate the curve</b></span><span>03 <b>Inspect surge vs. baseline</b></span></div></div>;
  const peak = Math.max(...data.buckets.map((bucket) => bucket.surge_predicted));
  const peakBucket = data.buckets.find((bucket) => bucket.surge_predicted === peak);
  return <div className="sim-result-content">
    <div className="sim-kpis"><div><small>PEAK TOTAL DEMAND</small><strong>{Math.round(Math.max(...data.buckets.map((bucket) => bucket.predicted)))}</strong><span>pickups / 15 min</span></div><div><small>MAX FORECAST SURGE</small><strong className={peak >= 0 ? "positive" : "negative"}>{peak >= 0 ? "+" : ""}{Math.round(peak)}</strong><span>{peakBucket ? formatOffset(peakBucket.mins_since_end) : "from event end"}</span></div></div>
    <DemandChart buckets={data.buckets} mode="simulated"/>
    <div className="sim-meta"><span><Icon name="calendar" size={15}/>{data.is_weekend ? "Weekend" : "Weekday"}</span><span><Icon name="cloud" size={15}/>{data.precipitation_mm === 0 ? "No rain" : `${data.precipitation_mm} mm/hr rain`}</span></div>
    {!!data.defaults_used.length && <div className="notice-box notice-default"><strong>Defaults applied</strong><span>{data.defaults_used.map((name) => name.replaceAll("_", " ")).join(" · ")}</span></div>}
    {!!data.warnings.length && <div className="notice-stack">{data.warnings.map((warning) => <div className="notice-box notice-warning" key={warning}><Icon name="info" size={16}/><span>{friendlyWarning(warning)}</span></div>)}</div>}
  </div>;
}

export default function DashboardPage() {
  const [view, setView] = useState<View>("events");
  const [venueId, setVenueId] = useState<VenueZoneId>(253);
  const [eventType, setEventType] = useState("all");
  const [venueEvents, setVenueEvents] = useState<VenueEvent[]>([]);
  const eventsRequest = useRef(0);
  const [selectedId, setSelectedId] = useState("");
  const [buckets, setBuckets] = useState<DemandBucket[]>([]);
  const [options, setOptions] = useState<SimulateOptions | null>(null);
  const [eventsLoading, setEventsLoading] = useState(true);
  const [curveLoading, setCurveLoading] = useState(false);
  const [eventsError, setEventsError] = useState("");
  const [curveError, setCurveError] = useState("");
  const [simulation, setSimulation] = useState<SimulationResponse | null>(null);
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
    } catch { setOptions(null); }
  }, []);

  const loadEvents = useCallback(async () => {
    const requestId = ++eventsRequest.current;
    setEventsLoading(true); setEventsError(""); setVenueEvents([]); setSelectedId("");
    try {
      // Historical types come from the event catalog, not simulation eligibility.
      const nextEvents = await apiGet<VenueEvent[]>(`events?venue_zone_id=${venueId}`);
      if (requestId !== eventsRequest.current) return;
      nextEvents.sort((a, b) => a.event_start.localeCompare(b.event_start));
      setVenueEvents(nextEvents);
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
    setSimulation(null);
    setSimulationError("");
    setSimulationLoading(false);
  }, []);

  const submitSimulation = useCallback(async (payload: {
    venue_zone_id: VenueZoneId;
    event_type: string;
    estimated_event_end: string;
    attendance: number | null;
    rain: string | null;
    temp_f: number | null;
  }) => {
    const requestId = ++simRequestRef.current;
    setSimulation(null);
    setSimulationError("");
    setSimulationLoading(true);
    try {
      const result = await apiPost<SimulationResponse>("simulate", payload);
      if (requestId !== simRequestRef.current) return null;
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

  function handleViewChange(nextView: View) {
    if (nextView === view) return;
    if (view === "simulate" || nextView === "simulate") resetScenarioLab();
    setView(nextView);
  }

  return <main className="dashboard-shell">
    <header className="topbar"><div className="brand"><span>SURGE<span className="brand-light">EGRESS</span></span><span className="brand-tag">DEMAND INTELLIGENCE</span></div><div className="topbar-right"><span className="topbar-date">NYC · 2025 HOLDOUT</span><div className="avatar">SE</div></div></header>
    <div className="page-wrap">
      <section className="hero-row"><div><div className="eyebrow"><span className="eyebrow-dot"/>VENUE-SCALE FORECASTING</div><h1>Know the <em>egress.</em></h1><p>Inspect held-out event performance or model a new what-if scenario across New York’s major venues.</p></div><div className="hero-note"><span>01 — 08</span><p>Eight 15-minute buckets<br/>from 30 min before to 90 min after event end.</p></div></section>
      <div className="workspace-tabs"><button className={view === "events" ? "tab-active" : ""} onClick={() => handleViewChange("events")}><span className="tab-index">01</span>Event explorer</button><button className={view === "simulate" ? "tab-active" : ""} onClick={() => handleViewChange("simulate")}><span className="tab-index">02</span>Scenario lab<span className="tab-new">WHAT-IF</span></button><button className={view === "metrics" ? "tab-active" : ""} onClick={() => handleViewChange("metrics")}><span className="tab-index">03</span>Model performance</button><span className="tab-rule"/><span className="model-tag"><i/>LIGHTGBM · PRIMARY MODEL</span></div>
      {view === "metrics" ? <MetricsPanel/> : view === "events" ? <>
        <section className="control-bar">
          <div className="venue-switch" role="group" aria-label="Venue selector"><button className={venueId === 253 ? "venue-selected" : ""} onClick={() => handleVenue(253)}><span className="venue-pip pip-citi"/>Citi Field</button><button className={venueId === 189 ? "venue-selected" : ""} onClick={() => handleVenue(189)}><span className="venue-pip pip-barclays"/>Barclays Center</button></div>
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
      </> : <section className="sim-section"><SimulationForm options={options} result={simulation} resultError={simulationError} busy={simulationLoading} onSubmit={submitSimulation} onReset={resetScenarioLab}/><div className="sim-footnote">SIMULATIONS ARE WHAT-IF ESTIMATES · NOT OBSERVED EVENTS <span>·</span> MODEL WARNINGS AND DEFAULTS ARE SHOWN WITH THE RESULT</div></section>}
      <footer className="page-footer"><span>SurgeEgress <b>·</b> EGRESS DEMAND INTELLIGENCE</span><span>BARCLAYS CENTER <i/> CITI FIELD <i/> NEW YORK CITY</span></footer>
    </div>
  </main>;
}
