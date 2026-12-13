"use client";

import { PointerEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { clampAttendanceForVenue, formatClock, formatDate, VenueZoneId } from "@/lib/contracts";

type Persona = "driver" | "rider";

type ShowcasePoint = {
  ts: string;
  weighted_demand: number;
  baseline: number;
  predicted: number | null;
  avg_fare: number;
  avg_driver_pay: number;
};

type ShowcaseEventMeta = {
  event_id: string;
  title: string;
  event_type: string;
  event_start: string;
  event_end: string;
  attendance_est: number | null;
  peak_ts: string;
  peak_demand: number;
  peak_baseline: number;
  peak_surge_delta: number;
  peak_surge_pct: number;
  staging_ts: string;
  peak_driver_pay: number;
  baseline_fare: number;
  peak_fare: number;
  cooldown_ts: string;
  cooldown_fare: number;
  cooldown_drop_pct: number;
};

type SingleDayShowcase = {
  key: string;
  label: string;
  is_holdout_2025: boolean;
  venue_zone_id: VenueZoneId;
  venue_name: string;
  date: string;
  event: ShowcaseEventMeta;
  series: ShowcasePoint[];
};

type ShowcaseFile = {
  default_key: string;
  showcases: SingleDayShowcase[];
};

export type ScenarioPresetPayload = {
  venue_zone_id: VenueZoneId;
  event_type: string;
  estimated_event_end: string;
  attendance: number | null;
  rain: boolean;
};

type LandingOverviewProps = {
  onNavigateView: (view: "events" | "simulate" | "metrics") => void;
  onInspectEvent: (opts: { venueZoneId: VenueZoneId; eventType: string; eventId?: string }) => void;
  onSimulatePreset: (preset: ScenarioPresetPayload) => void;
};

const SPILLOVER_LABELS: Record<VenueZoneId, { zones: string; detail: string }> = {
  181: { zones: "Zones 25 & 106", detail: "Walk 2 blocks past Atlantic Ave to avoid core terminal queues" },
  93: { zones: "Zone 57 / LIRR", detail: "Step outside the stadium loop or ride 1 stop before hailing" },
};

function formatCurrency(value: number): string {
  return `$${value.toFixed(2)}`;
}

function formatHourTick(ts: string): string {
  const [, timePart = "00:00"] = ts.split("T");
  const [hh, mm] = timePart.slice(0, 5).split(":").map(Number);
  if (hh === 23 && mm === 45) return "11:45 PM";
  const suffix = hh >= 12 ? "PM" : "AM";
  const h12 = hh % 12 || 12;
  return `${h12} ${suffix}`;
}

function formatSurgeTag(pct: number): string {
  if (pct >= 1000) {
    return `${(pct / 100 + 1).toFixed(1)}×`;
  }
  return `+${pct}%`;
}

export default function LandingOverview({
  onNavigateView,
  onInspectEvent,
  onSimulatePreset,
}: LandingOverviewProps) {
  const [data, setData] = useState<ShowcaseFile | null>(null);
  const [selectedKey, setSelectedKey] = useState<string>("");
  const [loadError, setLoadError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [persona, setPersona] = useState<Persona>("driver");
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);

  const svgRef = useRef<SVGSVGElement | null>(null);

  useEffect(() => {
    let active = true;
    setLoadError("");
    fetch("/data/showcase_week.json", { cache: "no-store" })
      .then((res) => {
        if (!res.ok) throw new Error("Could not load showcase dataset.");
        return res.json() as Promise<ShowcaseFile>;
      })
      .then((json) => {
        if (!active) return;
        setData(json);
        setSelectedKey((prev) =>
          json.showcases.some((s) => s.key === prev)
            ? prev
            : json.default_key || json.showcases[0]?.key || "",
        );
      })
      .catch((err: unknown) => {
        if (active) setLoadError(err instanceof Error ? err.message : "Could not load showcase dataset.");
      });
    return () => {
      active = false;
    };
  }, [attempt]);

  const activeShowcase = useMemo(() => {
    if (!data?.showcases.length) return null;
    return data.showcases.find((s) => s.key === selectedKey) ?? data.showcases[0];
  }, [data, selectedKey]);

  const series = activeShowcase?.series ?? [];
  const ev = activeShowcase?.event ?? null;

  // SVG ViewBox Geometry (matches CSS aspect-ratio 1040 / 340 so no letterboxing occurs)
  const W = 1040;
  const H = 340;
  const padL = 50;
  const padR = 24;
  const padT = 30;
  const padB = 36;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxY = useMemo(() => {
    if (!series.length) return 100;
    const peak = Math.max(
      10,
      ...series.map((p) => Math.max(p.weighted_demand, p.baseline, p.predicted ?? 0)),
    );
    return Math.ceil((peak * 1.15) / 25) * 25;
  }, [series]);

  const xAt = useCallback(
    (idx: number) => {
      if (series.length <= 1) return padL;
      return padL + (idx * plotW) / (series.length - 1);
    },
    [series.length, plotW],
  );

  const yAt = useCallback(
    (val: number) => padT + plotH * (1 - val / maxY),
    [plotH, maxY],
  );

  const baselinePath = useMemo(() => {
    if (!series.length) return "";
    return series
      .map((p, i) => `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${yAt(p.baseline).toFixed(1)}`)
      .join(" ");
  }, [series, xAt, yAt]);

  const observedPath = useMemo(() => {
    if (!series.length) return "";
    return series
      .map((p, i) => `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${yAt(p.weighted_demand).toFixed(1)}`)
      .join(" ");
  }, [series, xAt, yAt]);

  const observedAreaPath = useMemo(() => {
    if (!series.length) return "";
    const bottom = padT + plotH;
    return `${observedPath} L${xAt(series.length - 1).toFixed(1)},${bottom} L${xAt(0).toFixed(1)},${bottom} Z`;
  }, [observedPath, series.length, xAt, plotH]);

  const predictedSegments = useMemo(() => {
    const pts: { idx: number; val: number }[] = [];
    series.forEach((p, idx) => {
      if (p.predicted !== null) pts.push({ idx, val: p.predicted });
    });
    const path = pts
      .map((pt, i) => `${i === 0 ? "M" : "L"}${xAt(pt.idx).toFixed(1)},${yAt(pt.val).toFixed(1)}`)
      .join(" ");
    return { pts, path };
  }, [series, xAt, yAt]);

  const eventBand = useMemo(() => {
    if (!series.length || !ev) return null;
    const startFloor = ev.event_start.slice(0, 16);
    const endFloor = ev.event_end.slice(0, 16);
    let startIdx = series.findIndex((p) => p.ts.slice(0, 16) >= startFloor);
    let endIdx = -1;
    for (let i = series.length - 1; i >= 0; i--) {
      if (series[i].ts.slice(0, 16) <= endFloor) {
        endIdx = i;
        break;
      }
    }
    if (startIdx === -1) startIdx = 0;
    if (endIdx < startIdx) endIdx = series.length - 1;
    const peakIdx = series.findIndex((p) => p.ts === ev.peak_ts);
    return {
      startIdx,
      endIdx,
      peakIdx: peakIdx === -1 ? endIdx : peakIdx,
    };
  }, [series, ev]);

  // 1:1 cursor/touch-locked pointer conversion using SVG CTM inverse
  const updateHoverFromClient = (clientX: number, clientY: number) => {
    const svg = svgRef.current;
    if (!svg || !series.length) return;
    const ctm = svg.getScreenCTM();
    let svgX: number;
    if (ctm) {
      const pt = svg.createSVGPoint();
      pt.x = clientX;
      pt.y = clientY;
      svgX = pt.matrixTransform(ctm.inverse()).x;
    } else {
      const rect = svg.getBoundingClientRect();
      if (rect.width <= 0) return;
      svgX = ((clientX - rect.left) / rect.width) * W;
    }
    const clamped = Math.max(padL, Math.min(W - padR, svgX));
    const idx = Math.round(((clamped - padL) / plotW) * (series.length - 1));
    setHoverIndex(Math.max(0, Math.min(series.length - 1, idx)));
  };

  const handleSvgPointerMove = (e: PointerEvent<SVGSVGElement>) => {
    if (e.pointerType === "touch") return;
    updateHoverFromClient(e.clientX, e.clientY);
  };

  const handleSvgPointerDown = (e: PointerEvent<SVGSVGElement>) => {
    updateHoverFromClient(e.clientX, e.clientY);
  };

  const activePoint = hoverIndex !== null ? series[hoverIndex] ?? null : null;
  const xTicks = [0, 12, 24, 36, 48, 60, 72, 84, 95].filter((idx) => idx < series.length);

  const handleInspect = () => {
    if (!activeShowcase || !ev) return;
    onInspectEvent({
      venueZoneId: activeShowcase.venue_zone_id,
      eventType: ev.event_type,
      eventId: activeShowcase.is_holdout_2025 ? ev.event_id : undefined,
    });
  };

  const handleSimulate = () => {
    if (!activeShowcase || !ev) return;
    onSimulatePreset({
      venue_zone_id: activeShowcase.venue_zone_id,
      event_type: ev.event_type,
      estimated_event_end: ev.event_end.slice(0, 16),
      attendance:
        ev.attendance_est === null
          ? null
          : clampAttendanceForVenue(activeShowcase.venue_zone_id, ev.attendance_est),
      rain: false,
    });
  };

  return (
    <div className="ov-root">
      {/* Section 1: Compact Header + Lens Switcher */}
      <section className="ov-header-bar">
        <div className="ov-header-copy">
          <h2>
            Forecast arena egress surges <em>before doors open.</em>
          </h2>
          <p>
            Advance-only 15-minute pickup forecasts built from event schedules, attendance, and weather—zero live-demand leakage.
          </p>
        </div>

        <div className="ov-lens-switch" role="group" aria-label="Persona lens switcher">
          <button
            type="button"
            aria-pressed={persona === "driver"}
            className={persona === "driver" ? "ov-lens-active" : ""}
            onClick={() => setPersona("driver")}
          >
            <strong>Rideshare Driver</strong>
            <span>Staging &amp; pay lens</span>
          </button>
          <button
            type="button"
            aria-pressed={persona === "rider"}
            className={persona === "rider" ? "ov-lens-active" : ""}
            onClick={() => setPersona("rider")}
          >
            <strong>Event-Goer (Rider)</strong>
            <span>Fare surge &amp; exit lens</span>
          </button>
        </div>
      </section>

      {/* Section 2: Single-Day 24-Hour Hero Chart + 3 Lens KPI Cards */}
      <section className="ov-stage-card">
        <div className="ov-stage-top">
          <div className="ov-showcase-pills" role="group" aria-label="24-hour event showcases">
            {(data?.showcases ?? []).map((sc) => (
              <button
                key={sc.key}
                type="button"
                className={activeShowcase?.key === sc.key ? "ov-showcase-active" : ""}
                onClick={() => {
                  setSelectedKey(sc.key);
                  setHoverIndex(null);
                }}
              >
                <span className={`venue-pip ${sc.venue_zone_id === 181 ? "pip-barclays" : "pip-citi"}`} />
                {sc.label}
              </button>
            ))}
          </div>

          <div className="ov-legend-inline">
            <span>
              <i className="ov-legend-dashed" /> Clean-Week Baseline
            </span>
            <span>
              <i style={{ background: "#628a3c" }} /> Observed Pickups
            </span>
            <span>
              <i style={{ background: "#5b89e6" }} /> LightGBM Forecast
            </span>
          </div>
        </div>

        {activeShowcase && ev && (
          <div className="ov-event-summary-line">
            <div>
              <span className="ov-event-pill-tag">{ev.event_type.replaceAll("_", " ").toUpperCase()}</span>
              <strong>{activeShowcase.venue_name} · {ev.title}</strong>
            </div>
            <span>
              {formatDate(ev.event_start)} · {formatClock(ev.event_start)}–{formatClock(ev.event_end)}
              {ev.attendance_est ? ` · ${ev.attendance_est.toLocaleString()} fans` : ""}
              {activeShowcase.is_holdout_2025 ? " · 2025 Holdout" : ""}
            </span>
          </div>
        )}

        {loadError ? (
          <div className="inline-error">
            {loadError}{" "}
            <button type="button" className="ov-inline-retry" onClick={() => setAttempt((a) => a + 1)}>
              Retry
            </button>
          </div>
        ) : !activeShowcase || !ev ? (
          <div className="empty-curve">
            <div className="empty-wave">
              <span />
              <span />
              <span />
              <span />
              <span />
              <span />
              <span />
            </div>
            <p>Loading 24-hour egress showcase…</p>
          </div>
        ) : (
          <>
            <div className="ov-chart-frame">
              <svg
                ref={svgRef}
                className="ov-timeline-svg"
                viewBox={`0 0 ${W} ${H}`}
                role="img"
                aria-label={`${activeShowcase.venue_name} ${ev.title} 24-hour demand chart`}
                onPointerMove={handleSvgPointerMove}
                onPointerDown={handleSvgPointerDown}
                onPointerLeave={(e) => {
                  if (e.pointerType !== "touch") setHoverIndex(null);
                }}
              >
                <defs>
                  <linearGradient id="ovObsFill" x1="0" x2="0" y1="0" y2="1">
                    <stop offset="0%" stopColor="#8fbd53" stopOpacity="0.28" />
                    <stop offset="100%" stopColor="#8fbd53" stopOpacity="0.01" />
                  </linearGradient>
                </defs>

                {/* Y Gridlines & Axis */}
                {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                  const yPos = padT + plotH * (1 - frac);
                  const val = Math.round(maxY * frac);
                  return (
                    <g key={frac}>
                      <line x1={padL} x2={W - padR} y1={yPos} y2={yPos} className="chart-grid" />
                      <text x={padL - 9} y={yPos + 4} textAnchor="end" className="chart-axis">
                        {val}
                      </text>
                    </g>
                  );
                })}

                {/* Subtle Shaded Event Window */}
                {eventBand && (
                  <g>
                    <rect
                      x={xAt(eventBand.startIdx)}
                      y={padT}
                      width={Math.max(8, xAt(eventBand.endIdx) - xAt(eventBand.startIdx))}
                      height={plotH}
                      fill="rgba(140, 184, 77, 0.09)"
                      stroke="rgba(112, 154, 57, 0.35)"
                      strokeWidth="1"
                      strokeDasharray="3 3"
                    />
                    <text
                      x={(xAt(eventBand.startIdx) + xAt(eventBand.endIdx)) / 2}
                      y={padT + 14}
                      textAnchor="middle"
                      className="ov-band-label"
                    >
                      EVENT WINDOW · {formatClock(ev.event_start)}–{formatClock(ev.event_end)}
                    </text>
                  </g>
                )}

                {/* 1. Clean-Week Baseline */}
                <path
                  d={baselinePath}
                  fill="none"
                  stroke="#9ea89e"
                  strokeWidth="1.8"
                  strokeDasharray="5 5"
                />

                {/* 2. Observed Pickups */}
                <path d={observedAreaPath} fill="url(#ovObsFill)" />
                <path
                  d={observedPath}
                  fill="none"
                  stroke="#628a3c"
                  strokeWidth="2.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />

                {/* 3. LightGBM Forecast Overlay (-30m to +75m) */}
                {predictedSegments.path && (
                  <>
                    <path
                      d={predictedSegments.path}
                      fill="none"
                      stroke="#5b89e6"
                      strokeWidth="3"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                    {predictedSegments.pts.map((pt) => (
                      <circle
                        key={`pred-${pt.idx}`}
                        cx={xAt(pt.idx)}
                        cy={yAt(pt.val)}
                        r="3.6"
                        fill="#fff"
                        stroke="#5b89e6"
                        strokeWidth="2"
                      />
                    ))}
                  </>
                )}

                {/* Peak Callout Pin & Badge */}
                {eventBand && (() => {
                  const px = xAt(eventBand.peakIdx);
                  const py = yAt(ev.peak_demand);
                  const badgeW = 210;
                  const badgeX = Math.max(padL + 6, Math.min(W - padR - badgeW - 4, px - badgeW / 2));
                  const badgeY = Math.max(padT + 20, py - 34);
                  return (
                    <g pointerEvents="none">
                      <circle cx={px} cy={py} r="8" fill="#628a3c" fillOpacity="0.18" />
                      <circle cx={px} cy={py} r="4.5" fill="#628a3c" stroke="#fff" strokeWidth="2" />
                      <rect
                        x={badgeX}
                        y={badgeY}
                        width={badgeW}
                        height="22"
                        rx="4"
                        fill="#18221d"
                      />
                      <text
                        x={badgeX + badgeW / 2}
                        y={badgeY + 14.5}
                        textAnchor="middle"
                        className="ov-peak-badge-text"
                      >
                        {`${formatClock(ev.peak_ts)} · ${Math.round(ev.peak_demand)} pickups · ${formatSurgeTag(ev.peak_surge_pct)}`}
                      </text>
                    </g>
                  );
                })()}

                {/* 1:1 Cursor-Locked Hover Crosshair */}
                {hoverIndex !== null && activePoint && (
                  <g pointerEvents="none">
                    <line
                      x1={xAt(hoverIndex)}
                      x2={xAt(hoverIndex)}
                      y1={padT}
                      y2={padT + plotH}
                      stroke="#18221d"
                      strokeWidth="1.2"
                      strokeDasharray="3 3"
                      strokeOpacity="0.6"
                    />
                    <circle
                      cx={xAt(hoverIndex)}
                      cy={yAt(activePoint.baseline)}
                      r="3.8"
                      fill="#9ea89e"
                      stroke="#fff"
                      strokeWidth="1.6"
                    />
                    <circle
                      cx={xAt(hoverIndex)}
                      cy={yAt(activePoint.weighted_demand)}
                      r="5"
                      fill="#628a3c"
                      stroke="#fff"
                      strokeWidth="2"
                    />
                    {activePoint.predicted !== null && (
                      <circle
                        cx={xAt(hoverIndex)}
                        cy={yAt(activePoint.predicted)}
                        r="4.6"
                        fill="#5b89e6"
                        stroke="#fff"
                        strokeWidth="2"
                      />
                    )}
                  </g>
                )}

                {/* X-Axis 24-Hour Ticks */}
                {xTicks.map((idx) => (
                  <text key={series[idx].ts} x={xAt(idx)} y={H - 10} textAnchor="middle" className="chart-axis">
                    {formatHourTick(series[idx].ts)}
                  </text>
                ))}
              </svg>

              {/* Fixed-height Hover Readout Strip */}
              <div className="ov-hover-readout">
                {activePoint ? (
                  <>
                    <span>
                      <b>{formatClock(activePoint.ts)}</b>
                    </span>
                    <span>
                      Observed: <b>{Math.round(activePoint.weighted_demand)}</b> pickups
                    </span>
                    <span>
                      Baseline: <b>{Math.round(activePoint.baseline)}</b>
                    </span>
                    <span>
                      LightGBM Forecast:{" "}
                      <b>{activePoint.predicted !== null ? Math.round(activePoint.predicted) : "Outside window"}</b>
                    </span>
                    <span>
                      Avg Fare: <b>{formatCurrency(activePoint.avg_fare)}</b>
                    </span>
                    <span>
                      Driver Pay: <b>{formatCurrency(activePoint.avg_driver_pay)}</b>
                    </span>
                  </>
                ) : (
                  <span className="ov-hover-prompt">
                    Hover anywhere across the 24-hour timeline to inspect exact 15-minute pickups, baseline, forecast, fare, and driver pay.
                  </span>
                )}
              </div>
            </div>

            {/* 3 High-Contrast Lens KPI Cards */}
            <div className="ov-lens-kpis">
              {persona === "driver" ? (
                <>
                  <article className="metric-card metric-lime">
                    <span className="metric-label">PEAK SURGE VOLUME</span>
                    <strong>+{Math.round(ev.peak_surge_delta)}</strong>
                    <span className="metric-detail">
                      extra pickups / 15m ({Math.round(ev.peak_demand)} vs {Math.round(ev.peak_baseline)} baseline)
                    </span>
                  </article>
                  <article className="metric-card">
                    <span className="metric-label">PEAK DRIVER PAY</span>
                    <strong>{formatCurrency(ev.peak_driver_pay)} / trip</strong>
                    <span className="metric-detail">
                      captured at {formatClock(ev.peak_ts)} egress surge
                    </span>
                  </article>
                  <article className="metric-card">
                    <span className="metric-label">OPTIMAL STAGING WINDOW</span>
                    <strong>{formatClock(ev.staging_ts)}</strong>
                    <span className="metric-detail">
                      arrive 15 min before peak egress ({formatClock(ev.event_end)} end)
                    </span>
                  </article>
                </>
              ) : (
                <>
                  <article className="metric-card metric-lime">
                    <span className="metric-label">EGRESS FARE SURGE</span>
                    <strong>{(ev.peak_fare / Math.max(0.01, ev.baseline_fare)).toFixed(1)}×</strong>
                    <span className="metric-detail">
                      {formatCurrency(ev.baseline_fare)} quiet avg → {formatCurrency(ev.peak_fare)} at egress
                    </span>
                  </article>
                  <article className="metric-card">
                    <span className="metric-label">COOL-DOWN DROP</span>
                    <strong>-{ev.cooldown_drop_pct}% by {formatClock(ev.cooldown_ts)}</strong>
                    <span className="metric-detail">
                      waiting past peak drops fare to {formatCurrency(ev.cooldown_fare)}
                    </span>
                  </article>
                  <article className="metric-card">
                    <span className="metric-label">SPILLOVER WALK TIP</span>
                    <strong>{SPILLOVER_LABELS[activeShowcase.venue_zone_id].zones}</strong>
                    <span className="metric-detail">
                      {SPILLOVER_LABELS[activeShowcase.venue_zone_id].detail}
                    </span>
                  </article>
                </>
              )}
            </div>

            {/* Primary CTAs */}
            <div className="ov-cta-row">
              <button type="button" className="primary-button" onClick={handleSimulate}>
                Simulate Custom Event →
              </button>
              <button type="button" className="secondary-button" onClick={handleInspect}>
                Explore 2025 Holdout Events →
              </button>
            </div>
          </>
        )}
      </section>

      {/* Section 3: Compact 3-Card App Directory */}
      <section className="ov-nav-grid">
        <button type="button" className="ov-nav-card" onClick={() => onNavigateView("events")}>
          <span className="tab-index">01</span>
          <strong>Event Explorer</strong>
          <p>Inspect all 99 held-out July–December 2025 events with observed vs. LightGBM curves and interactive taxi-zone choropleths.</p>
          <span>Explore Events →</span>
        </button>
        <button type="button" className="ov-nav-card" onClick={() => onNavigateView("simulate")}>
          <span className="tab-index">02</span>
          <strong>Scenario Lab</strong>
          <p>Model any hypothetical concert or game by venue, end time, attendance, and rain conditions with instant 8-bucket curves.</p>
          <span>Open Scenario Lab →</span>
        </button>
        <button type="button" className="ov-nav-card" onClick={() => onNavigateView("metrics")}>
          <span className="tab-index">03</span>
          <strong>Model Performance</strong>
          <p>33.3% RMSE reduction over zero-surge baseline on held-out 2025 events, backed by TreeSHAP feature attribution.</p>
          <span>View Benchmarks →</span>
        </button>
      </section>
    </div>
  );
}
