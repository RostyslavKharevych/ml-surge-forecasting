"use client";

import { PointerEvent, useCallback, useMemo, useRef, useState } from "react";
import { formatClock } from "@/lib/contracts";
import {
  formatCurrency,
  formatHourTick,
  formatSurgeTag,
  ShowcasePoint,
  SingleDayShowcase,
} from "@/lib/showcase";

export type ChartMode = "fare" | "demand" | "pay";

type ShowcaseChartProps = {
  showcase: SingleDayShowcase;
  mode: ChartMode;
  stagingTs?: string | null;
};

type SeriesExtractor = {
  baselineLabel: string;
  observedLabel: string;
  predictedLabel: string;
  unitSuffix: string;
  isCurrency: boolean;
  getBaseline: (p: ShowcasePoint) => number;
  getObserved: (p: ShowcasePoint) => number;
  getPredicted: (p: ShowcasePoint) => number | null;
};

export default function ShowcaseChart({
  showcase,
  mode,
  stagingTs,
}: ShowcaseChartProps) {
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const series = showcase.series;
  const ev = showcase.event;

  const extractor: SeriesExtractor = useMemo(() => {
    if (mode === "fare") {
      return {
        baselineLabel: "Clean-Week Baseline Fare ($)",
        observedLabel: "Observed Event Fare ($)",
        predictedLabel: "LightGBM Predicted Fare ($)",
        unitSuffix: "",
        isCurrency: true,
        getBaseline: (p) => p.fare_baseline ?? ev.baseline_fare,
        getObserved: (p) => p.avg_fare,
        getPredicted: (p) => p.fare_predicted ?? null,
      };
    }
    if (mode === "pay") {
      return {
        baselineLabel: "Baseline Driver Pay ($)",
        observedLabel: "Observed Driver Pay ($)",
        predictedLabel: "LightGBM Predicted Driver Pay ($)",
        unitSuffix: "/trip",
        isCurrency: true,
        getBaseline: (p) => p.pay_baseline ?? ev.baseline_driver_pay ?? p.avg_driver_pay,
        getObserved: (p) => p.avg_driver_pay,
        getPredicted: (p) => p.pay_predicted ?? null,
      };
    }
    return {
      baselineLabel: "Clean-Week Baseline Pickups",
      observedLabel: "Observed Pickups",
      predictedLabel: "LightGBM Predicted Pickups",
      unitSuffix: " pickups",
      isCurrency: false,
      getBaseline: (p) => p.baseline,
      getObserved: (p) => p.weighted_demand,
      getPredicted: (p) => p.predicted ?? null,
    };
  }, [mode, ev.baseline_fare, ev.baseline_driver_pay]);

  const W = 1040;
  const H = 340;
  const padL = 54;
  const padR = 24;
  const padT = 32;
  const padB = 36;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxY = useMemo(() => {
    if (!series.length) return 100;
    const peak = Math.max(
      10,
      ...series.map((p) =>
        Math.max(
          extractor.getObserved(p),
          extractor.getBaseline(p),
          extractor.getPredicted(p) ?? 0,
        ),
      ),
    );
    const step = extractor.isCurrency ? 10 : 25;
    return Math.ceil((peak * 1.18) / step) * step;
  }, [series, extractor]);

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
      .map(
        (p, i) =>
          `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${yAt(extractor.getBaseline(p)).toFixed(1)}`,
      )
      .join(" ");
  }, [series, xAt, yAt, extractor]);

  const observedPath = useMemo(() => {
    if (!series.length) return "";
    return series
      .map(
        (p, i) =>
          `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${yAt(extractor.getObserved(p)).toFixed(1)}`,
      )
      .join(" ");
  }, [series, xAt, yAt, extractor]);

  const observedAreaPath = useMemo(() => {
    if (!series.length) return "";
    const bottom = padT + plotH;
    return `${observedPath} L${xAt(series.length - 1).toFixed(1)},${bottom} L${xAt(0).toFixed(1)},${bottom} Z`;
  }, [observedPath, series.length, xAt, plotH]);

  const predictedSegments = useMemo(() => {
    const pts: { idx: number; val: number }[] = [];
    series.forEach((p, idx) => {
      const val = extractor.getPredicted(p);
      if (val !== null && val !== undefined) pts.push({ idx, val });
    });
    const path = pts
      .map(
        (pt, i) =>
          `${i === 0 ? "M" : "L"}${xAt(pt.idx).toFixed(1)},${yAt(pt.val).toFixed(1)}`,
      )
      .join(" ");
    return { pts, path };
  }, [series, xAt, yAt, extractor]);

  const eventBand = useMemo(() => {
    if (!series.length) return null;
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

    // Peak index within egress window (or full day) for this metric
    const winStart = Math.max(0, endIdx - 2);
    const winEnd = Math.min(series.length - 1, endIdx + 5);
    let peakIdx = winStart;
    let peakVal = -Infinity;
    for (let i = winStart; i <= winEnd; i++) {
      const v = extractor.getObserved(series[i]);
      if (v > peakVal) {
        peakVal = v;
        peakIdx = i;
      }
    }
    const stagingFloor = stagingTs ? stagingTs.slice(0, 16) : null;
    const stagingIdx = stagingFloor
      ? series.findIndex((p) => p.ts.slice(0, 16) >= stagingFloor)
      : -1;

    return { startIdx, endIdx, peakIdx, peakVal, stagingIdx };
  }, [series, ev, extractor, stagingTs]);

  // 1:1 cursor/touch-locked pointer conversion via SVG CTM inverse
  const updateHoverFromClientX = (clientX: number, clientY: number) => {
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
    updateHoverFromClientX(e.clientX, e.clientY);
  };

  const handleSvgPointerDown = (e: PointerEvent<SVGSVGElement>) => {
    updateHoverFromClientX(e.clientX, e.clientY);
  };

  const activePoint = hoverIndex !== null ? series[hoverIndex] ?? null : null;
  const xTicks = [0, 12, 24, 36, 48, 60, 72, 84, 95].filter(
    (idx) => idx < series.length,
  );

  const fmtVal = (v: number) =>
    extractor.isCurrency ? formatCurrency(v) : `${Math.round(v)}`;

  return (
    <div>
      <div className="ov-legend-inline" style={{ marginBottom: 10 }}>
        <span>
          <i className="ov-legend-dashed" /> {extractor.baselineLabel}
        </span>
        <span>
          <i style={{ background: "#628a3c" }} /> {extractor.observedLabel}
        </span>
        <span>
          <i style={{ background: "#5b89e6" }} /> {extractor.predictedLabel}
        </span>
        {mode === "demand" && eventBand && eventBand.stagingIdx >= 0 && (
          <span>
            <i style={{ background: "#d18f2b" }} /> Optimal Staging (15m pre-end)
          </span>
        )}
      </div>

      <div className="ov-chart-frame">
        <svg
          ref={svgRef}
          className="ov-timeline-svg"
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label={`${showcase.venue_name} ${ev.title} 24-hour ${mode} chart`}
          onPointerMove={handleSvgPointerMove}
          onPointerDown={handleSvgPointerDown}
          onPointerLeave={(e) => {
            if (e.pointerType !== "touch") setHoverIndex(null);
          }}
        >
          <defs>
            <linearGradient id={`obsFill-${mode}`} x1="0" x2="0" y1="0" y2="1">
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
                <line
                  x1={padL}
                  x2={W - padR}
                  y1={yPos}
                  y2={yPos}
                  className="chart-grid"
                />
                <text
                  x={padL - 9}
                  y={yPos + 4}
                  textAnchor="end"
                  className="chart-axis"
                >
                  {extractor.isCurrency ? `$${val}` : val}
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
                width={Math.max(
                  8,
                  xAt(eventBand.endIdx) - xAt(eventBand.startIdx),
                )}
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
                EVENT WINDOW · {formatClock(ev.event_start)}–
                {formatClock(ev.event_end)}
              </text>
            </g>
          )}

          {/* Optimal Staging Marker (Driver Demand view) */}
          {mode === "demand" &&
            eventBand &&
            eventBand.stagingIdx >= 0 &&
            (() => {
              const sx = xAt(eventBand.stagingIdx);
              return (
                <g pointerEvents="none">
                  <line
                    x1={sx}
                    x2={sx}
                    y1={padT + 20}
                    y2={padT + plotH}
                    stroke="#d18f2b"
                    strokeWidth="2"
                    strokeDasharray="4 3"
                  />
                  <rect
                    x={Math.max(padL, sx - 62)}
                    y={padT + plotH - 24}
                    width="124"
                    height="18"
                    rx="4"
                    fill="#d18f2b"
                  />
                  <text
                    x={Math.max(padL + 62, sx)}
                    y={padT + plotH - 11.5}
                    textAnchor="middle"
                    style={{
                      fill: "#fff",
                      fontSize: "9px",
                      fontFamily: "var(--mono)",
                      fontWeight: 700,
                    }}
                  >
                    STAGE {formatClock(series[eventBand.stagingIdx].ts)}
                  </text>
                </g>
              );
            })()}

          {/* 1. Clean-Week Baseline */}
          <path
            d={baselinePath}
            fill="none"
            stroke="#9ea89e"
            strokeWidth="1.8"
            strokeDasharray="5 5"
          />

          {/* 2. Observed Curve */}
          <path d={observedAreaPath} fill={`url(#obsFill-${mode})`} />
          <path
            d={observedPath}
            fill="none"
            stroke="#628a3c"
            strokeWidth="2.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {/* 3. LightGBM Predicted Curve (-30m to +75m) */}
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
          {eventBand &&
            (() => {
              const px = xAt(eventBand.peakIdx);
              const py = yAt(eventBand.peakVal);
              const peakPt = series[eventBand.peakIdx];
              const badgeText =
                mode === "demand"
                  ? `${formatClock(peakPt.ts)} · ${Math.round(eventBand.peakVal)} pickups · ${formatSurgeTag(ev.peak_surge_pct)}`
                  : mode === "fare"
                    ? `${formatClock(peakPt.ts)} · ${formatCurrency(eventBand.peakVal)} peak fare`
                    : `${formatClock(peakPt.ts)} · ${formatCurrency(eventBand.peakVal)} / trip`;
              const badgeW = 216;
              const badgeX = Math.max(
                padL + 6,
                Math.min(W - padR - badgeW - 4, px - badgeW / 2),
              );
              const badgeY = Math.max(padT + 20, py - 34);
              return (
                <g pointerEvents="none">
                  <circle
                    cx={px}
                    cy={py}
                    r="8"
                    fill="#628a3c"
                    fillOpacity="0.18"
                  />
                  <circle
                    cx={px}
                    cy={py}
                    r="4.5"
                    fill="#628a3c"
                    stroke="#fff"
                    strokeWidth="2"
                  />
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
                    {badgeText}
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
                cy={yAt(extractor.getBaseline(activePoint))}
                r="3.8"
                fill="#9ea89e"
                stroke="#fff"
                strokeWidth="1.6"
              />
              <circle
                cx={xAt(hoverIndex)}
                cy={yAt(extractor.getObserved(activePoint))}
                r="5"
                fill="#628a3c"
                stroke="#fff"
                strokeWidth="2"
              />
              {extractor.getPredicted(activePoint) !== null && (
                <circle
                  cx={xAt(hoverIndex)}
                  cy={yAt(extractor.getPredicted(activePoint) as number)}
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
            <text
              key={series[idx].ts}
              x={xAt(idx)}
              y={H - 10}
              textAnchor="middle"
              className="chart-axis"
            >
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
                Observed:{" "}
                <b>
                  {fmtVal(extractor.getObserved(activePoint))}
                  {extractor.unitSuffix}
                </b>
              </span>
              <span>
                Baseline:{" "}
                <b>
                  {fmtVal(extractor.getBaseline(activePoint))}
                  {extractor.unitSuffix}
                </b>
              </span>
              <span>
                LightGBM Forecast:{" "}
                <b>
                  {extractor.getPredicted(activePoint) !== null
                    ? `${fmtVal(extractor.getPredicted(activePoint) as number)}${extractor.unitSuffix}`
                    : "Outside window"}
                </b>
              </span>
              <span>
                Pickups: <b>{Math.round(activePoint.weighted_demand)}</b>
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
              Hover or tap anywhere across the 24-hour timeline to inspect exact 15-minute observed, baseline, and LightGBM forecast values.
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
