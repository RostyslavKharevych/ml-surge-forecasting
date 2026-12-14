"use client";

import { PointerEvent, useCallback, useMemo, useRef, useState } from "react";
import { formatClock } from "@/lib/contracts";
import {
  computeZoomedYDomain,
  formatCurrency,
  formatHourTick,
  formatSurgeTag,
  getEgressWindowSummary,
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

  const { yMin, yMax, ticks: yTicks } = useMemo(() => {
    const allVals: number[] = [];
    for (const p of series) {
      allVals.push(extractor.getObserved(p), extractor.getBaseline(p));
      const pred = extractor.getPredicted(p);
      if (pred !== null && pred !== undefined) allVals.push(pred);
    }
    return computeZoomedYDomain(allVals, { isCurrency: extractor.isCurrency, intervals: 4 });
  }, [series, extractor]);

  const xAt = useCallback(
    (idx: number) => {
      if (series.length <= 1) return padL;
      return padL + (idx * plotW) / (series.length - 1);
    },
    [series.length, plotW],
  );

  const yAt = useCallback(
    (val: number) => {
      const span = Math.max(1e-6, yMax - yMin);
      return padT + plotH * (1 - (val - yMin) / span);
    },
    [plotH, yMin, yMax],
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
    const summary = getEgressWindowSummary(showcase);
    if (!summary) return null;

    const peakIdx =
      mode === "fare"
        ? summary.peakFareIdx
        : mode === "pay"
          ? summary.peakPayIdx
          : summary.peakDemandIdx;
    const peakVal = extractor.getObserved(series[peakIdx]);
    const stagingFloor = stagingTs ? stagingTs.slice(0, 16) : null;
    const stagingIdx = stagingFloor
      ? series.findIndex((p) => p.ts.slice(0, 16) >= stagingFloor)
      : -1;

    return {
      startIdx: summary.startIdx,
      endIdx: summary.endIdx,
      peakIdx,
      peakVal,
      stagingIdx,
    };
  }, [showcase, series, mode, extractor, stagingTs]);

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
          {yTicks.map((val) => {
            const yPos = yAt(val);
            return (
              <g key={val}>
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

          {/* Optimal Staging Marker (Driver Demand view — subtle line at rest, pill only on hover) */}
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
                  {hoverIndex !== null && (
                    <>
                      <rect
                        x={Math.max(padL, Math.min(W - padR - 124, sx - 62))}
                        y={padT + plotH - 24}
                        width="124"
                        height="18"
                        rx="4"
                        fill="#d18f2b"
                      />
                      <text
                        x={Math.max(padL + 62, Math.min(W - padR - 62, sx))}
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
                    </>
                  )}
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

          {/* Subtle Peak Marker Dot (tooltip pill hidden at rest, shown dynamically on hover) */}
          {eventBand && (
            <g pointerEvents="none">
              <circle
                cx={xAt(eventBand.peakIdx)}
                cy={yAt(eventBand.peakVal)}
                r="7"
                fill="#628a3c"
                fillOpacity="0.16"
              />
              <circle
                cx={xAt(eventBand.peakIdx)}
                cy={yAt(eventBand.peakVal)}
                r="4"
                fill="#628a3c"
                stroke="#fff"
                strokeWidth="1.8"
              />
            </g>
          )}

          {/* 1:1 Cursor-Locked Hover Crosshair & Dynamic Tooltip Pill */}
          {hoverIndex !== null &&
            activePoint &&
            (() => {
              const hx = xAt(hoverIndex);
              const obsVal = extractor.getObserved(activePoint);
              const hy = yAt(obsVal);
              const isPeak = eventBand !== null && hoverIndex === eventBand.peakIdx;
              const isStage =
                mode === "demand" &&
                eventBand !== null &&
                hoverIndex === eventBand.stagingIdx;
              const pillText =
                mode === "demand"
                  ? isPeak
                    ? `${formatClock(activePoint.ts)} · ${Math.round(obsVal)} pickups · ${formatSurgeTag(ev.peak_surge_pct)}`
                    : isStage
                      ? `${formatClock(activePoint.ts)} · ${Math.round(obsVal)} pickups · STAGE`
                      : `${formatClock(activePoint.ts)} · ${Math.round(obsVal)} pickups`
                  : mode === "fare"
                    ? `${formatClock(activePoint.ts)} · ${formatCurrency(obsVal)}${isPeak ? " peak fare" : " fare"}`
                    : `${formatClock(activePoint.ts)} · ${formatCurrency(obsVal)}/trip${isPeak ? " peak" : ""}`;
              const pillW = Math.max(152, Math.round(pillText.length * 6.5 + 22));
              const pillX = Math.max(
                padL + 6,
                Math.min(W - padR - pillW - 4, hx - pillW / 2),
              );
              const pillY = hy - 34 < padT + 18 ? Math.min(padT + plotH - 26, hy + 14) : hy - 34;

              return (
                <g pointerEvents="none">
                  <line
                    x1={hx}
                    x2={hx}
                    y1={padT}
                    y2={padT + plotH}
                    stroke="#18221d"
                    strokeWidth="1.2"
                    strokeDasharray="3 3"
                    strokeOpacity="0.6"
                  />
                  <circle
                    cx={hx}
                    cy={yAt(extractor.getBaseline(activePoint))}
                    r="3.8"
                    fill="#9ea89e"
                    stroke="#fff"
                    strokeWidth="1.6"
                  />
                  <circle
                    cx={hx}
                    cy={hy}
                    r="5"
                    fill="#628a3c"
                    stroke="#fff"
                    strokeWidth="2"
                  />
                  {extractor.getPredicted(activePoint) !== null && (
                    <circle
                      cx={hx}
                      cy={yAt(extractor.getPredicted(activePoint) as number)}
                      r="4.6"
                      fill="#5b89e6"
                      stroke="#fff"
                      strokeWidth="2"
                    />
                  )}
                  <rect
                    x={pillX}
                    y={pillY}
                    width={pillW}
                    height="22"
                    rx="4"
                    fill="#18221d"
                  />
                  <text
                    x={pillX + pillW / 2}
                    y={pillY + 14.5}
                    textAnchor="middle"
                    className="ov-peak-badge-text"
                  >
                    {pillText}
                  </text>
                </g>
              );
            })()}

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
