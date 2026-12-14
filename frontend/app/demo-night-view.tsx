"use client";

import { PointerEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import rawDemoNightData from "@/src/data/demo_night_egress.json";
import { computeZoomedYDomain, formatCurrency, RADAR_MS_PER_MINUTE } from "@/lib/showcase";
import DemoNightMap, {
  DEMO_MAX_OFFSET,
  DEMO_MIN_OFFSET,
  DemoNightZoneMeta,
  DemoTimelineControls,
  interpolateDemoFrame,
  InterpolatedDemoFrame,
  ScaledDemoNightBucket,
  ScaledZonePoint,
} from "./demo-night-map";

type RawZoneBucket = {
  weight: number;
  baseline_pickups: number;
  simulated_pickups_250: number;
  delta_pickups_250: number;
  baseline_median_fare: number;
  simulated_median_fare_250: number;
  baseline_median_driver_pay: number;
  simulated_median_driver_pay_250: number;
  sample_trips: number;
};

type RawDemoNightData = {
  meta: {
    event_name: string;
    venue_name: string;
    address: string;
    primary_zone_id: number;
    primary_zone_name: string;
    coordinates: { lat: number; lon: number };
    tlc_source_month: string;
    tlc_source_file: string;
    monday_dates: string[];
    monday_count: number;
    total_clean_evening_trips: number;
    window_label: string;
    exit_slot: string;
    exit_label: string;
    badge: string;
  };
  simulation_model: {
    reference_attendance: number;
    min_attendance: number;
    max_attendance: number;
    step_attendance: number;
    trips_per_attendee: number;
    peak_fare_surge_at_ref: number;
    driver_pay_passthrough: number;
  };
  zones: DemoNightZoneMeta[];
  buckets: {
    slot: string;
    label: string;
    mins_since_exit: number;
    wave_weight: number;
    wave_intensity: number;
    baseline_pickups: number;
    simulated_pickups_250: number;
    delta_pickups_250: number;
    baseline_median_fare: number;
    simulated_median_fare_250: number;
    baseline_median_driver_pay: number;
    simulated_median_driver_pay_250: number;
    zones: Record<string, RawZoneBucket>;
  }[];
};

type DemoLens = "rider" | "driver";
type CurveMetric = "demand" | "fare" | "pay";

const DEMO_DATA = rawDemoNightData as RawDemoNightData;

function DemoNightCurveChart({
  buckets,
  zones,
  metric,
  lens,
  minuteOffset,
  syncedFrame,
  onScrubMinute,
}: {
  buckets: ScaledDemoNightBucket[];
  zones: DemoNightZoneMeta[];
  metric: CurveMetric;
  lens: DemoLens;
  minuteOffset: number;
  syncedFrame: InterpolatedDemoFrame;
  onScrubMinute: (nextMinute: number) => void;
}) {
  const [hoverMinute, setHoverMinute] = useState<number | null>(null);
  const [dragging, setDragging] = useState(false);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const isCurrency = metric !== "demand";
  const lineColor =
    metric === "fare" ? "#d18f2b" : metric === "pay" ? "#628a3c" : "#5b89e6";
  const simLabel =
    metric === "fare"
      ? "Demo Night Simulated Fare ($)"
      : metric === "pay"
        ? "Demo Night Simulated Driver Pay ($)"
        : "Demo Night Simulated Pickups";
  const baseLabel =
    metric === "fare"
      ? "Dec Monday TLC Baseline Fare ($)"
      : metric === "pay"
        ? "Dec Monday TLC Baseline Pay ($)"
        : "Dec Monday TLC Baseline Pickups";
  const unitSuffix = metric === "pay" ? "/trip" : metric === "demand" ? " pickups" : "";

  const getBase = useCallback(
    (b: { baseline_fare: number; baseline_pay: number; baseline_pickups: number }) =>
      metric === "fare" ? b.baseline_fare : metric === "pay" ? b.baseline_pay : b.baseline_pickups,
    [metric],
  );
  const getSim = useCallback(
    (b: { simulated_fare: number; simulated_pay: number; simulated_pickups: number }) =>
      metric === "fare" ? b.simulated_fare : metric === "pay" ? b.simulated_pay : b.simulated_pickups,
    [metric],
  );

  const W = 960;
  const H = 310;
  const padL = 56;
  const padR = 22;
  const padT = 30;
  const padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const minuteSpan = DEMO_MAX_OFFSET - DEMO_MIN_OFFSET; // 120 mins (7:30 PM - 9:30 PM)

  const { yMin, yMax, ticks: yTicks } = useMemo(() => {
    const vals = buckets.flatMap((b) => [getBase(b), getSim(b)]);
    return computeZoomedYDomain(vals, { isCurrency, intervals: 4 });
  }, [buckets, getBase, getSim, isCurrency]);

  const xAtIdx = useCallback(
    (idx: number) => padL + (buckets.length <= 1 ? 0 : (idx * plotW) / (buckets.length - 1)),
    [buckets.length, plotW],
  );
  const xAtMinute = useCallback(
    (min: number) => {
      const clamped = Math.max(DEMO_MIN_OFFSET, Math.min(DEMO_MAX_OFFSET, min));
      return padL + ((clamped - DEMO_MIN_OFFSET) / minuteSpan) * plotW;
    },
    [minuteSpan, plotW],
  );
  const yAt = useCallback(
    (val: number) => {
      const span = Math.max(1e-6, yMax - yMin);
      return padT + plotH * (1 - (val - yMin) / span);
    },
    [plotH, yMin, yMax],
  );

  const basePath = useMemo(
    () =>
      buckets
        .map((b, i) => `${i === 0 ? "M" : "L"}${xAtIdx(i).toFixed(1)},${yAt(getBase(b)).toFixed(1)}`)
        .join(" "),
    [buckets, xAtIdx, yAt, getBase],
  );
  const simPath = useMemo(
    () =>
      buckets
        .map((b, i) => `${i === 0 ? "M" : "L"}${xAtIdx(i).toFixed(1)},${yAt(getSim(b)).toFixed(1)}`)
        .join(" "),
    [buckets, xAtIdx, yAt, getSim],
  );
  const bandPath = useMemo(() => {
    if (buckets.length < 2) return "";
    const topPts = buckets.map(
      (b, i) => `${i === 0 ? "M" : "L"}${xAtIdx(i).toFixed(1)},${yAt(getSim(b)).toFixed(1)}`,
    );
    const botPts = [...buckets]
      .reverse()
      .map((b, ri) => {
        const i = buckets.length - 1 - ri;
        return `L${xAtIdx(i).toFixed(1)},${yAt(getBase(b)).toFixed(1)}`;
      });
    return `${topPts.join(" ")} ${botPts.join(" ")} Z`;
  }, [buckets, xAtIdx, yAt, getBase, getSim]);

  const exitIdx = useMemo(() => buckets.findIndex((b) => b.mins_since_exit === 0), [buckets]);
  const stageIdx = useMemo(() => buckets.findIndex((b) => b.mins_since_exit === -15), [buckets]);
  const waveStartIdx = useMemo(() => buckets.findIndex((b) => b.wave_weight > 0), [buckets]);
  const waveEndIdx = useMemo(() => {
    let last = -1;
    buckets.forEach((b, i) => {
      if (b.wave_weight > 0) last = i;
    });
    return last;
  }, [buckets]);

  const clientToMinute = (clientX: number, clientY: number): number | null => {
    const svg = svgRef.current;
    if (!svg) return null;
    const ctm = svg.getScreenCTM();
    let svgX: number;
    if (ctm) {
      const pt = svg.createSVGPoint();
      pt.x = clientX;
      pt.y = clientY;
      svgX = pt.matrixTransform(ctm.inverse()).x;
    } else {
      const rect = svg.getBoundingClientRect();
      if (rect.width <= 0) return null;
      svgX = ((clientX - rect.left) / rect.width) * W;
    }
    const clamped = Math.max(padL, Math.min(W - padR, svgX));
    const ratio = (clamped - padL) / plotW;
    return Math.round(DEMO_MIN_OFFSET + ratio * minuteSpan);
  };

  const handlePointerDown = (e: PointerEvent<SVGSVGElement>) => {
    const min = clientToMinute(e.clientX, e.clientY);
    if (min === null) return;
    setDragging(true);
    setHoverMinute(null);
    onScrubMinute(min);
  };

  const handlePointerMove = (e: PointerEvent<SVGSVGElement>) => {
    const min = clientToMinute(e.clientX, e.clientY);
    if (min === null) return;
    if (dragging) {
      onScrubMinute(min);
      return;
    }
    if (e.pointerType === "touch") return;
    setHoverMinute(min);
  };

  const handlePointerUp = () => {
    if (dragging) setDragging(false);
  };

  // Active cursor displays mouse hover preview if hovering, otherwise the live synced playhead!
  const activeFrame = useMemo(() => {
    if (hoverMinute !== null && !dragging) {
      return interpolateDemoFrame(buckets, zones, hoverMinute);
    }
    return syncedFrame;
  }, [hoverMinute, dragging, buckets, zones, syncedFrame]);

  const activeMinute = hoverMinute !== null && !dragging ? hoverMinute : minuteOffset;
  const fmtVal = (v: number) => (isCurrency ? formatCurrency(v) : `${Math.round(v)}`);
  const gradId = `demoBand-${metric}`;

  const cursorX = xAtMinute(activeMinute);
  const cursorSim = getSim(activeFrame);
  const cursorBase = getBase(activeFrame);
  const cursorDiff = cursorSim - cursorBase;
  const diffText = isCurrency
    ? `${cursorDiff >= 0 ? "+" : "-"}${formatCurrency(Math.abs(cursorDiff))}`
    : `${cursorDiff >= 0 ? "+" : ""}${Math.round(cursorDiff)}`;
  const row1 = `Demo Night: ${fmtVal(cursorSim)}${unitSuffix} (${diffText})`;
  const row2 = `Dec Mon Baseline: ${fmtVal(cursorBase)}${unitSuffix}`;
  const tipW = Math.max(230, Math.round(Math.max(row1.length, row2.length) * 6.5 + 38));
  const tipH = 66;
  const placeLeft = cursorX + 14 + tipW > W - padR;
  const tipX = placeLeft ? Math.max(padL + 4, cursorX - tipW - 14) : cursorX + 14;
  const tipY = padT + 20;

  return (
    <div>
      <div className="ov-legend-inline" style={{ marginBottom: 10 }}>
        <span>
          <i className="ov-legend-dashed" /> {baseLabel}
        </span>
        <span>
          <i style={{ background: lineColor }} /> {simLabel}
        </span>
        {lens === "driver" && stageIdx >= 0 && (
          <span>
            <i style={{ background: "#d18f2b" }} /> Optimal Staging (8:15 PM)
          </span>
        )}
      </div>

      <div className="ov-chart-frame">
        <svg
          ref={svgRef}
          className="ov-timeline-svg"
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label={`Midtown South Zone 164 7:30 PM to 9:30 PM ${metric} curve synced with playback`}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onPointerLeave={(e) => {
            setDragging(false);
            if (e.pointerType !== "touch") setHoverMinute(null);
          }}
        >
          <defs>
            <linearGradient id={gradId} x1="0" x2="0" y1="0" y2="1">
              <stop offset="0%" stopColor={lineColor} stopOpacity="0.28" />
              <stop offset="100%" stopColor={lineColor} stopOpacity="0.04" />
            </linearGradient>
          </defs>

          {yTicks.map((val) => {
            const yPos = yAt(val);
            return (
              <g key={val}>
                <line x1={padL} x2={W - padR} y1={yPos} y2={yPos} className="chart-grid" />
                <text x={padL - 9} y={yPos + 4} textAnchor="end" className="chart-axis">
                  {isCurrency ? `$${val}` : val}
                </text>
              </g>
            );
          })}

          {waveStartIdx >= 0 && waveEndIdx >= waveStartIdx && (
            <g>
              <rect
                x={xAtIdx(waveStartIdx)}
                y={padT}
                width={Math.max(12, xAtIdx(waveEndIdx) - xAtIdx(waveStartIdx))}
                height={plotH}
                fill="rgba(140, 184, 77, 0.09)"
                stroke="rgba(112, 154, 57, 0.35)"
                strokeWidth="1"
                strokeDasharray="3 3"
              />
              <text
                x={(xAtIdx(waveStartIdx) + xAtIdx(waveEndIdx)) / 2}
                y={padT + 14}
                textAnchor="middle"
                className="ov-band-label"
              >
                DEMO NIGHT EXIT WAVE · 8:15 PM–9:30 PM
              </text>
            </g>
          )}

          {exitIdx >= 0 && (
            <g pointerEvents="none">
              <line
                x1={xAtIdx(exitIdx)}
                x2={xAtIdx(exitIdx)}
                y1={padT + 18}
                y2={padT + plotH}
                stroke="#243128"
                strokeWidth="1.4"
                strokeDasharray="4 3"
                strokeOpacity="0.55"
              />
              <text
                x={xAtIdx(exitIdx) + 5}
                y={padT + plotH - 8}
                fill="#546458"
                style={{ fontSize: "9px", fontFamily: "var(--mono)", fontWeight: 700 }}
              >
                8:30 PM EXIT
              </text>
            </g>
          )}

          {lens === "driver" && stageIdx >= 0 && (
            <line
              x1={xAtIdx(stageIdx)}
              x2={xAtIdx(stageIdx)}
              y1={padT + 18}
              y2={padT + plotH}
              stroke="#d18f2b"
              strokeWidth="2"
              strokeDasharray="4 3"
              pointerEvents="none"
            />
          )}

          {bandPath && <path d={bandPath} fill={`url(#${gradId})`} />}
          {basePath && (
            <path
              d={basePath}
              fill="none"
              stroke="#9ea89e"
              strokeWidth="2"
              strokeDasharray="5 5"
            />
          )}
          {simPath && (
            <path
              d={simPath}
              fill="none"
              stroke={lineColor}
              strokeWidth="3"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          {buckets.map((b, i) => {
            const cx = xAtIdx(i);
            return (
              <g key={b.slot}>
                <circle
                  cx={cx}
                  cy={yAt(getBase(b))}
                  r={3}
                  fill="#9ea89e"
                  stroke="#fff"
                  strokeWidth="1.4"
                />
                <circle
                  cx={cx}
                  cy={yAt(getSim(b))}
                  r={4}
                  fill="#fff"
                  stroke={lineColor}
                  strokeWidth="2.1"
                />
                <text x={cx} y={H - 11} textAnchor="middle" className="chart-axis">
                  {b.label}
                </text>
              </g>
            );
          })}

          {/* Synced 1-minute playhead cursor & live tooltip */}
          <g pointerEvents="none">
            <line
              x1={cursorX}
              x2={cursorX}
              y1={padT}
              y2={padT + plotH}
              stroke="#18221d"
              strokeWidth="1.4"
              strokeDasharray="3 3"
              strokeOpacity="0.65"
            />
            <circle
              cx={cursorX}
              cy={yAt(cursorBase)}
              r="4.5"
              fill="#9ea89e"
              stroke="#fff"
              strokeWidth="1.8"
            />
            <circle
              cx={cursorX}
              cy={yAt(cursorSim)}
              r="6"
              fill={lineColor}
              stroke="#fff"
              strokeWidth="2.2"
            />
            <rect
              x={tipX}
              y={tipY}
              width={tipW}
              height={tipH}
              rx="6"
              fill="#18221d"
              fillOpacity="0.94"
            />
            <text
              x={tipX + 12}
              y={tipY + 17}
              fill="#a8b8aa"
              style={{ fontSize: "9.5px", fontFamily: "var(--mono)" }}
            >
              {`${activeFrame.clockLabel} · ${activeFrame.offsetLabel}`}
            </text>
            <circle cx={tipX + 16} cy={tipY + 33} r="3.5" fill={lineColor} />
            <text
              x={tipX + 26}
              y={tipY + 36.5}
              fill="#eef3ee"
              style={{ fontSize: "10.5px", fontFamily: "var(--mono)" }}
            >
              {row1}
            </text>
            <circle cx={tipX + 16} cy={tipY + 52} r="3.5" fill="#9ea89e" />
            <text
              x={tipX + 26}
              y={tipY + 55.5}
              fill="#eef3ee"
              style={{ fontSize: "10.5px", fontFamily: "var(--mono)" }}
            >
              {row2}
            </text>
          </g>
        </svg>

        <div className="ov-hover-readout">
          <span>
            <b>{activeFrame.clockLabel}</b>{" "}
            <small>({activeFrame.offsetLabel})</small>
          </span>
          <span>
            Pickups: <b>{Math.round(activeFrame.simulated_pickups)}</b>{" "}
            <small>(base {Math.round(activeFrame.baseline_pickups)})</small>
          </span>
          <span>
            Median Fare: <b>{formatCurrency(activeFrame.simulated_fare)}</b>{" "}
            <small>(base {formatCurrency(activeFrame.baseline_fare)})</small>
          </span>
          <span>
            Driver Pay: <b>{formatCurrency(activeFrame.simulated_pay)}</b>{" "}
            <small>(base {formatCurrency(activeFrame.baseline_pay)})</small>
          </span>
        </div>
      </div>
    </div>
  );
}

export default function DemoNightView() {
  const { meta, simulation_model: sim, zones } = DEMO_DATA;
  const [lens, setLens] = useState<DemoLens>("rider");
  const [metric, setMetric] = useState<CurveMetric>("fare");
  const [attendance, setAttendance] = useState<number>(sim.reference_attendance);
  const [minuteOffset, setMinuteOffset] = useState<number>(DEMO_MIN_OFFSET);
  const [playing, setPlaying] = useState<boolean>(true);

  // Synced auto-play loop across 7:30 PM – 9:30 PM (4s per 30-minute span, 1-minute steps)
  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setMinuteOffset((prev) => (prev >= DEMO_MAX_OFFSET ? DEMO_MIN_OFFSET : prev + 1));
    }, RADAR_MS_PER_MINUTE);
    return () => window.clearInterval(id);
  }, [playing]);

  const handleTogglePlaying = useCallback(() => {
    setPlaying((p) => !p);
  }, []);

  const handleScrubMinute = useCallback((nextMinute: number) => {
    setPlaying(false);
    setMinuteOffset(Math.max(DEMO_MIN_OFFSET, Math.min(DEMO_MAX_OFFSET, Math.round(nextMinute))));
  }, []);

  const handleLensChange = (nextLens: DemoLens) => {
    setLens(nextLens);
    if (nextLens === "rider") {
      setMetric("fare");
    } else if (metric === "fare") {
      setMetric("demand");
    }
  };

  const scale = attendance / sim.reference_attendance;
  const estimatedRideshareTrips = Math.round(attendance * sim.trips_per_attendee);

  const scaledBuckets: ScaledDemoNightBucket[] = useMemo(() => {
    return DEMO_DATA.buckets.map((b) => {
      const scaledZones: Record<string, ScaledZonePoint> = {};
      for (const zMeta of zones) {
        const key = String(zMeta.zone_id);
        const zRaw = b.zones[key];
        const deltaPickups = zRaw.delta_pickups_250 * scale;
        const simPickups = zRaw.baseline_pickups + deltaPickups;
        const fareSurgePct =
          sim.peak_fare_surge_at_ref *
          b.wave_intensity *
          scale *
          zMeta.fare_spillover_factor;
        const simFare = zRaw.baseline_median_fare * (1 + fareSurgePct);
        const simPay =
          zRaw.baseline_median_driver_pay +
          (simFare - zRaw.baseline_median_fare) * sim.driver_pay_passthrough;

        scaledZones[key] = {
          zone_id: zMeta.zone_id,
          baseline_pickups: zRaw.baseline_pickups,
          simulated_pickups: Number(simPickups.toFixed(1)),
          delta_pickups: Number(deltaPickups.toFixed(1)),
          baseline_fare: zRaw.baseline_median_fare,
          simulated_fare: Number(simFare.toFixed(2)),
          baseline_pay: zRaw.baseline_median_driver_pay,
          simulated_pay: Number(simPay.toFixed(2)),
        };
      }

      const primary = scaledZones[String(meta.primary_zone_id)];
      return {
        slot: b.slot,
        label: b.label,
        mins_since_exit: b.mins_since_exit,
        wave_weight: b.wave_weight,
        wave_intensity: b.wave_intensity,
        baseline_pickups: primary.baseline_pickups,
        simulated_pickups: primary.simulated_pickups,
        delta_pickups: primary.delta_pickups,
        baseline_fare: primary.baseline_fare,
        simulated_fare: primary.simulated_fare,
        baseline_pay: primary.baseline_pay,
        simulated_pay: primary.simulated_pay,
        zones: scaledZones,
      };
    });
  }, [scale, sim.peak_fare_surge_at_ref, sim.driver_pay_passthrough, zones, meta.primary_zone_id]);

  // Smooth 1-minute interpolated frame synced across chart, KPIs readout, and Leaflet map
  const syncedFrame = useMemo(
    () => interpolateDemoFrame(scaledBuckets, zones, minuteOffset),
    [scaledBuckets, zones, minuteOffset],
  );

  // Compute exit-window KPIs across 8:15 PM – 9:30 PM
  const kpis = useMemo(() => {
    const exitWindow = scaledBuckets.filter(
      (b) => b.mins_since_exit >= -15 && b.mins_since_exit <= 60,
    );
    const source = exitWindow.length ? exitWindow : scaledBuckets;

    const peakFareBucket = source.reduce((best, cur) =>
      cur.simulated_fare > best.simulated_fare ? cur : best,
    );
    const peakPayBucket = source.reduce((best, cur) =>
      cur.simulated_pay > best.simulated_pay ? cur : best,
    );
    const peakDemandBucket = source.reduce((best, cur) =>
      cur.simulated_pickups > best.simulated_pickups ? cur : best,
    );

    const peakFareIdx = scaledBuckets.findIndex((b) => b.slot === peakFareBucket.slot);
    const coolCandidates = scaledBuckets.slice(
      Math.min(scaledBuckets.length - 1, peakFareIdx + 1),
      scaledBuckets.length,
    );
    const coolBucket = coolCandidates.length
      ? coolCandidates.reduce((best, cur) =>
          cur.simulated_fare < best.simulated_fare ? cur : best,
        )
      : peakFareBucket;

    const cooldownDropPct = Math.max(
      0,
      Math.round(
        ((peakFareBucket.simulated_fare - coolBucket.simulated_fare) /
          Math.max(0.01, peakFareBucket.simulated_fare)) *
          100,
      ),
    );

    const primaryAtPeak = peakFareBucket.zones[String(meta.primary_zone_id)];
    const spilloverCandidates = zones
      .filter((z) => z.zone_id !== meta.primary_zone_id)
      .map((z) => ({
        meta: z,
        point: peakFareBucket.zones[String(z.zone_id)],
      }))
      .sort((a, b) => a.point.simulated_fare - b.point.simulated_fare);

    const bestWalk = spilloverCandidates[0];
    const bestWalkSavings =
      primaryAtPeak && bestWalk
        ? primaryAtPeak.simulated_fare - bestWalk.point.simulated_fare
        : 0;

    return {
      peakFareBucket,
      peakFareMultiplier:
        peakFareBucket.simulated_fare / Math.max(0.01, peakFareBucket.baseline_fare),
      peakPayBucket,
      peakDemandBucket,
      coolBucket,
      cooldownDropPct,
      bestWalk,
      bestWalkSavings,
    };
  }, [scaledBuckets, zones, meta.primary_zone_id]);

  return (
    <div className="ov-root">
      <section className="ov-header-bar">
        <div className="ov-header-copy">
          <div className="demo-special-badge">
            <span className="eyebrow-dot" />
            <span>{meta.badge}</span>
          </div>
          <h2>
            Empire State Building <em>egress.</em>
          </h2>
          <p>
            {meta.event_name} · {meta.address} (TLC Zone {meta.primary_zone_id} —{" "}
            {meta.primary_zone_name}). Real {meta.tlc_source_month} Monday evening NYC TLC HVFHV
            baseline ({meta.window_label}) overlaid with an interactive {meta.exit_label} exit wave.
          </p>
        </div>

        <div className="ov-lens-switch" role="group" aria-label="Demo Night perspective toggle">
          <button
            type="button"
            aria-pressed={lens === "rider"}
            className={lens === "rider" ? "ov-lens-active" : ""}
            onClick={() => handleLensChange("rider")}
          >
            <strong>Rider Lens</strong>
            <span>Median fare &amp; walk savings</span>
          </button>
          <button
            type="button"
            aria-pressed={lens === "driver"}
            className={lens === "driver" ? "ov-lens-active" : ""}
            onClick={() => handleLensChange("driver")}
          >
            <strong>Driver Lens</strong>
            <span>Pickup volume &amp; driver pay</span>
          </button>
        </div>
      </section>

      <section className="ov-stage-card">
        <div className="ov-stage-top">
          <div className="demo-controls-row">
            <div className="attendance-field demo-attendance-card">
              <div className="attendance-head">
                <label htmlFor="demo-night-attendance">DEMO NIGHT ATTENDANCE</label>
                <div className="attendance-readout" aria-live="polite">
                  <strong>{attendance.toLocaleString()} attendees</strong>
                  <span>~{estimatedRideshareTrips} FHV rides</span>
                </div>
              </div>
              <input
                id="demo-night-attendance"
                className="attendance-range demo-attendance-range"
                type="range"
                min={sim.min_attendance}
                max={sim.max_attendance}
                step={sim.step_attendance}
                value={attendance}
                onChange={(e) => setAttendance(Number(e.target.value))}
              />
              <div className="attendance-scale">
                <span>{sim.min_attendance}</span>
                <button
                  type="button"
                  className="attendance-typical-btn"
                  onClick={() => setAttendance(sim.reference_attendance)}
                >
                  Tonight&apos;s Est: {sim.reference_attendance}
                </button>
                <span>{sim.max_attendance} max</span>
              </div>
            </div>

            <div className="demo-metric-col">
              <span className="demo-metric-label">15-MIN CURVE METRIC · ZONE {meta.primary_zone_id}</span>
              <div className="sim-persona-toggle explorer-metric-toggle" role="group" aria-label="Demo Night curve metric">
                <button
                  type="button"
                  aria-pressed={metric === "demand"}
                  className={metric === "demand" ? "sim-persona-active" : ""}
                  onClick={() => setMetric("demand")}
                >
                  Pickups / 15m
                </button>
                <button
                  type="button"
                  aria-pressed={metric === "fare"}
                  className={metric === "fare" ? "sim-persona-active" : ""}
                  onClick={() => setMetric("fare")}
                >
                  Median Fare ($)
                </button>
                <button
                  type="button"
                  aria-pressed={metric === "pay"}
                  className={metric === "pay" ? "sim-persona-active" : ""}
                  onClick={() => setMetric("pay")}
                >
                  Driver Pay ($)
                </button>
              </div>
            </div>
          </div>
        </div>

        <DemoNightCurveChart
          buckets={scaledBuckets}
          zones={zones}
          metric={metric}
          lens={lens}
          minuteOffset={minuteOffset}
          syncedFrame={syncedFrame}
          onScrubMinute={handleScrubMinute}
        />

        <DemoTimelineControls
          minuteOffset={minuteOffset}
          playing={playing}
          frame={syncedFrame}
          onTogglePlaying={handleTogglePlaying}
          onScrubMinute={handleScrubMinute}
          ariaLabel="Synced 1-minute Demo Night chart and map scrubber"
        />

        {lens === "rider" ? (
          <div className="ov-lens-kpis">
            <article className="metric-card metric-lime">
              <span className="metric-label">PEAK MEDIAN FARE · ZONE {meta.primary_zone_id}</span>
              <strong>
                {kpis.peakFareMultiplier.toFixed(2)}× ·{" "}
                {formatCurrency(kpis.peakFareBucket.simulated_fare)}
              </strong>
              <span className="metric-detail">
                {formatCurrency(kpis.peakFareBucket.baseline_fare)} Dec Mon baseline →{" "}
                {formatCurrency(kpis.peakFareBucket.simulated_fare)} at {kpis.peakFareBucket.label}
              </span>
            </article>
            <article className="metric-card">
              <span className="metric-label">COOL-DOWN DROP WINDOW</span>
              <strong>
                -{kpis.cooldownDropPct}% by {kpis.coolBucket.label}
              </strong>
              <span className="metric-detail">
                waiting past {kpis.peakFareBucket.label} drops median fare to{" "}
                {formatCurrency(kpis.coolBucket.simulated_fare)}
              </span>
            </article>
            <article className="metric-card">
              <span className="metric-label">CHEAPEST WALK ZONE AT PEAK</span>
              <strong>
                {kpis.bestWalk
                  ? `Zone ${kpis.bestWalk.meta.zone_id} · ${
                      kpis.bestWalkSavings > 0.05
                        ? `Save ${formatCurrency(kpis.bestWalkSavings)}`
                        : formatCurrency(kpis.bestWalk.point.simulated_fare)
                    }`
                  : "—"}
              </strong>
              <span className="metric-detail">
                {kpis.bestWalk
                  ? `${kpis.bestWalk.meta.name} (${formatCurrency(kpis.bestWalk.point.simulated_fare)} vs. ${formatCurrency(kpis.peakFareBucket.simulated_fare)} front door)`
                  : "Adjacent Midtown spillover"}
              </span>
            </article>
          </div>
        ) : (
          <div className="ov-lens-kpis">
            <article className="metric-card metric-lime">
              <span className="metric-label">PEAK MEDIAN DRIVER PAY</span>
              <strong>{formatCurrency(kpis.peakPayBucket.simulated_pay)} / trip</strong>
              <span className="metric-detail">
                up from {formatCurrency(kpis.peakPayBucket.baseline_pay)} Dec Mon baseline at{" "}
                {kpis.peakPayBucket.label}
              </span>
            </article>
            <article className="metric-card">
              <span className="metric-label">PEAK ZONE {meta.primary_zone_id} DEMAND</span>
              <strong>{Math.round(kpis.peakDemandBucket.simulated_pickups)} pickups/15m</strong>
              <span className="metric-detail">
                +{Math.round(kpis.peakDemandBucket.delta_pickups)} Demo Night lift above{" "}
                {Math.round(kpis.peakDemandBucket.baseline_pickups)} baseline
              </span>
            </article>
            <article className="metric-card">
              <span className="metric-label">OPTIMAL STAGING WINDOW</span>
              <strong>8:15 PM</strong>
              <span className="metric-detail">
                stage 15 min before {meta.exit_label} exit wave along 34th St / 5th Ave
              </span>
            </article>
          </div>
        )}
      </section>

      <section className="ov-stage-card">
        <div className="section-label">
          <span>MIDTOWN SOUTH PICKUP ZONE MAP · EMPIRE STATE BUILDING</span>
          <span className="section-label-right">
            {lens === "rider" ? "CHEAPEST WALK ZONES VS. ZONE 164" : "15-MIN PICKUP VOLUME & PAY"}
          </span>
        </div>

        <DemoNightMap
          primaryZoneId={meta.primary_zone_id}
          venueName={meta.venue_name}
          address={meta.address}
          coordinates={meta.coordinates}
          zones={zones}
          buckets={scaledBuckets}
          frame={syncedFrame}
          minuteOffset={minuteOffset}
          playing={playing}
          onTogglePlaying={handleTogglePlaying}
          onScrubMinute={handleScrubMinute}
          mode={lens}
        />

        <div className="demo-footnote">
          <strong>Methodology:</strong> Historical Monday evening baseline computed from{" "}
          <code>{meta.tlc_source_file}</code> ({meta.monday_count} December Mondays:{" "}
          {meta.monday_dates.join(", ")}; {meta.total_clean_evening_trips.toLocaleString()} clean
          HVFHV trips across Zones 164 [w=1.0], 186 [w=0.6], 100 [w=0.6], and 170 [w=0.2],{" "}
          {meta.window_label}). The {meta.exit_label} Demo Night exit wave is a standalone
          client-side simulation layered on top of real Midtown TLC baselines and does not modify
          the Barclays Center / Citi Field LightGBM production pipeline.
        </div>
      </section>
    </div>
  );
}
