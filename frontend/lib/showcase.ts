import { useEffect, useState } from "react";
import { VenueZoneId } from "@/lib/contracts";

export type ShowcasePoint = {
  ts: string;
  weighted_demand: number;
  baseline: number;
  predicted: number | null;
  avg_fare: number;
  fare_baseline?: number | null;
  fare_predicted?: number | null;
  avg_driver_pay: number;
  pay_baseline?: number | null;
  pay_predicted?: number | null;
};

export type ShowcaseEventMeta = {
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
  baseline_driver_pay?: number | null;
  peak_driver_pay: number;
  baseline_fare: number;
  peak_fare: number;
  cooldown_ts: string;
  cooldown_fare: number;
  cooldown_drop_pct: number;
};

export type SingleDayShowcase = {
  key: string;
  label: string;
  is_holdout_2025: boolean;
  venue_zone_id: VenueZoneId;
  venue_name: string;
  date: string;
  event: ShowcaseEventMeta;
  series: ShowcasePoint[];
};

export type ShowcaseFile = {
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

export type HistoryBucket = {
  time_bin: string;
  mins_since_end: number;
  counts: Record<string, number | null>;
  zone_fares?: Record<string, number | null>;
};

export type HistoryPayload = {
  events: Record<string, { venue_zone_id: number; buckets: HistoryBucket[] }>;
};

export type ZoneFeature = GeoJSON.Feature<
  GeoJSON.Geometry,
  { zone_id: number; name: string; borough?: string }
>;
export type ZoneCollection = GeoJSON.FeatureCollection<
  GeoJSON.Geometry,
  { zone_id: number; name: string; borough?: string }
>;
export type VenueMapConfig = Record<
  string,
  { zones: number[]; coordinates: [number, number] }
>;

export const RADAR_MIN_OFFSET = -30;
export const RADAR_MAX_OFFSET = 75;
/** 4000ms per 30-minute span (~133.33ms per 1-minute step). */
export const RADAR_MS_PER_MINUTE = 4000 / 30;

export function interpolateZoneValues(
  buckets: HistoryBucket[],
  zones: number[],
  minuteOffset: number,
): { fares: Record<string, number | null>; counts: Record<string, number | null> } {
  const fares: Record<string, number | null> = {};
  const counts: Record<string, number | null> = {};
  if (!buckets.length) {
    for (const z of zones) {
      fares[String(z)] = null;
      counts[String(z)] = null;
    }
    return { fares, counts };
  }

  const clamped = Math.max(RADAR_MIN_OFFSET, Math.min(RADAR_MAX_OFFSET, minuteOffset));
  const rawIdx = (clamped - RADAR_MIN_OFFSET) / 15;
  const i0 = Math.min(buckets.length - 1, Math.max(0, Math.floor(rawIdx)));
  const i1 = Math.min(buckets.length - 1, i0 + 1);
  const alpha = i0 === i1 ? 0 : Math.max(0, Math.min(1, rawIdx - i0));
  const b0 = buckets[i0];
  const b1 = buckets[i1];

  const interp = (v0: number | null | undefined, v1: number | null | undefined) => {
    if (v0 != null && v1 != null) return v0 + alpha * (v1 - v0);
    if (v0 != null) return v0;
    if (v1 != null) return v1;
    return null;
  };

  for (const z of zones) {
    const k = String(z);
    fares[k] = interp(b0.zone_fares?.[k], b1.zone_fares?.[k]);
    counts[k] = interp(b0.counts[k], b1.counts[k]);
  }
  return { fares, counts };
}

export function formatCurrency(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `$${value.toFixed(2)}`;
}

export function formatMinutesOffsetClock(eventEndIso: string, minuteOffset: number): string {
  const [, timePart = "22:00"] = eventEndIso.split("T");
  const match = timePart.match(/^(\d{2}):(\d{2})/);
  const hh = match ? Number(match[1]) : 22;
  const mm = match ? Number(match[2]) : 0;
  const floored = Math.floor((hh * 60 + mm) / 15) * 15;
  const totalMins = ((floored + minuteOffset) % 1440 + 1440) % 1440;
  const outH = Math.floor(totalMins / 60);
  const outM = totalMins % 60;
  const suffix = outH >= 12 ? "PM" : "AM";
  const h12 = outH % 12 || 12;
  const clock = `${h12}:${String(outM).padStart(2, "0")} ${suffix}`;
  const offsetTag =
    minuteOffset === 0
      ? "Event end"
      : minuteOffset > 0
        ? `+${minuteOffset} min post-end`
        : `${minuteOffset} min pre-end`;
  return `${clock} · ${offsetTag}`;
}

export type EmpiricalZoneProfile = {
  zones: number[];
  sharesByZone: Record<string, number[]>;
  fareRatiosByZone: Record<string, number[]>;
  bestDiscountRatio: number;
  bestSpilloverZoneId: number | null;
};

export function computeEmpiricalZoneProfile(
  history: HistoryPayload | null,
  venueZoneId: VenueZoneId,
  zones: number[],
): EmpiricalZoneProfile {
  const sharesByZone: Record<string, number[]> = {};
  const fareRatiosByZone: Record<string, number[]> = {};
  const shareSums: Record<string, number[]> = {};
  const shareCounts: Record<string, number[]> = {};
  const ratioSums: Record<string, number[]> = {};
  const ratioCounts: Record<string, number[]> = {};

  for (const z of zones) {
    const k = String(z);
    sharesByZone[k] = Array(8).fill(1 / Math.max(1, zones.length));
    fareRatiosByZone[k] = Array(8).fill(1);
    shareSums[k] = Array(8).fill(0);
    shareCounts[k] = Array(8).fill(0);
    ratioSums[k] = Array(8).fill(0);
    ratioCounts[k] = Array(8).fill(0);
  }

  if (history) {
    for (const ev of Object.values(history.events)) {
      if (ev.venue_zone_id !== venueZoneId) continue;
      ev.buckets.slice(0, 8).forEach((b, bi) => {
        const totalPickups = zones.reduce(
          (acc, z) => acc + Math.max(0, b.counts[String(z)] ?? 0),
          0,
        );
        if (totalPickups > 0) {
          for (const z of zones) {
            const c = b.counts[String(z)];
            if (c !== null && c !== undefined) {
              shareSums[String(z)][bi] += c / totalPickups;
              shareCounts[String(z)][bi] += 1;
            }
          }
        }
        const coreFare = b.zone_fares?.[String(venueZoneId)];
        if (coreFare && coreFare > 0) {
          for (const z of zones) {
            const zFare = b.zone_fares?.[String(z)];
            if (zFare && zFare > 0) {
              ratioSums[String(z)][bi] += zFare / coreFare;
              ratioCounts[String(z)][bi] += 1;
            }
          }
        }
      });
    }
  }

  let bestDiscountRatio = 1;
  let bestSpilloverZoneId: number | null = null;
  for (const z of zones) {
    const k = String(z);
    for (let bi = 0; bi < 8; bi++) {
      if (shareCounts[k][bi] > 0) {
        sharesByZone[k][bi] = shareSums[k][bi] / shareCounts[k][bi];
      }
      if (z === venueZoneId) {
        fareRatiosByZone[k][bi] = 1.0;
      } else if (ratioCounts[k][bi] > 0) {
        fareRatiosByZone[k][bi] = ratioSums[k][bi] / ratioCounts[k][bi];
      }
    }
    if (z !== venueZoneId) {
      const avgRatio =
        fareRatiosByZone[k].reduce((a, b) => a + b, 0) / fareRatiosByZone[k].length;
      if (avgRatio < bestDiscountRatio) {
        bestDiscountRatio = avgRatio;
        bestSpilloverZoneId = z;
      }
    }
  }

  return {
    zones,
    sharesByZone,
    fareRatiosByZone,
    bestDiscountRatio,
    bestSpilloverZoneId,
  };
}

export function formatHourTick(ts: string): string {
  const [, timePart = "00:00"] = ts.split("T");
  const [hh, mm] = timePart.slice(0, 5).split(":").map(Number);
  if (hh === 23 && mm === 45) return "11:45 PM";
  const suffix = hh >= 12 ? "PM" : "AM";
  const h12 = hh % 12 || 12;
  return `${h12} ${suffix}`;
}

export function formatSurgeTag(pct: number): string {
  if (pct >= 1000) {
    return `${(pct / 100 + 1).toFixed(1)}×`;
  }
  return `+${pct}%`;
}

export function computeZoomedYDomain(
  values: number[],
  { isCurrency = false, intervals = 4 }: { isCurrency?: boolean; intervals?: number } = {},
): { yMin: number; yMax: number; ticks: number[] } {
  const finite = values.filter((v) => Number.isFinite(v));
  if (!finite.length) {
    const yMax = isCurrency ? 40 : 100;
    const step = yMax / intervals;
    return {
      yMin: 0,
      yMax,
      ticks: Array.from({ length: intervals + 1 }, (_, i) => Math.round(i * step)),
    };
  }
  const rawMin = Math.min(...finite);
  const rawMax = Math.max(...finite);
  const floorPad = rawMin > 0 ? Math.max(0, rawMin * 0.88) : 0;
  const floorUnit = isCurrency ? 2 : rawMin >= 20 ? 10 : rawMin >= 5 ? 5 : 1;
  const yMin = rawMin <= (isCurrency ? 1 : 3) ? 0 : Math.floor(floorPad / floorUnit) * floorUnit;

  const minSpan = isCurrency ? 4 : 8;
  const ceilPad = Math.max(yMin + minSpan, rawMax * 1.12);
  const rawStep = (ceilPad - yMin) / intervals;
  const stepUnit = rawStep >= 50 ? 10 : rawStep >= 15 ? 5 : rawStep >= 4 ? 2 : 1;
  const step = Math.max(1, Math.ceil(rawStep / stepUnit) * stepUnit);
  const yMax = yMin + step * intervals;
  const ticks = Array.from({ length: intervals + 1 }, (_, i) => yMin + i * step);
  return { yMin, yMax, ticks };
}

export type EgressWindowSummary = {
  startIdx: number;
  endIdx: number;
  winStart: number;
  winEnd: number;
  peakFareIdx: number;
  peakFarePoint: ShowcasePoint;
  peakFareBaseline: number;
  peakFareMultiplier: number;
  cooldownFarePoint: ShowcasePoint;
  cooldownDropPct: number;
  peakPayIdx: number;
  peakPayPoint: ShowcasePoint;
  peakPayBaseline: number;
  peakDemandIdx: number;
  peakDemandPoint: ShowcasePoint;
};

export function getEgressWindowSummary(showcase: SingleDayShowcase): EgressWindowSummary | null {
  const { series, event: ev } = showcase;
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

  const winStart = Math.max(0, endIdx - 2);
  const winEnd = Math.min(series.length - 1, endIdx + 5);

  let peakFareIdx = winStart;
  let peakPayIdx = winStart;
  let peakDemandIdx = winStart;
  for (let i = winStart; i <= winEnd; i++) {
    if (series[i].avg_fare > series[peakFareIdx].avg_fare) peakFareIdx = i;
    if (series[i].avg_driver_pay > series[peakPayIdx].avg_driver_pay) peakPayIdx = i;
    if (series[i].weighted_demand > series[peakDemandIdx].weighted_demand) peakDemandIdx = i;
  }

  const peakFarePoint = series[peakFareIdx];
  const peakFareBaseline = peakFarePoint.fare_baseline ?? ev.baseline_fare;
  const peakFareMultiplier = peakFarePoint.avg_fare / Math.max(0.01, peakFareBaseline);

  const coolStart = Math.min(series.length - 1, peakFareIdx + 1);
  const coolEnd = Math.min(series.length - 1, peakFareIdx + 5);
  let coolIdx = coolStart;
  for (let i = coolStart; i <= coolEnd; i++) {
    if (series[i].avg_fare < series[coolIdx].avg_fare) coolIdx = i;
  }
  const cooldownFarePoint = series[coolIdx];
  const cooldownDropPct = Math.max(
    0,
    Math.round(((peakFarePoint.avg_fare - cooldownFarePoint.avg_fare) / Math.max(0.01, peakFarePoint.avg_fare)) * 100),
  );

  const peakPayPoint = series[peakPayIdx];
  const peakPayBaseline = peakPayPoint.pay_baseline ?? ev.baseline_driver_pay ?? peakPayPoint.avg_driver_pay;
  const peakDemandPoint = series[peakDemandIdx];

  return {
    startIdx,
    endIdx,
    winStart,
    winEnd,
    peakFareIdx,
    peakFarePoint,
    peakFareBaseline,
    peakFareMultiplier,
    cooldownFarePoint,
    cooldownDropPct,
    peakPayIdx,
    peakPayPoint,
    peakPayBaseline,
    peakDemandIdx,
    peakDemandPoint,
  };
}

export function useShowcaseData() {
  const [data, setData] = useState<ShowcaseFile | null>(null);
  const [selectedKey, setSelectedKey] = useState<string>("");
  const [loadError, setLoadError] = useState("");
  const [attempt, setAttempt] = useState(0);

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
        if (active) {
          setLoadError(
            err instanceof Error ? err.message : "Could not load showcase dataset.",
          );
        }
      });
    return () => {
      active = false;
    };
  }, [attempt]);

  const activeShowcase =
    data?.showcases.find((s) => s.key === selectedKey) ??
    data?.showcases[0] ??
    null;

  return {
    data,
    activeShowcase,
    selectedKey,
    setSelectedKey,
    loadError,
    retry: () => setAttempt((a) => a + 1),
  };
}
