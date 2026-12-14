"use client";

import "leaflet/dist/leaflet.css";
import type * as Leaflet from "leaflet";
import { useEffect, useMemo, useRef, useState } from "react";
import { formatCurrency, ZoneCollection, ZoneFeature } from "@/lib/showcase";

export const DEMO_MIN_OFFSET = -60; // 7:30 PM
export const DEMO_MAX_OFFSET = 60; // 9:30 PM

export type DemoNightZoneMeta = {
  zone_id: number;
  name: string;
  role: "primary" | "spillover";
  weight: number;
  walk_note: string;
  walk_minutes: number;
  egress_share: number;
  fare_spillover_factor: number;
};

export type ScaledZonePoint = {
  zone_id: number;
  baseline_pickups: number;
  simulated_pickups: number;
  delta_pickups: number;
  baseline_fare: number;
  simulated_fare: number;
  baseline_pay: number;
  simulated_pay: number;
};

export type ScaledDemoNightBucket = {
  slot: string;
  label: string;
  mins_since_exit: number;
  wave_weight: number;
  wave_intensity: number;
  baseline_pickups: number;
  simulated_pickups: number;
  delta_pickups: number;
  baseline_fare: number;
  simulated_fare: number;
  baseline_pay: number;
  simulated_pay: number;
  zones: Record<string, ScaledZonePoint>;
};

export type InterpolatedDemoFrame = {
  minuteOffset: number;
  clockLabel: string;
  offsetLabel: string;
  waveIntensity: number;
  baseline_pickups: number;
  simulated_pickups: number;
  delta_pickups: number;
  baseline_fare: number;
  simulated_fare: number;
  baseline_pay: number;
  simulated_pay: number;
  fareVelocityPerMin: number;
  zones: Record<string, ScaledZonePoint>;
};

export function formatDemoClock(minuteOffset: number): string {
  // Anchored to 8:30 PM (20 * 60 + 30 = 1230 mins)
  const totalMins = ((1230 + Math.round(minuteOffset)) % 1440 + 1440) % 1440;
  const hh = Math.floor(totalMins / 60);
  const mm = totalMins % 60;
  const suffix = hh >= 12 ? "PM" : "AM";
  const h12 = hh % 12 || 12;
  return `${h12}:${String(mm).padStart(2, "0")} ${suffix}`;
}

export function formatDemoOffsetTag(minuteOffset: number): string {
  const m = Math.round(minuteOffset);
  if (m === 0) return "8:30 PM Exit";
  return m > 0 ? `+${m}m post-exit` : `${m}m pre-exit`;
}

export function interpolateDemoFrame(
  buckets: ScaledDemoNightBucket[],
  zones: DemoNightZoneMeta[],
  minuteOffset: number,
): InterpolatedDemoFrame {
  const clamped = Math.max(DEMO_MIN_OFFSET, Math.min(DEMO_MAX_OFFSET, minuteOffset));
  const rawIdx = (clamped - DEMO_MIN_OFFSET) / 15;
  const i0 = Math.min(buckets.length - 1, Math.max(0, Math.floor(rawIdx)));
  const i1 = Math.min(buckets.length - 1, i0 + 1);
  const alpha = i0 === i1 ? 0 : Math.max(0, Math.min(1, rawIdx - i0));
  const b0 = buckets[i0];
  const b1 = buckets[i1];
  const lerp = (a: number, b: number) => a + alpha * (b - a);

  const interpZones: Record<string, ScaledZonePoint> = {};
  for (const z of zones) {
    const k = String(z.zone_id);
    const z0 = b0.zones[k];
    const z1 = b1.zones[k];
    interpZones[k] = {
      zone_id: z.zone_id,
      baseline_pickups: lerp(z0.baseline_pickups, z1.baseline_pickups),
      simulated_pickups: lerp(z0.simulated_pickups, z1.simulated_pickups),
      delta_pickups: lerp(z0.delta_pickups, z1.delta_pickups),
      baseline_fare: lerp(z0.baseline_fare, z1.baseline_fare),
      simulated_fare: lerp(z0.simulated_fare, z1.simulated_fare),
      baseline_pay: lerp(z0.baseline_pay, z1.baseline_pay),
      simulated_pay: lerp(z0.simulated_pay, z1.simulated_pay),
    };
  }

  const simulatedFare = lerp(b0.simulated_fare, b1.simulated_fare);
  // Instantaneous 1-minute fare velocity across current 15-minute segment
  const segStart = clamped >= DEMO_MAX_OFFSET ? Math.max(0, buckets.length - 2) : i0;
  const segEnd = Math.min(buckets.length - 1, segStart + 1);
  const fareVelocityPerMin =
    segEnd > segStart ? (buckets[segEnd].simulated_fare - buckets[segStart].simulated_fare) / 15 : 0;

  return {
    minuteOffset: clamped,
    clockLabel: formatDemoClock(clamped),
    offsetLabel: formatDemoOffsetTag(clamped),
    waveIntensity: lerp(b0.wave_intensity, b1.wave_intensity),
    baseline_pickups: lerp(b0.baseline_pickups, b1.baseline_pickups),
    simulated_pickups: lerp(b0.simulated_pickups, b1.simulated_pickups),
    delta_pickups: lerp(b0.delta_pickups, b1.delta_pickups),
    baseline_fare: lerp(b0.baseline_fare, b1.baseline_fare),
    simulated_fare: simulatedFare,
    baseline_pay: lerp(b0.baseline_pay, b1.baseline_pay),
    simulated_pay: lerp(b0.simulated_pay, b1.simulated_pay),
    fareVelocityPerMin,
    zones: interpZones,
  };
}

export function DemoTimelineControls({
  minuteOffset,
  playing,
  frame,
  onTogglePlaying,
  onScrubMinute,
  ariaLabel = "Synced 1-minute Demo Night timeline scrubber",
}: {
  minuteOffset: number;
  playing: boolean;
  frame: InterpolatedDemoFrame;
  onTogglePlaying: () => void;
  onScrubMinute: (nextMinute: number) => void;
  ariaLabel?: string;
}) {
  const vel = frame.fareVelocityPerMin;
  const velocityBadge =
    vel > 0.02
      ? { text: `+$${vel.toFixed(2)}/min · Climbing`, cls: "radar-vel-up" }
      : vel < -0.02
        ? { text: `-$${Math.abs(vel).toFixed(2)}/min · Cooling down`, cls: "radar-vel-down" }
        : { text: "$0.00/min · Steady", cls: "radar-vel-flat" };

  return (
    <div className="radar-controls">
      <button
        type="button"
        className="radar-play-btn"
        aria-label={playing ? "Pause Demo Night playback" : "Play Demo Night playback"}
        onClick={onTogglePlaying}
      >
        {playing ? "⏸ Pause" : "▶ Play"}
      </button>
      <div className="radar-slider-col">
        <div className="radar-slider-meta">
          <strong>
            {frame.clockLabel} · {frame.offsetLabel}
          </strong>
          <span className={`radar-vel-pill ${velocityBadge.cls}`}>{velocityBadge.text}</span>
        </div>
        <input
          aria-label={ariaLabel}
          type="range"
          min={DEMO_MIN_OFFSET}
          max={DEMO_MAX_OFFSET}
          step={1}
          value={minuteOffset}
          onChange={(e) => onScrubMinute(Number(e.target.value))}
        />
        <div className="radar-ticks">
          <span>7:30 PM</span>
          <span>8:00 PM</span>
          <span>
            8:30 PM<span className="tick-end-suffix"> (Exit)</span>
          </span>
          <span>9:00 PM</span>
          <span>9:30 PM</span>
        </div>
      </div>
    </div>
  );
}

type DemoNightMapProps = {
  primaryZoneId: number;
  venueName: string;
  address: string;
  coordinates: { lat: number; lon: number };
  zones: DemoNightZoneMeta[];
  buckets: ScaledDemoNightBucket[];
  frame: InterpolatedDemoFrame;
  minuteOffset: number;
  playing: boolean;
  onTogglePlaying: () => void;
  onScrubMinute: (nextMinute: number) => void;
  mode: "rider" | "driver";
};

const fareColor = (fare: number | null, minFare: number, maxFare: number) => {
  if (fare === null) return "#dce2e4";
  const span = Math.max(0.5, maxFare - minFare);
  const ratio = Math.max(0, Math.min(1, (fare - minFare) / span));
  const hue = Math.round(132 - ratio * 124); // green (cheapest) -> red (highest)
  return `hsl(${hue} 66% 47%)`;
};

const demandColor = (count: number | null, maxCount: number) => {
  if (count === null) return "#dce2e4";
  const ratio = Math.max(0, Math.min(1, count / Math.max(1, maxCount)));
  const hue = Math.round(132 - ratio * 94);
  const light = Math.round(68 - ratio * 24);
  return `hsl(${hue} 72% ${light}%)`;
};

export default function DemoNightMap({
  primaryZoneId,
  venueName,
  address,
  coordinates,
  zones,
  buckets,
  frame,
  minuteOffset,
  playing,
  onTogglePlaying,
  onScrubMinute,
  mode,
}: DemoNightMapProps) {
  const [features, setFeatures] = useState<ZoneFeature[] | null>(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [selectedZone, setSelectedZone] = useState<number | null>(null);
  const [isTouchDevice, setIsTouchDevice] = useState(false);
  const [panUnlocked, setPanUnlocked] = useState(false);

  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<Leaflet.Map | null>(null);
  const targetLayerRef = useRef<Leaflet.GeoJSON<ZoneFeature["properties"]> | null>(null);

  const zoneIds = useMemo(() => zones.map((z) => z.zone_id), [zones]);
  const zoneMetaById = useMemo(
    () => Object.fromEntries(zones.map((z) => [z.zone_id, z])) as Record<number, DemoNightZoneMeta>,
    [zones],
  );

  useEffect(() => {
    if (typeof window === "undefined") return;
    const mq = window.matchMedia("(pointer: coarse)");
    const update = () => setIsTouchDevice(mq.matches);
    update();
    mq.addEventListener("change", update);
    return () => mq.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    let active = true;
    setError("");
    fetch("/maps/taxi-zones.geojson")
      .then((res) => {
        if (!res.ok) throw new Error("Taxi zone polygons could not be loaded.");
        return res.json() as Promise<ZoneCollection>;
      })
      .then((geo) => {
        if (active) setFeatures(geo.features);
      })
      .catch((err: unknown) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Taxi zone polygons could not be loaded.");
        }
      });
    return () => {
      active = false;
    };
  }, [attempt]);

  const targetFeatures = useMemo(
    () => (features ? features.filter((f) => zoneIds.includes(f.properties.zone_id)) : []),
    [features, zoneIds],
  );
  const backgroundFeatures = useMemo(
    () => (features ? features.filter((f) => !zoneIds.includes(f.properties.zone_id)) : []),
    [features, zoneIds],
  );

  const { minFare, maxFare, maxCount } = useMemo(() => {
    const fares: number[] = [];
    const counts: number[] = [];
    for (const b of buckets) {
      for (const z of Object.values(b.zones)) {
        if (Number.isFinite(z.simulated_fare) && z.simulated_fare > 0) fares.push(z.simulated_fare);
        if (Number.isFinite(z.simulated_pickups)) counts.push(z.simulated_pickups);
      }
    }
    return {
      minFare: fares.length ? Math.min(...fares) : 18,
      maxFare: fares.length ? Math.max(...fares) : 34,
      maxCount: counts.length ? Math.max(1, ...counts) : 100,
    };
  }, [buckets]);

  // Mount Leaflet map centered on Empire State Building (40.7484, -73.9857)
  useEffect(() => {
    const container = mapContainerRef.current;
    if (!features || !container) return;
    let cancelled = false;
    let mapInstance: Leaflet.Map | null = null;

    void import("leaflet").then((L) => {
      if (cancelled || !mapContainerRef.current) return;
      const map = L.map(mapContainerRef.current, {
        center: [coordinates.lat, coordinates.lon],
        zoom: 14,
        maxZoom: 16,
        scrollWheelZoom: false,
        dragging: !(typeof window !== "undefined" && window.matchMedia("(pointer: coarse)").matches),
      });
      mapInstance = map;
      mapRef.current = map;

      map.createPane("refLabelsPane");
      const refPane = map.getPane("refLabelsPane");
      if (refPane) {
        refPane.style.zIndex = "450";
        refPane.style.pointerEvents = "none";
      }

      L.tileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        {
          attribution: "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, OpenStreetMap contributors",
          maxZoom: 16,
        },
      ).addTo(map);
      L.tileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
        { maxZoom: 16, pane: "refLabelsPane" },
      ).addTo(map);

      map.createPane("venueStarPane");
      const starPane = map.getPane("venueStarPane");
      if (starPane) starPane.style.zIndex = "620";

      if (backgroundFeatures.length > 0) {
        L.geoJSON(
          { type: "FeatureCollection", features: backgroundFeatures } as ZoneCollection,
          {
            style: {
              color: "#b7c1b6",
              weight: 0.8,
              opacity: 0.7,
              fillColor: "#cbd5cb",
              fillOpacity: 0.08,
            },
          },
        ).addTo(map);
      }

      const targetLayer = L.geoJSON<ZoneFeature["properties"]>(
        { type: "FeatureCollection", features: targetFeatures } as ZoneCollection,
        {
          onEachFeature: (feature, layer) => {
            layer.on({
              mouseover: () => setSelectedZone(feature.properties.zone_id),
              click: () => setSelectedZone(feature.properties.zone_id),
            });
          },
        },
      ).addTo(map);
      targetLayerRef.current = targetLayer;

      const targetBounds = targetLayer.getBounds();
      if (targetBounds.isValid()) {
        map.fitBounds(targetBounds.pad(0.18), { animate: false, maxZoom: 14 });
      }

      const starIcon = L.divIcon({
        className: "venue-star-marker",
        html: `<span aria-hidden="true">★</span>`,
        iconSize: [28, 28],
        iconAnchor: [14, 14],
      });
      L.marker([coordinates.lat, coordinates.lon], {
        icon: starIcon,
        pane: "venueStarPane",
        title: `${venueName} · ${address} (Zone ${primaryZoneId})`,
      })
        .bindTooltip(`${venueName} · 350 Fifth Ave (Zone ${primaryZoneId})`, {
          direction: "top",
          offset: [0, -10],
        })
        .addTo(map);
    });

    return () => {
      cancelled = true;
      targetLayerRef.current = null;
      if (mapInstance) {
        mapInstance.remove();
        mapRef.current = null;
      }
    };
  }, [features, backgroundFeatures, targetFeatures, coordinates.lat, coordinates.lon, venueName, address, primaryZoneId]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (!isTouchDevice || panUnlocked) {
      map.dragging.enable();
    } else {
      map.dragging.disable();
    }
  }, [isTouchDevice, panUnlocked, features]);

  // Smooth 1-minute polygon restyle without remounting Leaflet
  useEffect(() => {
    const layerGroup = targetLayerRef.current;
    if (!layerGroup) return;
    const primaryFare = frame.zones[String(primaryZoneId)]?.simulated_fare ?? null;

    layerGroup.eachLayer((layer) => {
      const pathLayer = layer as Leaflet.Path & { feature?: ZoneFeature };
      const feature = pathLayer.feature;
      if (!feature) return;
      const zid = feature.properties.zone_id;
      const zp = frame.zones[String(zid)];
      const fare = zp?.simulated_fare ?? null;
      const count = zp?.simulated_pickups ?? null;
      const pay = zp?.simulated_pay ?? null;
      const isPrimary = zid === primaryZoneId;
      const isSelected = zid === selectedZone;

      const fillColor =
        mode === "rider"
          ? fareColor(fare, minFare, maxFare)
          : demandColor(count, maxCount);

      pathLayer.setStyle({
        fillColor,
        fillOpacity: zp ? 0.68 : 0.42,
        color: isSelected ? "#18221d" : isPrimary ? "#18221d" : "#4b6d9b",
        weight: isSelected ? 3.5 : isPrimary ? 3 : 1.75,
        dashArray: isPrimary || isSelected ? undefined : "4 3",
        opacity: 0.95,
      });

      if (isSelected && "bringToFront" in pathLayer && typeof pathLayer.bringToFront === "function") {
        pathLayer.bringToFront();
      }

      const meta = zoneMetaById[zid];
      const weightTag = meta ? ` (w=${meta.weight.toFixed(1)})` : "";
      const roleLabel = isPrimary
        ? `Primary Exit · Empire State Bldg${weightTag}`
        : `Spillover Walk Zone${weightTag}`;
      const savingsText =
        !isPrimary && fare !== null && primaryFare !== null
          ? primaryFare > fare
            ? ` · Save ${formatCurrency(primaryFare - fare)}`
            : ` · +${formatCurrency(fare - primaryFare)}`
          : "";
      const tooltipHtml = `<strong>${zid} · ${feature.properties.name}</strong><br/>${roleLabel}<br/>${formatCurrency(fare)} median fare${savingsText}<br/>${formatCurrency(pay)} driver pay · ${count !== null ? Math.round(count) : "—"} pickups/15m`;
      if (pathLayer.getTooltip()) {
        pathLayer.setTooltipContent(tooltipHtml);
      } else {
        pathLayer.bindTooltip(tooltipHtml, { sticky: true, direction: "top" });
      }
    });
  }, [frame, primaryZoneId, minFare, maxFare, maxCount, selectedZone, mode, zoneMetaById]);

  if (error) {
    return (
      <div className="inline-error">
        {error}{" "}
        <button type="button" className="ov-inline-retry" onClick={() => setAttempt((a) => a + 1)}>
          Retry
        </button>
      </div>
    );
  }
  if (!features) {
    return <div className="empty-curve"><p>Loading Empire State Building zone map…</p></div>;
  }

  const primaryPoint = frame.zones[String(primaryZoneId)] ?? null;
  const primaryFare = primaryPoint?.simulated_fare ?? null;

  const sortedZones = [...zones].sort((a, b) => {
    const za = frame.zones[String(a.zone_id)];
    const zb = frame.zones[String(b.zone_id)];
    if (mode === "driver") {
      return (zb?.simulated_pickups ?? -1) - (za?.simulated_pickups ?? -1);
    }
    return (za?.simulated_fare ?? Infinity) - (zb?.simulated_fare ?? Infinity);
  });

  const cheapestSpillover = sortedZones.find((z) => z.zone_id !== primaryZoneId) ?? null;
  const cheapestPoint = cheapestSpillover
    ? frame.zones[String(cheapestSpillover.zone_id)] ?? null
    : null;

  const hottestZone = sortedZones[0] ?? null;
  const hottestPoint = hottestZone ? frame.zones[String(hottestZone.zone_id)] ?? null : null;

  return (
    <div className="rider-map-panel">
      {mode === "rider" && cheapestSpillover && cheapestPoint && primaryFare !== null ? (
        <div className="radar-highlight-bar">
          <div>
            <strong>
              CHEAPEST PICKUP ZONE · {frame.clockLabel.toUpperCase()} ({frame.offsetLabel.toUpperCase()})
            </strong>
            <span>
              Zone {cheapestSpillover.zone_id} ({cheapestSpillover.name}):{" "}
              <b>{formatCurrency(cheapestPoint.simulated_fare)}</b> vs.{" "}
              {formatCurrency(primaryFare)} at 350 Fifth Ave (Zone {primaryZoneId})
            </span>
          </div>
          <div className="radar-highlight-right">
            <span className="radar-vel-pill radar-vel-down">
              ~{cheapestSpillover.walk_minutes} min walk
            </span>
            <strong className="positive" style={{ fontSize: 13 }}>
              {primaryFare > cheapestPoint.simulated_fare
                ? `Save ${formatCurrency(primaryFare - cheapestPoint.simulated_fare)}/trip`
                : "Lowest local median fare"}
            </strong>
          </div>
        </div>
      ) : mode === "driver" && hottestZone && hottestPoint ? (
        <div className="radar-highlight-bar">
          <div>
            <strong>
              TOP PICKUP VOLUME ZONE · {frame.clockLabel.toUpperCase()} ({frame.offsetLabel.toUpperCase()})
            </strong>
            <span>
              Zone {hottestZone.zone_id} ({hottestZone.name}):{" "}
              <b>~{Math.round(hottestPoint.simulated_pickups)} pickups/15m</b>
              {hottestPoint.delta_pickups >= 0.5
                ? ` (+${Math.round(hottestPoint.delta_pickups)} Demo Night)`
                : ""}{" "}
              · {formatCurrency(hottestPoint.simulated_pay)} median pay
            </span>
          </div>
          <span className="radar-vel-pill radar-vel-up">
            Primary curb: Zone {primaryZoneId}
          </span>
        </div>
      ) : null}

      <div className="map-canvas-shell">
        <div
          ref={mapContainerRef}
          className={`history-map-frame${isTouchDevice && !panUnlocked ? " map-touch-scroll-safe" : ""}`}
          role="region"
          aria-label="Interactive Midtown South zone map centered on the Empire State Building"
        />
        {isTouchDevice && (
          <button
            type="button"
            className={`map-pan-toggle${panUnlocked ? " map-pan-active" : ""}`}
            aria-pressed={panUnlocked}
            onClick={() => setPanUnlocked((v) => !v)}
          >
            {panUnlocked ? "Lock page scroll" : "Unlock map pan"}
          </button>
        )}
      </div>

      <DemoTimelineControls
        minuteOffset={minuteOffset}
        playing={playing}
        frame={frame}
        onTogglePlaying={onTogglePlaying}
        onScrubMinute={onScrubMinute}
        ariaLabel="Demo Night zone map 1-minute timeline scrubber"
      />

      <div className="map-legend">
        {mode === "rider" ? (
          <>
            <span style={{ background: fareColor(minFare, minFare, maxFare) }} />
            {formatCurrency(minFare)} (cheapest) <i />
            <span style={{ background: fareColor((minFare + maxFare) / 2, minFare, maxFare) }} />
            {formatCurrency((minFare + maxFare) / 2)} <i />
            <span style={{ background: fareColor(maxFare, minFare, maxFare) }} />
            {formatCurrency(maxFare)} (highest) <i />
          </>
        ) : (
          <>
            <span style={{ background: demandColor(0, maxCount) }} />0 <i />
            <span style={{ background: demandColor(maxCount / 2, maxCount) }} />
            {Math.round(maxCount / 2)} <i />
            <span style={{ background: demandColor(maxCount, maxCount) }} />
            {Math.round(maxCount)} pickups/15m <i />
          </>
        )}
        <span className="legend-zone-box legend-primary" />Empire State Exit ({primaryZoneId} · w=1.0) <i />
        <span className="legend-zone-box legend-spillover" />Spillover Zones (186 &amp; 100 · w=0.6, 170 · w=0.2)
      </div>

      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>ZONE</th>
              <th>WEIGHT</th>
              <th>WALK CONTEXT</th>
              <th>MEDIAN FARE</th>
              <th>VS. ZONE {primaryZoneId}</th>
              <th>DRIVER PAY</th>
              <th>PICKUPS / 15M</th>
            </tr>
          </thead>
          <tbody>
            {sortedZones.map((z) => {
              const zp = frame.zones[String(z.zone_id)];
              const isPrimary = z.zone_id === primaryZoneId;
              const diff = zp && primaryFare !== null ? primaryFare - zp.simulated_fare : null;
              return (
                <tr
                  key={z.zone_id}
                  style={{
                    background: selectedZone === z.zone_id ? "#f0f5e8" : undefined,
                    cursor: "pointer",
                  }}
                  onMouseEnter={() => setSelectedZone(z.zone_id)}
                  onClick={() => setSelectedZone(z.zone_id)}
                >
                  <td>
                    {z.zone_id} · {z.name}
                  </td>
                  <td>{z.weight.toFixed(1)}</td>
                  <td>{z.walk_note}</td>
                  <td>
                    <strong>{formatCurrency(zp?.simulated_fare)}</strong>
                  </td>
                  <td
                    className={
                      isPrimary
                        ? ""
                        : diff !== null && diff > 0.05
                          ? "positive"
                          : diff !== null && diff < -0.05
                            ? "negative"
                            : ""
                    }
                  >
                    {isPrimary
                      ? "Primary Exit"
                      : diff === null
                        ? "—"
                        : diff > 0.05
                          ? `Save ${formatCurrency(diff)}`
                          : diff < -0.05
                            ? `+${formatCurrency(Math.abs(diff))}`
                            : "Same"}
                  </td>
                  <td>{formatCurrency(zp?.simulated_pay)}</td>
                  <td>
                    {zp ? (
                      <>
                        {Math.round(zp.simulated_pickups)}
                        {zp.delta_pickups >= 0.5 && (
                          <span className="positive"> (+{Math.round(zp.delta_pickups)})</span>
                        )}
                      </>
                    ) : (
                      "—"
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
