"use client";

import "leaflet/dist/leaflet.css";
import type * as Leaflet from "leaflet";
import { useEffect, useMemo, useRef, useState } from "react";
import { formatCurrency, ZoneCollection, ZoneFeature } from "@/lib/showcase";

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

type DemoNightMapProps = {
  primaryZoneId: number;
  venueName: string;
  address: string;
  coordinates: { lat: number; lon: number };
  zones: DemoNightZoneMeta[];
  buckets: ScaledDemoNightBucket[];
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

function formatExitOffset(mins: number): string {
  if (mins === 0) return "8:30 PM Exit";
  return mins > 0 ? `+${mins}m post-exit` : `${mins}m pre-exit`;
}

export default function DemoNightMap({
  primaryZoneId,
  venueName,
  address,
  coordinates,
  zones,
  buckets,
  mode,
}: DemoNightMapProps) {
  const defaultIdx = useMemo(() => {
    const exitIdx = buckets.findIndex((b) => b.mins_since_exit === 0);
    return exitIdx >= 0 ? exitIdx : 0;
  }, [buckets]);

  const [features, setFeatures] = useState<ZoneFeature[] | null>(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [bucketIdx, setBucketIdx] = useState(defaultIdx);
  const [playing, setPlaying] = useState(false);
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

  useEffect(() => {
    if (!playing || buckets.length <= 1) return;
    const id = window.setInterval(() => {
      setBucketIdx((prev) => (prev >= buckets.length - 1 ? 0 : prev + 1));
    }, 950);
    return () => window.clearInterval(id);
  }, [playing, buckets.length]);

  const targetFeatures = useMemo(
    () => (features ? features.filter((f) => zoneIds.includes(f.properties.zone_id)) : []),
    [features, zoneIds],
  );
  const backgroundFeatures = useMemo(
    () => (features ? features.filter((f) => !zoneIds.includes(f.properties.zone_id)) : []),
    [features, zoneIds],
  );

  const activeBucket = buckets[bucketIdx] ?? buckets[0] ?? null;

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
      maxFare: fares.length ? Math.max(...fares) : 32,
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

  // Restyle Midtown polygons live when attendance, mode, or time bucket changes
  useEffect(() => {
    const layerGroup = targetLayerRef.current;
    if (!layerGroup || !activeBucket) return;
    const primaryFare = activeBucket.zones[String(primaryZoneId)]?.simulated_fare ?? null;

    layerGroup.eachLayer((layer) => {
      const pathLayer = layer as Leaflet.Path & { feature?: ZoneFeature };
      const feature = pathLayer.feature;
      if (!feature) return;
      const zid = feature.properties.zone_id;
      const zp = activeBucket.zones[String(zid)];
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
  }, [activeBucket, primaryZoneId, minFare, maxFare, maxCount, selectedZone, mode, zoneMetaById]);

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
  if (!features || !activeBucket) {
    return <div className="empty-curve"><p>Loading Empire State Building zone map…</p></div>;
  }

  const primaryPoint = activeBucket.zones[String(primaryZoneId)] ?? null;
  const primaryFare = primaryPoint?.simulated_fare ?? null;

  const sortedZones = [...zones].sort((a, b) => {
    const za = activeBucket.zones[String(a.zone_id)];
    const zb = activeBucket.zones[String(b.zone_id)];
    if (mode === "driver") {
      return (zb?.simulated_pickups ?? -1) - (za?.simulated_pickups ?? -1);
    }
    return (za?.simulated_fare ?? Infinity) - (zb?.simulated_fare ?? Infinity);
  });

  const cheapestSpillover = sortedZones.find((z) => z.zone_id !== primaryZoneId) ?? null;
  const cheapestPoint = cheapestSpillover
    ? activeBucket.zones[String(cheapestSpillover.zone_id)] ?? null
    : null;

  const hottestZone = sortedZones[0] ?? null;
  const hottestPoint = hottestZone ? activeBucket.zones[String(hottestZone.zone_id)] ?? null : null;

  return (
    <div className="rider-map-panel">
      {mode === "rider" && cheapestSpillover && cheapestPoint && primaryFare !== null ? (
        <div className="radar-highlight-bar">
          <div>
            <strong>
              CHEAPEST PICKUP ZONE · {activeBucket.label.toUpperCase()} ({formatExitOffset(activeBucket.mins_since_exit).toUpperCase()})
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
              TOP PICKUP VOLUME ZONE · {activeBucket.label.toUpperCase()} ({formatExitOffset(activeBucket.mins_since_exit).toUpperCase()})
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

      <div className="radar-controls">
        <button
          type="button"
          className="radar-play-btn"
          aria-label={playing ? "Pause evening timeline" : "Play evening timeline"}
          onClick={() => setPlaying((p) => !p)}
        >
          {playing ? "⏸ Pause" : "▶ Play"}
        </button>
        <div className="radar-slider-col">
          <div className="radar-slider-meta">
            <strong>
              {activeBucket.label} · {formatExitOffset(activeBucket.mins_since_exit)}
            </strong>
            <span
              className={`radar-vel-pill ${
                activeBucket.wave_intensity > 0.5
                  ? "radar-vel-up"
                  : activeBucket.wave_intensity > 0
                    ? "radar-vel-flat"
                    : "radar-vel-down"
              }`}
            >
              {activeBucket.wave_intensity > 0.5
                ? "Peak Exit Wave"
                : activeBucket.wave_intensity > 0
                  ? "Exit Wave Active"
                  : "Midtown Monday Baseline"}
            </span>
          </div>
          <input
            aria-label="Demo Night evening 15-minute bucket scrubber"
            type="range"
            min={0}
            max={Math.max(0, buckets.length - 1)}
            step={1}
            value={bucketIdx}
            onPointerDown={() => setPlaying(false)}
            onChange={(e) => {
              setPlaying(false);
              setBucketIdx(Number(e.target.value));
            }}
          />
          <div className="radar-ticks">
            <span>6:30 PM</span>
            <span>7:30 PM</span>
            <span>8:30 PM<span className="tick-end-suffix"> (Exit)</span></span>
            <span>9:30 PM</span>
            <span>10:15 PM</span>
          </div>
        </div>
      </div>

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
              const zp = activeBucket.zones[String(z.zone_id)];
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
