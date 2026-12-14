"use client";

import "leaflet/dist/leaflet.css";
import type * as Leaflet from "leaflet";
import { useEffect, useMemo, useRef, useState } from "react";
import { DemandBucket, VENUES, VenueZoneId } from "@/lib/contracts";
import {
  computeEmpiricalZoneProfile,
  formatCurrency,
  formatMinutesOffsetClock,
  HistoryBucket,
  HistoryPayload,
  interpolateZoneValues,
  RADAR_MAX_OFFSET,
  RADAR_MIN_OFFSET,
  RADAR_MS_PER_MINUTE,
  VenueMapConfig,
  ZoneCollection,
  ZoneFeature,
} from "@/lib/showcase";

type EgressZoneMapProps = {
  venueZoneId: VenueZoneId;
  eventId?: string;
  eventEndIso: string;
  eventTitle?: string;
  mode: "rider" | "driver";
  simulatedBuckets?: DemandBucket[];
  externalHistory?: HistoryPayload | null;
};

const SPILLOVER_WALK_NOTES: Record<number, Record<number, string>> = {
  181: {
    181: "Arena Front Door (Atlantic Ave)",
    189: "4th Ave / Park Slope North (~3 min walk)",
    97: "Fort Greene / Fulton (~4 min walk)",
    25: "Boerum Hill / Atlantic W (~5 min walk)",
    106: "Gowanus / 3rd Ave (~6 min walk)",
  },
  93: {
    93: "Stadium Loop / Willets Pt",
    253: "Northern Blvd / Corona (~5 min walk)",
    57: "Flushing / Roosevelt Ave (1 LIRR/7 stop)",
  },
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
  // light sage -> rich amber/green hot-zone intensity
  const hue = Math.round(132 - ratio * 94); // 132 (cool) -> 38 (hot amber)
  const light = Math.round(68 - ratio * 24);
  return `hsl(${hue} 72% ${light}%)`;
};

export default function EgressZoneMap({
  venueZoneId,
  eventId,
  eventEndIso,
  eventTitle,
  mode,
  simulatedBuckets,
  externalHistory,
}: EgressZoneMapProps) {
  const [mapAssets, setMapAssets] = useState<{
    features: ZoneFeature[];
    history: HistoryPayload;
    venues: VenueMapConfig;
  } | null>(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [minuteOffset, setMinuteOffset] = useState(RADAR_MIN_OFFSET);
  const [playing, setPlaying] = useState(true);
  const [selectedZone, setSelectedZone] = useState<number | null>(null);
  const [isTouchDevice, setIsTouchDevice] = useState(false);
  const [panUnlocked, setPanUnlocked] = useState(false);

  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<Leaflet.Map | null>(null);
  const targetLayerRef = useRef<Leaflet.GeoJSON<ZoneFeature["properties"]> | null>(null);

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
    const loadJson = async <T,>(path: string): Promise<T> => {
      const res = await fetch(path);
      if (!res.ok) throw new Error("Zone map data could not be loaded.");
      return res.json() as Promise<T>;
    };
    Promise.all([
      loadJson<ZoneCollection>("/maps/taxi-zones.geojson"),
      externalHistory
        ? Promise.resolve(externalHistory)
        : loadJson<HistoryPayload>("/maps/history.json"),
      loadJson<VenueMapConfig>("/maps/venues.json"),
    ])
      .then(([geo, history, venues]) => {
        if (active) setMapAssets({ features: geo.features, history, venues });
      })
      .catch((err: unknown) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Zone map data could not be loaded.");
        }
      });
    return () => {
      active = false;
    };
  }, [attempt, externalHistory]);

  // Reset timeline when switching events or venues
  useEffect(() => {
    setMinuteOffset(RADAR_MIN_OFFSET);
    setPlaying(true);
    setSelectedZone(null);
  }, [eventId, venueZoneId]);

  // Auto-playing 1-minute radar loop (-30m to +75m at 4s per 30 minutes)
  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setMinuteOffset((prev) => (prev >= RADAR_MAX_OFFSET ? RADAR_MIN_OFFSET : prev + 1));
    }, RADAR_MS_PER_MINUTE);
    return () => window.clearInterval(id);
  }, [playing]);

  const cfg = mapAssets?.venues[String(venueZoneId)];
  const zones = useMemo(() => cfg?.zones ?? [venueZoneId], [cfg, venueZoneId]);

  const profile = useMemo(
    () => computeEmpiricalZoneProfile(mapAssets?.history ?? null, venueZoneId, zones),
    [mapAssets?.history, venueZoneId, zones],
  );

  // Build 8 discrete 15-minute buckets (real history OR dynamically scaled simulation)
  const buckets: HistoryBucket[] = useMemo(() => {
    if (simulatedBuckets && simulatedBuckets.length > 0) {
      return simulatedBuckets.slice(0, 8).map((sb, bi) => {
        const counts: Record<string, number | null> = {};
        const zone_fares: Record<string, number | null> = {};
        const totalPickups = Math.max(0, sb.predicted);
        const coreFare = sb.fare_predicted ?? sb.fare_baseline ?? null;
        for (const z of zones) {
          const k = String(z);
          const share = profile.sharesByZone[k]?.[bi] ?? 1 / Math.max(1, zones.length);
          const ratio = profile.fareRatiosByZone[k]?.[bi] ?? 1;
          counts[k] = Math.round(totalPickups * share);
          zone_fares[k] = coreFare !== null ? Number((coreFare * ratio).toFixed(2)) : null;
        }
        return {
          time_bin: sb.time_bin,
          mins_since_end: sb.mins_since_end,
          counts,
          zone_fares,
        };
      });
    }
    if (!eventId || !mapAssets?.history.events[eventId]) return [];
    return mapAssets.history.events[eventId].buckets;
  }, [simulatedBuckets, zones, profile, eventId, mapAssets?.history]);

  const targetFeatures = useMemo(
    () =>
      mapAssets && cfg
        ? mapAssets.features.filter((f) => cfg.zones.includes(f.properties.zone_id))
        : [],
    [mapAssets, cfg],
  );
  const backgroundFeatures = useMemo(
    () =>
      mapAssets && cfg
        ? mapAssets.features.filter((f) => !cfg.zones.includes(f.properties.zone_id))
        : [],
    [mapAssets, cfg],
  );

  const { minFare, maxFare, maxCount } = useMemo(() => {
    const fares = buckets
      .flatMap((b) => Object.values(b.zone_fares ?? {}))
      .filter((v): v is number => v !== null && v !== undefined);
    const counts = buckets
      .flatMap((b) => Object.values(b.counts))
      .filter((v): v is number => v !== null && v !== undefined);
    return {
      minFare: fares.length ? Math.min(...fares) : 15,
      maxFare: fares.length ? Math.max(...fares) : 45,
      maxCount: counts.length ? Math.max(1, ...counts) : 50,
    };
  }, [buckets]);

  const currentInterp = useMemo(
    () => interpolateZoneValues(buckets, zones, minuteOffset),
    [buckets, zones, minuteOffset],
  );
  const prevInterp = useMemo(
    () =>
      interpolateZoneValues(
        buckets,
        zones,
        minuteOffset > -30 ? minuteOffset - 1 : -30,
      ),
    [buckets, zones, minuteOffset],
  );
  const nextInterp = useMemo(
    () => interpolateZoneValues(buckets, zones, -29),
    [buckets, zones],
  );

  const coreFareNow = currentInterp.fares[String(venueZoneId)] ?? null;
  const fareVelocityPerMin = useMemo(() => {
    if (!buckets.length) return null;
    if (minuteOffset === -30) {
      const f0 = currentInterp.fares[String(venueZoneId)];
      const f1 = nextInterp.fares[String(venueZoneId)];
      return f0 !== null && f1 !== null ? f1 - f0 : null;
    }
    const fp = prevInterp.fares[String(venueZoneId)];
    return coreFareNow !== null && fp !== null ? coreFareNow - fp : null;
  }, [buckets.length, minuteOffset, coreFareNow, currentInterp.fares, prevInterp.fares, nextInterp.fares, venueZoneId]);

  // Mount / rebuild Leaflet instance only when venue or assets change
  useEffect(() => {
    const container = mapContainerRef.current;
    if (!mapAssets || !cfg || !container) return;
    let cancelled = false;
    let mapInstance: Leaflet.Map | null = null;

    void import("leaflet").then((L) => {
      if (cancelled || !mapContainerRef.current) return;
      const [lon, lat] = cfg.coordinates;
      const map = L.map(mapContainerRef.current, {
        center: [lat, lon],
        zoom: 13,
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
      L.marker([lat, lon], {
        icon: starIcon,
        pane: "venueStarPane",
        title: `${VENUES[venueZoneId].name} · Front Door Zone ${venueZoneId}`,
      })
        .bindTooltip(`${VENUES[venueZoneId].name} · Front Door (Zone ${venueZoneId})`, {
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
  }, [mapAssets, cfg, backgroundFeatures, targetFeatures, venueZoneId]);

  // Sync Leaflet dragging with touch scroll-lock toggle so vertical page scroll isn't hijacked
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (!isTouchDevice || panUnlocked) {
      map.dragging.enable();
    } else {
      map.dragging.disable();
    }
  }, [isTouchDevice, panUnlocked, mapAssets, cfg]);

  // Smooth per-minute polygon restyle without remounting Leaflet
  useEffect(() => {
    const layerGroup = targetLayerRef.current;
    if (!layerGroup) return;

    layerGroup.eachLayer((layer) => {
      const pathLayer = layer as Leaflet.Path & { feature?: ZoneFeature };
      const feature = pathLayer.feature;
      if (!feature) return;
      const zoneId = feature.properties.zone_id;
      const fare = currentInterp.fares[String(zoneId)] ?? null;
      const count = currentInterp.counts[String(zoneId)] ?? null;
      const isPrimary = zoneId === venueZoneId;
      const isSelected = zoneId === selectedZone;

      const fillColor =
        mode === "rider"
          ? fareColor(fare, minFare, maxFare)
          : demandColor(count, maxCount);
      const hasVal = mode === "rider" ? fare !== null : count !== null;

      pathLayer.setStyle({
        fillColor,
        fillOpacity: hasVal ? 0.68 : 0.42,
        color: isSelected ? "#18221d" : isPrimary ? "#18221d" : "#4b6d9b",
        weight: isSelected ? 3.5 : isPrimary ? 3 : 1.75,
        dashArray: isPrimary || isSelected ? undefined : "4 3",
        opacity: 0.95,
      });

      if (isSelected && "bringToFront" in pathLayer && typeof pathLayer.bringToFront === "function") {
        pathLayer.bringToFront();
      }

      const roleLabel = isPrimary ? "Front Door (Core)" : "Spillover Walk Zone";
      const fareText =
        fare === null
          ? "Fare unavailable"
          : mode === "driver"
            ? `${formatCurrency(fare)} est. rider fare`
            : `${formatCurrency(fare)} avg fare`;
      const savingsText =
        !isPrimary && fare !== null && coreFareNow !== null
          ? coreFareNow > fare
            ? ` · Save ${formatCurrency(coreFareNow - fare)}`
            : ` · +${formatCurrency(fare - coreFareNow)}`
          : "";
      const pickupText = count === null ? "" : `${Math.round(count)} pickups/15m`;
      const tooltipHtml = `<strong>${zoneId} · ${feature.properties.name}</strong><br/>${roleLabel}<br/>${fareText}${savingsText}${pickupText ? `<br/>${pickupText}` : ""}`;
      if (pathLayer.getTooltip()) {
        pathLayer.setTooltipContent(tooltipHtml);
      } else {
        pathLayer.bindTooltip(tooltipHtml, { sticky: true, direction: "top" });
      }
    });
  }, [currentInterp, venueZoneId, minFare, maxFare, maxCount, selectedZone, mode, coreFareNow]);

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
  if (!mapAssets || !cfg) {
    return <div className="empty-curve"><p>Loading 1-minute egress zone radar…</p></div>;
  }

  const hasZoneFares = targetFeatures.some(
    (f) => currentInterp.fares[String(f.properties.zone_id)] !== null,
  );
  const hasCounts = targetFeatures.some(
    (f) => currentInterp.counts[String(f.properties.zone_id)] !== null,
  );

  const sortedTargets = [...targetFeatures].sort((a, b) => {
    if (mode === "driver") {
      const ca = currentInterp.counts[String(a.properties.zone_id)] ?? -1;
      const cb = currentInterp.counts[String(b.properties.zone_id)] ?? -1;
      if (ca !== cb) return cb - ca;
    } else {
      const fa = currentInterp.fares[String(a.properties.zone_id)] ?? Infinity;
      const fb = currentInterp.fares[String(b.properties.zone_id)] ?? Infinity;
      if (fa !== fb) return fa - fb;
    }
    return a.properties.zone_id - b.properties.zone_id;
  });

  const cheapestSpillover = sortedTargets.find(
    (f) =>
      f.properties.zone_id !== venueZoneId &&
      currentInterp.fares[String(f.properties.zone_id)] != null,
  );
  const cheapestFare = cheapestSpillover
    ? currentInterp.fares[String(cheapestSpillover.properties.zone_id)] ?? null
    : null;
  const hottestDriverZone = sortedTargets[0] ?? null;
  const hottestCount = hottestDriverZone
    ? currentInterp.counts[String(hottestDriverZone.properties.zone_id)] ?? null
    : null;

  const velocityLabel =
    fareVelocityPerMin === null
      ? null
      : fareVelocityPerMin > 0.02
        ? { text: `+$${fareVelocityPerMin.toFixed(2)}/min · Climbing`, cls: "radar-vel-up" }
        : fareVelocityPerMin < -0.02
          ? { text: `-$${Math.abs(fareVelocityPerMin).toFixed(2)}/min · Cooling down`, cls: "radar-vel-down" }
          : { text: "$0.00/min · Steady", cls: "radar-vel-flat" };

  return (
    <div className="rider-map-panel">
      {/* Live Minute-by-Minute Highlight Banner */}
      {!buckets.length || (mode === "rider" && !hasZoneFares) || (mode === "driver" && !hasCounts) ? (
        <div className="notice-box notice-warning" role="status">
          Per-zone data for <strong>{eventTitle || VENUES[venueZoneId].name}</strong> is unavailable in <code>/maps/history.json</code>.
        </div>
      ) : mode === "rider" && cheapestSpillover && cheapestFare !== null && coreFareNow !== null ? (
        <div className="radar-highlight-bar">
          <div>
            <strong>CHEAPEST WALK ZONE · {formatMinutesOffsetClock(eventEndIso, minuteOffset).toUpperCase()}</strong>
            <span>
              Zone {cheapestSpillover.properties.zone_id} ({cheapestSpillover.properties.name}):{" "}
              <b>{formatCurrency(cheapestFare)}</b> vs. {formatCurrency(coreFareNow)} front door
            </span>
          </div>
          <div className="radar-highlight-right">
            {velocityLabel && <span className={`radar-vel-pill ${velocityLabel.cls}`}>{velocityLabel.text}</span>}
            <strong className="positive" style={{ fontSize: 13 }}>
              {coreFareNow > cheapestFare
                ? `Save ${formatCurrency(coreFareNow - cheapestFare)}/trip`
                : "Lowest local fare"}
            </strong>
          </div>
        </div>
      ) : mode === "driver" && hottestDriverZone && hottestCount !== null ? (
        <div className="radar-highlight-bar">
          <div>
            <strong>TOP STAGING ZONE · {formatMinutesOffsetClock(eventEndIso, minuteOffset).toUpperCase()}</strong>
            <span>
              Zone {hottestDriverZone.properties.zone_id} ({hottestDriverZone.properties.name}):{" "}
              <b>~{Math.round(hottestCount)} pickups/15m</b>
              {currentInterp.fares[String(hottestDriverZone.properties.zone_id)] != null
                ? ` · est. ${formatCurrency(currentInterp.fares[String(hottestDriverZone.properties.zone_id)])} rider fare`
                : ""}
            </span>
          </div>
          {velocityLabel && <span className={`radar-vel-pill ${velocityLabel.cls}`}>{velocityLabel.text}</span>}
        </div>
      ) : null}

      <div className="map-canvas-shell">
        <div
          ref={mapContainerRef}
          className={`history-map-frame${isTouchDevice && !panUnlocked ? " map-touch-scroll-safe" : ""}`}
          role="region"
          aria-label={`Interactive 1-minute egress radar map for ${VENUES[venueZoneId].name}`}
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

      {/* Radar Playback & 1-Minute Scrubber */}
      <div className="radar-controls">
        <button
          type="button"
          className="radar-play-btn"
          aria-label={playing ? "Pause egress radar" : "Play egress radar"}
          onClick={() => setPlaying((p) => !p)}
        >
          {playing ? "⏸ Pause" : "▶ Play"}
        </button>
        <div className="radar-slider-col">
          <div className="radar-slider-meta">
            <strong>{formatMinutesOffsetClock(eventEndIso, minuteOffset)}</strong>
            {velocityLabel && <span className={`radar-vel-pill ${velocityLabel.cls}`}>{velocityLabel.text}</span>}
          </div>
          <input
            aria-label="1-minute egress timeline scrubber"
            type="range"
            min={-30}
            max={75}
            step={1}
            value={minuteOffset}
            disabled={!buckets.length}
            onPointerDown={() => setPlaying(false)}
            onChange={(e) => {
              setPlaying(false);
              setMinuteOffset(Number(e.target.value));
            }}
          />
          <div className="radar-ticks">
            <span>-30m</span>
            <span>-15m</span>
            <span>0m<span className="tick-end-suffix"> (End)</span></span>
            <span>+15m</span>
            <span>+30m</span>
            <span>+45m</span>
            <span>+60m</span>
            <span>+75m</span>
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
        <span style={{ background: "#dce2e4" }} />No data <i />
        <span className="legend-zone-box legend-primary" />Front Door ({venueZoneId}) <i />
        <span className="legend-zone-box legend-spillover" />Spillover Walk Zones
      </div>

      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>ZONE</th>
              <th>WALK CONTEXT</th>
              <th>{mode === "driver" ? "EST. RIDER FARE" : "AVG FARE"}</th>
              <th>VS. FRONT DOOR</th>
              <th>PICKUPS / 15M</th>
            </tr>
          </thead>
          <tbody>
            {sortedTargets.map((f) => {
              const zid = f.properties.zone_id;
              const zFare = currentInterp.fares[String(zid)] ?? null;
              const zCount = currentInterp.counts[String(zid)] ?? null;
              const diff = zFare !== null && coreFareNow !== null ? coreFareNow - zFare : null;
              return (
                <tr
                  key={zid}
                  style={{
                    background: selectedZone === zid ? "#f0f5e8" : undefined,
                    cursor: "pointer",
                  }}
                  onMouseEnter={() => setSelectedZone(zid)}
                  onClick={() => setSelectedZone(zid)}
                >
                  <td>
                    {zid} · {f.properties.name}
                  </td>
                  <td>
                    {SPILLOVER_WALK_NOTES[venueZoneId]?.[zid] ??
                      (zid === venueZoneId ? "Front Door (Core)" : "Spillover Zone")}
                  </td>
                  <td>
                    <strong>{formatCurrency(zFare)}</strong>
                  </td>
                  <td
                    className={
                      zid === venueZoneId
                        ? ""
                        : diff !== null && diff > 0
                          ? "positive"
                          : diff !== null && diff < 0
                            ? "negative"
                            : ""
                    }
                  >
                    {zid === venueZoneId
                      ? "Front Door"
                      : diff === null
                        ? "—"
                        : diff > 0
                          ? `Save ${formatCurrency(diff)}`
                          : diff < 0
                            ? `+${formatCurrency(Math.abs(diff))}`
                            : "Same"}
                  </td>
                  <td>{zCount === null ? "—" : Math.round(zCount)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
