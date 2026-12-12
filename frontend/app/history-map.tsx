"use client";

import "leaflet/dist/leaflet.css";
import type * as Leaflet from "leaflet";
import { useEffect, useMemo, useRef, useState } from "react";
import { VenueEvent, VENUES } from "@/lib/contracts";
import {
  formatMinutesOffsetClock,
  HistoryPayload,
  interpolateZoneValues,
  RADAR_MAX_OFFSET,
  RADAR_MIN_OFFSET,
  RADAR_MS_PER_MINUTE,
  VenueMapConfig,
  ZoneCollection,
  ZoneFeature,
} from "@/lib/showcase";

const color = (count: number | null, max: number) =>
  count === null ? "#dce2e4" : `hsl(${120 - (120 * count) / Math.max(1, max)} 65% 48%)`;

const ESRI_LIGHT_GRAY_BASE_URL =
  "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}";
const ESRI_LIGHT_GRAY_REF_URL =
  "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}";
const ESRI_ATTRIBUTION = "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, OpenStreetMap contributors";

export default function HistoryMap({ event }: { event: VenueEvent }) {
  const [data, setData] = useState<{
    features: ZoneFeature[];
    history: HistoryPayload;
    venues: VenueMapConfig;
  } | null>(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [minuteOffset, setMinuteOffset] = useState(RADAR_MIN_OFFSET);
  const [playing, setPlaying] = useState(true);
  const [selected, setSelected] = useState<number | null>(null);
  const [isTouchDevice, setIsTouchDevice] = useState(false);
  const [panUnlocked, setPanUnlocked] = useState(false);

  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const leafletRef = useRef<typeof Leaflet | null>(null);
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
      const response = await fetch(path);
      if (!response.ok) throw new Error("Historical map data could not be loaded.");
      return response.json() as Promise<T>;
    };
    Promise.all([
      loadJson<ZoneCollection>("/maps/taxi-zones.geojson"),
      loadJson<HistoryPayload>("/maps/history.json"),
      loadJson<VenueMapConfig>("/maps/venues.json"),
    ])
      .then(([geo, history, venues]) => {
        if (active) setData({ features: geo.features, history, venues });
      })
      .catch((err: unknown) => {
        if (active) setError(err instanceof Error ? err.message : "Historical map data could not be loaded.");
      });
    return () => {
      active = false;
    };
  }, [attempt]);

  useEffect(() => {
    setMinuteOffset(RADAR_MIN_OFFSET);
    setPlaying(true);
    setSelected(null);
  }, [event.event_id]);

  // Auto-playing 1-minute radar loop (-30m to +75m at 4s per 30 minutes)
  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setMinuteOffset((prev) => (prev >= RADAR_MAX_OFFSET ? RADAR_MIN_OFFSET : prev + 1));
    }, RADAR_MS_PER_MINUTE);
    return () => window.clearInterval(id);
  }, [playing]);

  const cfg = data?.venues[String(event.venue_zone_id)];
  const zones = useMemo(() => cfg?.zones ?? [event.venue_zone_id], [cfg, event.venue_zone_id]);
  const targetFeatures = useMemo(
    () => (data && cfg ? data.features.filter((feature) => cfg.zones.includes(feature.properties.zone_id)) : []),
    [data, cfg],
  );
  const backgroundFeatures = useMemo(
    () => (data && cfg ? data.features.filter((feature) => !cfg.zones.includes(feature.properties.zone_id)) : []),
    [data, cfg],
  );
  const buckets = useMemo(
    () => data?.history.events[event.event_id]?.buckets ?? [],
    [data?.history, event.event_id],
  );
  const values = useMemo(
    () => buckets.flatMap((bucket) => Object.values(bucket.counts)).filter((n): n is number => n !== null),
    [buckets],
  );
  // Fixed across this event's full window so identical colors mean identical counts.
  const max = Math.max(1, ...values);

  const currentInterp = useMemo(
    () => interpolateZoneValues(buckets, zones, minuteOffset),
    [buckets, zones, minuteOffset],
  );
  const prevInterp = useMemo(
    () => interpolateZoneValues(buckets, zones, Math.max(RADAR_MIN_OFFSET, minuteOffset - 1)),
    [buckets, zones, minuteOffset],
  );
  const nextInterp = useMemo(
    () => interpolateZoneValues(buckets, zones, RADAR_MIN_OFFSET + 1),
    [buckets, zones],
  );

  const primaryCountNow = currentInterp.counts[String(event.venue_zone_id)] ?? null;
  const pickupVelocityPerMin = useMemo(() => {
    if (!buckets.length) return null;
    if (minuteOffset === RADAR_MIN_OFFSET) {
      const c0 = currentInterp.counts[String(event.venue_zone_id)];
      const c1 = nextInterp.counts[String(event.venue_zone_id)];
      return c0 !== null && c1 !== null ? c1 - c0 : null;
    }
    const cp = prevInterp.counts[String(event.venue_zone_id)];
    return primaryCountNow !== null && cp !== null ? primaryCountNow - cp : null;
  }, [buckets.length, minuteOffset, primaryCountNow, currentInterp.counts, prevInterp.counts, nextInterp.counts, event.venue_zone_id]);

  const eventEndIso =
    buckets.find((b) => b.mins_since_end === 0)?.time_bin ?? event.event_end;

  useEffect(() => {
    const container = mapContainerRef.current;
    if (!data || !cfg || !container) return;
    let cancelled = false;
    let mapInstance: Leaflet.Map | null = null;

    void import("leaflet").then((L) => {
      if (cancelled || !mapContainerRef.current) return;
      leafletRef.current = L;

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

      L.tileLayer(ESRI_LIGHT_GRAY_BASE_URL, {
        attribution: ESRI_ATTRIBUTION,
        maxZoom: 16,
      }).addTo(map);
      L.tileLayer(ESRI_LIGHT_GRAY_REF_URL, {
        maxZoom: 16,
        pane: "refLabelsPane",
      }).addTo(map);

      map.createPane("venueStarPane");
      const starPane = map.getPane("venueStarPane");
      if (starPane) {
        starPane.style.zIndex = "620";
      }

      if (backgroundFeatures.length > 0) {
        const bgCollection: ZoneCollection = { type: "FeatureCollection", features: backgroundFeatures };
        L.geoJSON(bgCollection, {
          style: {
            color: "#b7c1b6",
            weight: 0.8,
            opacity: 0.7,
            fillColor: "#cbd5cb",
            fillOpacity: 0.08,
          },
          onEachFeature: (feature, layer) => {
            const props = feature.properties;
            layer.bindTooltip(`${props.zone_id} · ${props.name}${props.borough ? ` (${props.borough})` : ""}`, {
              sticky: true,
              direction: "top",
            });
          },
        }).addTo(map);
      }

      const targetCollection: ZoneCollection = { type: "FeatureCollection", features: targetFeatures };
      const targetLayer = L.geoJSON<ZoneFeature["properties"]>(targetCollection, {
        onEachFeature: (feature, layer) => {
          layer.on({
            mouseover: () => setSelected(feature.properties.zone_id),
            click: () => setSelected(feature.properties.zone_id),
          });
        },
      }).addTo(map);
      targetLayerRef.current = targetLayer;

      const targetBounds = targetLayer.getBounds();
      if (targetBounds.isValid()) {
        map.fitBounds(targetBounds.pad(0.18), { animate: false, maxZoom: 14 });
      }

      const venueName = VENUES[event.venue_zone_id].name;
      const starIcon = L.divIcon({
        className: "venue-star-marker",
        html: `<span aria-hidden="true">★</span>`,
        iconSize: [28, 28],
        iconAnchor: [14, 14],
      });
      L.marker([lat, lon], {
        icon: starIcon,
        pane: "venueStarPane",
        keyboard: true,
        title: `${venueName} · Primary Zone ${event.venue_zone_id}`,
      })
        .bindTooltip(`${venueName} · Primary Zone ${event.venue_zone_id}`, {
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
  }, [data, cfg, backgroundFeatures, targetFeatures, event.venue_zone_id]);

  // Sync Leaflet dragging with touch scroll-lock toggle so vertical page scroll isn't hijacked
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (!isTouchDevice || panUnlocked) {
      map.dragging.enable();
    } else {
      map.dragging.disable();
    }
  }, [isTouchDevice, panUnlocked, data, cfg]);

  // Smooth per-minute polygon restyle without remounting Leaflet
  useEffect(() => {
    const layerGroup = targetLayerRef.current;
    if (!layerGroup) return;

    layerGroup.eachLayer((layer) => {
      const pathLayer = layer as Leaflet.Path & { feature?: ZoneFeature };
      const feature = pathLayer.feature;
      if (!feature) return;
      const zoneId = feature.properties.zone_id;
      const zoneCount = currentInterp.counts[String(zoneId)] ?? null;
      const isPrimary = zoneId === event.venue_zone_id;
      const isSelected = zoneId === selected;

      pathLayer.setStyle({
        fillColor: color(zoneCount, max),
        fillOpacity: zoneCount === null ? 0.45 : 0.65,
        color: isSelected ? "#18221d" : isPrimary ? "#18221d" : "#4b6d9b",
        weight: isSelected ? 3.5 : isPrimary ? 3 : 1.75,
        dashArray: isPrimary || isSelected ? undefined : "4 3",
        opacity: 0.95,
      });

      if (isSelected && "bringToFront" in pathLayer && typeof pathLayer.bringToFront === "function") {
        pathLayer.bringToFront();
      }

      const roleLabel = isPrimary ? "Primary zone" : "Spillover zone";
      const countText = zoneCount === null ? "No data" : `~${Math.round(zoneCount)} pickups/15m`;
      const tooltipHtml = `<strong>${feature.properties.zone_id} · ${feature.properties.name}</strong><br/>${roleLabel} · ${countText}`;
      if (pathLayer.getTooltip()) {
        pathLayer.setTooltipContent(tooltipHtml);
      } else {
        pathLayer.bindTooltip(tooltipHtml, { sticky: true, direction: "top" });
      }
    });
  }, [currentInterp, event.venue_zone_id, max, selected, data]);

  if (error) {
    return (
      <section className="history-map">
        <p role="alert">{error}</p>
        <button className="secondary-button" onClick={() => setAttempt((a) => a + 1)}>
          Retry map
        </button>
      </section>
    );
  }
  if (!data || !cfg) {
    return (
      <section className="history-map" role="status">
        Loading 1-minute historical pickup radar…
      </section>
    );
  }

  const count = (id: number) => currentInterp.counts[String(id)] ?? null;
  const hasCounts = targetFeatures.some((feature) => count(feature.properties.zone_id) !== null);
  const sortedTargets = [...targetFeatures].sort((a, b) => {
    if (a.properties.zone_id === event.venue_zone_id) return -1;
    if (b.properties.zone_id === event.venue_zone_id) return 1;
    return a.properties.zone_id - b.properties.zone_id;
  });

  const hottestZone = [...targetFeatures].sort((a, b) => {
    const ca = count(a.properties.zone_id) ?? -1;
    const cb = count(b.properties.zone_id) ?? -1;
    return cb - ca;
  })[0] ?? null;
  const hottestCount = hottestZone ? count(hottestZone.properties.zone_id) : null;

  const velocityLabel =
    pickupVelocityPerMin === null
      ? null
      : pickupVelocityPerMin > 0.25
        ? { text: `+${pickupVelocityPerMin.toFixed(1)}/min · Climbing`, cls: "radar-vel-up" }
        : pickupVelocityPerMin < -0.25
          ? { text: `${pickupVelocityPerMin.toFixed(1)}/min · Cooling down`, cls: "radar-vel-down" }
          : { text: "0.0/min · Steady", cls: "radar-vel-flat" };

  return (
    <section className="history-map" aria-label="Historical pickups by taxi zone">
      <div className="section-label">
        <span>HISTORICAL PICKUPS BY ZONE · 1-MIN AUTO-PLAY</span>
        <span>★ {VENUES[event.venue_zone_id].name}</span>
      </div>
      <p>Recorded pickups · unweighted · smoothly interpolated across 15-min buckets · New York local time</p>

      {!buckets.length || !hasCounts ? (
        <p className="notice-box notice-warning" role="status">
          Zone counts are unavailable for this interval. Gray means missing data, not zero pickups.
        </p>
      ) : hottestZone && hottestCount !== null ? (
        <div className="radar-highlight-bar" style={{ marginBottom: 10 }}>
          <div>
            <strong>PEAK ACTIVITY ZONE · {formatMinutesOffsetClock(eventEndIso, minuteOffset).toUpperCase()}</strong>
            <span>
              Zone {hottestZone.properties.zone_id} ({hottestZone.properties.name}):{" "}
              <b>~{Math.round(hottestCount)} pickups/15m</b>
              {hottestZone.properties.zone_id === event.venue_zone_id ? " · Primary zone" : " · Spillover zone"}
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
          aria-label={`Interactive NYC taxi zone radar centered on ${VENUES[event.venue_zone_id].name}`}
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

      {/* Synchronized Weather-Style Radar Playback & 1-Minute Scrubber */}
      <div className="radar-controls" style={{ marginTop: 10 }}>
        <button
          type="button"
          className="radar-play-btn"
          aria-label={playing ? "Pause historical pickup radar" : "Play historical pickup radar"}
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
            aria-label="1-minute historical pickup timeline scrubber"
            type="range"
            min={RADAR_MIN_OFFSET}
            max={RADAR_MAX_OFFSET}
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
            <span>0m</span>
            <span>+15m</span>
            <span>+30m</span>
            <span>+45m</span>
            <span>+60m</span>
            <span>+75m</span>
          </div>
        </div>
      </div>

      <div className="map-legend">
        {values.length > 0 && (
          <>
            <span style={{ background: color(0, max) }} />0 <i />
            <span style={{ background: color(max / 2, max) }} />{Math.round(max / 2)} <i />
            <span style={{ background: color(max, max) }} />{max} pickups <i />
          </>
        )}
        <span style={{ background: "#dce2e4" }} />No data <i />
        <span className="legend-zone-box legend-primary" />Primary zone ({event.venue_zone_id}) <i />
        <span className="legend-zone-box legend-spillover" />Spillover zones <i />
        <span className="legend-zone-box legend-nyc-bg" />Other NYC zones
      </div>

      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>ZONE</th>
              <th>ROLE</th>
              <th>PICKUPS / 15M</th>
            </tr>
          </thead>
          <tbody>
            {sortedTargets.map((feature) => {
              const zoneId = feature.properties.zone_id;
              const zoneCount = count(zoneId);
              return (
                <tr
                  key={zoneId}
                  style={{ background: selected === zoneId ? "#f0f5e8" : undefined, cursor: "pointer" }}
                  onMouseEnter={() => setSelected(zoneId)}
                  onClick={() => setSelected(zoneId)}
                >
                  <td>
                    {zoneId} · {feature.properties.name}
                  </td>
                  <td>{zoneId === event.venue_zone_id ? "Primary" : "Spillover"}</td>
                  <td>{zoneCount === null ? "Unavailable" : Math.round(zoneCount)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="perf-caption">
        Colors use a fixed scale across this event. Counts use pickup time; the demand curve uses weighted request-time
        counts, so their totals may differ. Boundaries: NYC Open Data, Taxi Zones · Basemap: Esri Light Gray.
      </p>
    </section>
  );
}
