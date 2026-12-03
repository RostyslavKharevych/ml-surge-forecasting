"use client";

import "leaflet/dist/leaflet.css";
import type * as Leaflet from "leaflet";
import { useEffect, useMemo, useRef, useState } from "react";
import { formatClock, formatOffset, VenueEvent, VENUES } from "@/lib/contracts";

type ZoneProps = { zone_id: number; name: string; borough?: string };
type ZoneFeature = GeoJSON.Feature<GeoJSON.Geometry, ZoneProps>;
type ZoneCollection = GeoJSON.FeatureCollection<GeoJSON.Geometry, ZoneProps>;
type Bucket = { time_bin: string; mins_since_end: number; counts: Record<string, number | null> };
type History = { events: Record<string, { venue_zone_id: number; buckets: Bucket[] }> };
type VenueConfig = Record<string, { zones: number[]; coordinates: [number, number] }>;

const color = (count: number | null, max: number) =>
  count === null ? "#dce2e4" : `hsl(${120 - (120 * count) / Math.max(1, max)} 65% 48%)`;

const ESRI_LIGHT_GRAY_BASE_URL =
  "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}";
const ESRI_LIGHT_GRAY_REF_URL =
  "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}";
const ESRI_ATTRIBUTION = "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, OpenStreetMap contributors";

export default function HistoryMap({ event }: { event: VenueEvent }) {
  const [data, setData] = useState<{ features: ZoneFeature[]; history: History; venues: VenueConfig } | null>(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [index, setIndex] = useState(0);
  const [selected, setSelected] = useState<number | null>(null);

  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const leafletRef = useRef<typeof Leaflet | null>(null);
  const mapRef = useRef<Leaflet.Map | null>(null);
  const targetLayerRef = useRef<Leaflet.GeoJSON<ZoneProps> | null>(null);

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
      loadJson<History>("/maps/history.json"),
      loadJson<VenueConfig>("/maps/venues.json"),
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
    setIndex(0);
    setSelected(null);
  }, [event.event_id]);

  const cfg = data?.venues[String(event.venue_zone_id)];
  const targetFeatures = useMemo(
    () => (data && cfg ? data.features.filter((feature) => cfg.zones.includes(feature.properties.zone_id)) : []),
    [data, cfg],
  );
  const backgroundFeatures = useMemo(
    () => (data && cfg ? data.features.filter((feature) => !cfg.zones.includes(feature.properties.zone_id)) : []),
    [data, cfg],
  );
  const buckets = data?.history.events[event.event_id]?.buckets ?? [];
  const current = buckets[Math.min(index, Math.max(0, buckets.length - 1))];
  const values = useMemo(
    () => buckets.flatMap((bucket) => Object.values(bucket.counts)).filter((n): n is number => n !== null),
    [buckets],
  );
  // Fixed across this event's full window so identical colors mean identical counts.
  const max = Math.max(1, ...values);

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
      const targetLayer = L.geoJSON<ZoneProps>(targetCollection, {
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

  useEffect(() => {
    const layerGroup = targetLayerRef.current;
    if (!layerGroup) return;

    layerGroup.eachLayer((layer) => {
      const pathLayer = layer as Leaflet.Path & { feature?: ZoneFeature };
      const feature = pathLayer.feature;
      if (!feature) return;
      const zoneId = feature.properties.zone_id;
      const zoneCount = current?.counts[String(zoneId)] ?? null;
      const isPrimary = zoneId === event.venue_zone_id;
      const isSelected = zoneId === selected;

      pathLayer.setStyle({
        fillColor: color(zoneCount, max),
        fillOpacity: zoneCount === null ? 0.45 : 0.62,
        color: isSelected ? "#18221d" : isPrimary ? "#18221d" : "#4b6d9b",
        weight: isSelected ? 3.5 : isPrimary ? 3 : 1.75,
        dashArray: isPrimary || isSelected ? undefined : "4 3",
        opacity: 0.95,
      });

      if (isSelected && "bringToFront" in pathLayer && typeof pathLayer.bringToFront === "function") {
        pathLayer.bringToFront();
      }

      const roleLabel = isPrimary ? "Primary zone" : "Spillover zone";
      const countText = zoneCount === null ? "No data" : `${zoneCount} pickups`;
      const tooltipHtml = `<strong>${feature.properties.zone_id} · ${feature.properties.name}</strong><br/>${roleLabel} · ${countText}`;
      if (pathLayer.getTooltip()) {
        pathLayer.setTooltipContent(tooltipHtml);
      } else {
        pathLayer.bindTooltip(tooltipHtml, { sticky: true, direction: "top" });
      }
    });
  }, [current, event.venue_zone_id, max, selected, data]);

  if (error) {
    return (
      <section className="history-map">
        <p role="alert">{error}</p>
        <button onClick={() => setAttempt((a) => a + 1)}>Retry map</button>
      </section>
    );
  }
  if (!data || !cfg) {
    return (
      <section className="history-map" role="status">
        Loading historical map…
      </section>
    );
  }

  const count = (id: number) => current?.counts[String(id)] ?? null;
  const hasCounts = targetFeatures.some((feature) => count(feature.properties.zone_id) !== null);
  const sortedTargets = [...targetFeatures].sort((a, b) => {
    if (a.properties.zone_id === event.venue_zone_id) return -1;
    if (b.properties.zone_id === event.venue_zone_id) return 1;
    return a.properties.zone_id - b.properties.zone_id;
  });

  return (
    <section className="history-map" aria-label="Historical pickups by taxi zone">
      <div className="section-label">
        <span>HISTORICAL PICKUPS BY ZONE</span>
        <span>★ {VENUES[event.venue_zone_id].name}</span>
      </div>
      <p>Recorded pickups · unweighted · New York local time</p>
      {!hasCounts && (
        <p className="notice-box notice-warning" role="status">
          Zone counts are unavailable for this interval. Gray means missing data, not zero pickups.
        </p>
      )}
      <div
        ref={mapContainerRef}
        className="history-map-frame"
        role="region"
        aria-label={`Interactive NYC taxi zone map centered on ${VENUES[event.venue_zone_id].name}`}
      />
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
      <label className="map-slider">
        {current
          ? `${formatOffset(current.mins_since_end)} · ${formatClock(current.time_bin)} (15-minute interval)`
          : "No event window available"}
        <input
          aria-label="Historical map time interval"
          type="range"
          min="0"
          max={Math.max(0, buckets.length - 1)}
          value={Math.min(index, Math.max(0, buckets.length - 1))}
          disabled={!buckets.length}
          onChange={(e) => setIndex(Number(e.target.value))}
        />
      </label>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>ZONE</th>
              <th>ROLE</th>
              <th>PICKUPS</th>
            </tr>
          </thead>
          <tbody>
            {sortedTargets.map((feature) => {
              const zoneId = feature.properties.zone_id;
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
                  <td>{count(zoneId) ?? "Unavailable"}</td>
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
