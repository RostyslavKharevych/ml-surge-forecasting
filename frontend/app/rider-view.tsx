"use client";

import { useEffect, useMemo, useState } from "react";
import { clampAttendanceForVenue, formatClock, formatDate, formatOffset } from "@/lib/contracts";
import {
  formatCurrency,
  getEgressWindowSummary,
  HistoryPayload,
  ScenarioPresetPayload,
  useShowcaseData,
} from "@/lib/showcase";
import ShowcaseChart from "./showcase-chart";
import EgressZoneMap from "./egress-zone-map";

type RiderSubView = "fare_curve" | "zone_map";

type RiderViewProps = {
  onSimulatePreset: (preset: ScenarioPresetPayload) => void;
};

export default function RiderView({ onSimulatePreset }: RiderViewProps) {
  const { data, activeShowcase, setSelectedKey, loadError, retry } = useShowcaseData();
  const [subView, setSubView] = useState<RiderSubView>("fare_curve");
  const [history, setHistory] = useState<HistoryPayload | null>(null);

  useEffect(() => {
    let active = true;
    fetch("/maps/history.json")
      .then((res) => (res.ok ? (res.json() as Promise<HistoryPayload>) : null))
      .then((json) => {
        if (active && json) setHistory(json);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  const ev = activeShowcase?.event ?? null;
  const egress = useMemo(
    () => (activeShowcase ? getEgressWindowSummary(activeShowcase) : null),
    [activeShowcase],
  );

  // Compute Best Spillover Walk Savings across the event egress window from history.json when available
  const spilloverKpi = useMemo(() => {
    if (!activeShowcase || !ev) {
      return { headline: "—", detail: "Select an event" };
    }
    const venueId = activeShowcase.venue_zone_id;
    const fallback =
      venueId === 181
        ? {
            headline: "Zones 25 & 106",
            detail: "Walk 2 blocks past Atlantic Ave to skip front-door surge",
          }
        : {
            headline: "Zone 57 / LIRR",
            detail: "Step outside the stadium loop or ride 1 stop before hailing",
          };
    const evHistory = history?.events[ev.event_id];
    if (!evHistory?.buckets?.length) return fallback;

    let bestZone: string | null = null;
    let bestSavings = -Infinity;
    let bestFare = 0;
    let bestCoreFare = 0;
    let bestOffset = 0;

    for (const b of evHistory.buckets) {
      const fares = b.zone_fares;
      if (!fares) continue;
      const coreFare = fares[String(venueId)];
      if (coreFare === null || coreFare === undefined) continue;
      for (const [zid, zFare] of Object.entries(fares)) {
        if (Number(zid) === venueId || zFare === null || zFare === undefined) continue;
        const savings = coreFare - zFare;
        if (savings > bestSavings) {
          bestSavings = savings;
          bestZone = zid;
          bestFare = zFare;
          bestCoreFare = coreFare;
          bestOffset = b.mins_since_end;
        }
      }
    }

    if (bestZone !== null && bestSavings > 0.25) {
      return {
        headline: `Zone ${bestZone} · Save ${formatCurrency(bestSavings)}`,
        detail: `${formatCurrency(bestFare)} vs. ${formatCurrency(bestCoreFare)} front door (${formatOffset(bestOffset)})`,
      };
    }
    return fallback;
  }, [activeShowcase, ev, history]);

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
      <section className="ov-header-bar">
        <div className="ov-header-copy">
          <h2>
            Forecast arena egress surges <em>before doors open.</em>
          </h2>
          <p>
            See when passenger fares spike after the final buzzer or encore—and which nearby pickup zone saves you money.
          </p>
        </div>

        <div className="ov-lens-switch" role="group" aria-label="Rider sub-view">
          <button
            type="button"
            aria-pressed={subView === "fare_curve"}
            className={subView === "fare_curve" ? "ov-lens-active" : ""}
            onClick={() => setSubView("fare_curve")}
          >
            <strong>Passenger Fare Surge (24h)</strong>
            <span>Baseline vs. LightGBM fare</span>
          </button>
          <button
            type="button"
            aria-pressed={subView === "zone_map"}
            className={subView === "zone_map" ? "ov-lens-active" : ""}
            onClick={() => setSubView("zone_map")}
          >
            <strong>Cheapest Pickup Zone Map</strong>
            <span>1-min radar · walk savings</span>
          </button>
        </div>
      </section>

      <section className="ov-stage-card">
        <div className="ov-stage-top">
          <div className="ov-showcase-pills" role="group" aria-label="Event showcase selector">
            {(data?.showcases ?? []).map((sc) => (
              <button
                key={sc.key}
                type="button"
                className={activeShowcase?.key === sc.key ? "ov-showcase-active" : ""}
                onClick={() => setSelectedKey(sc.key)}
              >
                <span
                  className={`venue-pip ${sc.venue_zone_id === 181 ? "pip-barclays" : "pip-citi"}`}
                />
                {sc.label}
              </button>
            ))}
          </div>
          <span className="model-pill">RIDER FARE INTELLIGENCE</span>
        </div>

        {activeShowcase && ev && (
          <div className="ov-event-summary-line">
            <div>
              <span className="ov-event-pill-tag">
                {ev.event_type.replaceAll("_", " ").toUpperCase()}
              </span>
              <strong>
                {activeShowcase.venue_name} · {ev.title}
              </strong>
            </div>
            <span>
              {formatDate(ev.event_start)} · {formatClock(ev.event_start)}–
              {formatClock(ev.event_end)}
              {ev.attendance_est ? ` · ${ev.attendance_est.toLocaleString()} fans` : ""}
              {activeShowcase.is_holdout_2025 ? " · 2025 Holdout" : ""}
            </span>
          </div>
        )}

        {loadError ? (
          <div className="inline-error">
            {loadError}{" "}
            <button type="button" className="ov-inline-retry" onClick={retry}>
              Retry
            </button>
          </div>
        ) : !activeShowcase || !ev ? (
          <div className="empty-curve">
            <div className="empty-wave">
              <span /><span /><span /><span /><span /><span /><span />
            </div>
            <p>Loading rider fare showcase…</p>
          </div>
        ) : (
          <>
            {subView === "fare_curve" ? (
              <ShowcaseChart showcase={activeShowcase} mode="fare" />
            ) : (
              <EgressZoneMap
                venueZoneId={activeShowcase.venue_zone_id}
                eventId={ev.event_id}
                eventEndIso={ev.event_end}
                eventTitle={ev.title}
                mode="rider"
                externalHistory={history}
              />
            )}

            <div className="ov-lens-kpis">
              <article className="metric-card metric-lime">
                <span className="metric-label">PEAK 15-MIN FARE</span>
                <strong>
                  {egress
                    ? `${egress.peakFareMultiplier.toFixed(2)}× · ${formatCurrency(egress.peakFarePoint.avg_fare)}`
                    : `${(ev.peak_fare / Math.max(0.01, ev.baseline_fare)).toFixed(2)}× · ${formatCurrency(ev.peak_fare)}`}
                </strong>
                <span className="metric-detail">
                  {egress
                    ? `${formatCurrency(egress.peakFareBaseline)} baseline → ${formatCurrency(egress.peakFarePoint.avg_fare)} at ${formatClock(egress.peakFarePoint.ts)}`
                    : `${formatCurrency(ev.baseline_fare)} baseline → ${formatCurrency(ev.peak_fare)} at peak egress`}
                </span>
              </article>
              <article className="metric-card">
                <span className="metric-label">COOL-DOWN DROP WINDOW</span>
                <strong>
                  -{egress ? egress.cooldownDropPct : ev.cooldown_drop_pct}% by{" "}
                  {formatClock(egress ? egress.cooldownFarePoint.ts : ev.cooldown_ts)}
                </strong>
                <span className="metric-detail">
                  waiting past{" "}
                  {egress ? `${formatClock(egress.peakFarePoint.ts)} peak` : "peak"} drops fare to{" "}
                  {formatCurrency(egress ? egress.cooldownFarePoint.avg_fare : ev.cooldown_fare)}
                </span>
              </article>
              <article className="metric-card">
                <span className="metric-label">BEST SPILLOVER WALK SAVINGS</span>
                <strong>{spilloverKpi.headline}</strong>
                <span className="metric-detail">{spilloverKpi.detail}</span>
              </article>
            </div>

            <div className="ov-cta-row">
              <button type="button" className="primary-button" onClick={handleSimulate}>
                Test Custom Event in Scenario Lab →
              </button>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
