"use client";

import { useMemo, useState } from "react";
import { clampAttendanceForVenue, formatClock, formatDate } from "@/lib/contracts";
import {
  formatCurrency,
  getEgressWindowSummary,
  ScenarioPresetPayload,
  useShowcaseData,
} from "@/lib/showcase";
import ShowcaseChart from "./showcase-chart";

type DriverSubView = "demand_curve" | "pay_curve";

type DriverViewProps = {
  onSimulatePreset: (preset: ScenarioPresetPayload) => void;
};

export default function DriverView({ onSimulatePreset }: DriverViewProps) {
  const { data, activeShowcase, setSelectedKey, loadError, retry } = useShowcaseData();
  const [subView, setSubView] = useState<DriverSubView>("demand_curve");

  const ev = activeShowcase?.event ?? null;
  const egress = useMemo(
    () => (activeShowcase ? getEgressWindowSummary(activeShowcase) : null),
    [activeShowcase],
  );

  // Staging timestamp: 15 minutes before event end / buzzer
  const stagingBeforeEndTs = (() => {
    if (!ev) return null;
    const endDate = new Date(ev.event_end);
    if (Number.isNaN(endDate.getTime())) return ev.staging_ts;
    const d = new Date(endDate.getTime() - 15 * 60 * 1000);
    const pad = (n: number) => String(n).padStart(2, "0");
    return `${ev.event_end.slice(0, 10)}T${pad(d.getHours())}:${pad(d.getMinutes())}:00`;
  })();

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
            Stage early for <em>maximum egress payout.</em>
          </h2>
          <p>
            Track predicted 15-minute pickup demand spikes and per-trip driver pay surges across Barclays Center and Citi Field.
          </p>
        </div>

        <div className="ov-lens-switch" role="group" aria-label="Driver sub-view">
          <button
            type="button"
            aria-pressed={subView === "demand_curve"}
            className={subView === "demand_curve" ? "ov-lens-active" : ""}
            onClick={() => setSubView("demand_curve")}
          >
            <strong>Pickup Demand Surge (24h)</strong>
            <span>Volume &amp; staging arrival</span>
          </button>
          <button
            type="button"
            aria-pressed={subView === "pay_curve"}
            className={subView === "pay_curve" ? "ov-lens-active" : ""}
            onClick={() => setSubView("pay_curve")}
          >
            <strong>Driver Earnings Surge ($/trip)</strong>
            <span>Baseline vs. LightGBM payout</span>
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
          <span className="model-pill">DRIVER DISPATCH INTELLIGENCE</span>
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
            <p>Loading driver earnings showcase…</p>
          </div>
        ) : (
          <>
            <ShowcaseChart
              showcase={activeShowcase}
              mode={subView === "demand_curve" ? "demand" : "pay"}
              stagingTs={stagingBeforeEndTs}
            />

            <div className="ov-lens-kpis">
              <article className="metric-card metric-lime">
                <span className="metric-label">PEAK PAYOUT / TRIP</span>
                <strong>
                  {formatCurrency(egress ? egress.peakPayPoint.avg_driver_pay : ev.peak_driver_pay)} / trip
                </strong>
                <span className="metric-detail">
                  {egress
                    ? `up from ${formatCurrency(egress.peakPayBaseline)} baseline · peak at ${formatClock(egress.peakPayPoint.ts)}`
                    : ev.baseline_driver_pay != null
                      ? `up from ${formatCurrency(ev.baseline_driver_pay)} clean-week baseline`
                      : `captured at ${formatClock(ev.peak_ts)} egress surge`}
                </span>
              </article>
              <article className="metric-card">
                <span className="metric-label">INCREMENTAL SURGE TRIPS / 15M</span>
                <strong>+{Math.round(ev.peak_surge_delta)}</strong>
                <span className="metric-detail">
                  {Math.round(ev.peak_demand)} total vs. {Math.round(ev.peak_baseline)} baseline pickups
                </span>
              </article>
              <article className="metric-card">
                <span className="metric-label">BEST POSITIONING WINDOW</span>
                <strong>{formatClock(stagingBeforeEndTs)}</strong>
                <span className="metric-detail">
                  stage 15m before {formatClock(ev.event_end)} end (demand peak {formatClock(egress ? egress.peakDemandPoint.ts : ev.peak_ts)})
                </span>
              </article>
            </div>

            <div className="ov-cta-row">
              <button type="button" className="primary-button" onClick={handleSimulate}>
                Model Custom Event in Scenario Lab →
              </button>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
