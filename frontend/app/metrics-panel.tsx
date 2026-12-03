"use client";

import { useEffect, useMemo, useState } from "react";
import { apiGet, formatOffset, getVenueName, MetricsSummary } from "@/lib/contracts";

const MODEL_ORDER = ["baseline", "ridge", "xgboost", "lightgbm"] as const;
type ModelKey = (typeof MODEL_ORDER)[number];
type CompareMode = "all" | ModelKey;
type MetricKey = "rmse" | "mae";
const COLORS: Record<ModelKey, string> = { baseline: "#aab2aa", ridge: "#8193a7", xgboost: "#a1b28c", lightgbm: "#76a849" };
const VENUE_DOT_COLORS: Record<number, string> = { 189: "#608ae0", 253: "#83ad4e" };
const fmt = (value: number, digits = 2) => value.toFixed(digits);
const formatTagOffset = (value: number) => (value > 0 ? `+${value}` : value < 0 ? `−${Math.abs(value)}` : "0");

function getPrimaryModelKey(models: MetricsSummary["models"]): ModelKey {
  return MODEL_ORDER.find((key) => models[key].is_primary) ?? "lightgbm";
}

function ModelBars({ data, metric, compare, primaryKey }: { data: MetricsSummary; metric: MetricKey; compare: CompareMode; primaryKey: ModelKey }) {
  const keys: ModelKey[] = compare === "all" || compare === primaryKey ? [...MODEL_ORDER] : [compare, primaryKey];
  const vals = keys.map((key) => data.models[key][metric]);
  const max = Math.max(1e-6, ...vals) * 1.12;
  return <div className="perf-model-bars" role="img" aria-label={`Model comparison by ${metric.toUpperCase()}`}>
    {keys.map((key) => {
      const entry = data.models[key];
      return <div className={`perf-model-row ${entry.is_primary ? "perf-primary" : ""}`} key={key}>
        <div className="perf-model-label"><span className="perf-color-dot" style={{ background: COLORS[key] }}/><span>{entry.label}</span></div>
        <div className="perf-bar-track"><div className="perf-bar" style={{ width: `${(entry[metric] / max) * 100}%`, background: COLORS[key] }}/></div>
        <strong>{fmt(entry[metric])}</strong>
        {metric === "rmse" && key !== "baseline" && <small>{fmt(entry.rmse_reduction_pct, 1)}% below baseline</small>}
      </div>;
    })}
    <p className="perf-chart-note">Lower is better · {metric.toUpperCase()} in pickups per 15-minute interval.</p>
  </div>;
}

function ShapChart({ data }: { data: MetricsSummary }) {
  const features = [...data.shap_importance].sort((a, b) => b.mean_abs_shap - a.mean_abs_shap).slice(0, 12);
  if (!features.length) return <p className="perf-chart-note">Feature importance data is unavailable.</p>;
  const max = Math.max(...features.map((item) => item.mean_abs_shap), 0);
  return <div className="shap-list">{features.map((item) => <div className="shap-row" key={item.feature}>
    <span>{item.feature.replaceAll("_", " ")}</span><div className="shap-track"><i style={{ width: `${max > 0 ? (item.mean_abs_shap / max) * 100 : 0}%` }}/></div><b>{fmt(item.mean_abs_shap, 2)}</b>
  </div>)}<p className="perf-chart-note">Mean absolute TreeSHAP value · higher means greater average contribution magnitude.</p></div>;
}

function OffsetChart({ rows, metric }: { rows: MetricsSummary["by_offset"]; metric: MetricKey }) {
  if (!rows.length) return <p className="perf-chart-note">Offset metrics are unavailable.</p>;
  const width = 620, height = 220, left = 40, right = 12, top = 16, bottom = 35;
  const max = Math.max(1, ...rows.map((row) => row[metric])) * 1.18;
  const x = (index: number) => left + (rows.length <= 1 ? 0 : index * ((width - left - right) / (rows.length - 1)));
  const y = (value: number) => top + (height - top - bottom) * (1 - value / max);
  const path = rows.map((row, index) => `${index ? "L" : "M"}${x(index)},${y(row[metric])}`).join(" ");
  return <svg className="offset-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${metric.toUpperCase()} by minutes from event end`}>
    {[0, max / 2, max].map((value) => <g key={value}><line x1={left} x2={width - right} y1={y(value)} y2={y(value)} className="perf-grid-line"/><text x={left - 8} y={y(value) + 4} textAnchor="end">{Math.round(value)}</text></g>)}
    <path d={path} fill="none" stroke="#76a849" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round"/>
    {rows.map((row, index) => <g key={row.mins_since_end}>
      <circle cx={x(index)} cy={y(row[metric])} r="4" fill="#fff" stroke="#76a849" strokeWidth="2">
        <title>{`${formatOffset(row.mins_since_end)} · ${metric.toUpperCase()} ${fmt(row[metric])} · mean actual ${fmt(row.mean_actual, 1)} · mean pred ${fmt(row.mean_pred, 1)}`}</title>
      </circle>
      <text x={x(index)} y={height - 9} textAnchor="middle">{row.mins_since_end > 0 ? `+${row.mins_since_end}` : row.mins_since_end}</text>
    </g>)}
  </svg>;
}

function ScatterChart({ data }: { data: MetricsSummary }) {
  const points = data.scatter_points;
  const absMax = Math.max(10, ...points.flatMap((point) => [Math.abs(point.surge_actual), Math.abs(point.surge_predicted)]));
  const domain = Math.ceil(absMax / 10) * 10;
  const size = 420, pad = 38;
  const coord = (value: number) => pad + ((value + domain) / (domain * 2)) * (size - pad * 2);
  return <svg className="scatter-svg" viewBox={`0 0 ${size} ${size}`} role="img" aria-label="Actual versus predicted surge scatter plot">
    <line x1={pad} x2={size - pad} y1={size - pad} y2={pad} stroke="#9aa69a" strokeDasharray="5 5"/>
    <line x1={pad} x2={size - pad} y1={coord(0)} y2={coord(0)} className="perf-grid-line"/><line x1={coord(0)} x2={coord(0)} y1={pad} y2={size - pad} className="perf-grid-line"/>
    {points.map((point) => {
      const venueLabel = getVenueName(point.venue_zone_id);
      const fill = VENUE_DOT_COLORS[point.venue_zone_id] ?? "#9aa69a";
      return <circle key={`${point.event_id}-${point.mins_since_end}`} cx={coord(point.surge_actual)} cy={size - coord(point.surge_predicted)} r="2.3" fill={fill} fillOpacity=".48">
        <title>{`${venueLabel} · ${point.event_type.replaceAll("_", " ")} · ${point.event_id} (${formatOffset(point.mins_since_end)}): actual ${fmt(point.surge_actual, 1)}, predicted ${fmt(point.surge_predicted, 1)}`}</title>
      </circle>;
    })}
    <text x={size / 2} y={size - 5} textAnchor="middle">ACTUAL SURGE</text><text x="12" y={size / 2} transform={`rotate(-90 12 ${size / 2})`} textAnchor="middle">PREDICTED SURGE</text>
  </svg>;
}

export default function MetricsPanel() {
  const [data, setData] = useState<MetricsSummary | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(true);
  const [attempt, setAttempt] = useState(0);
  const [compare, setCompare] = useState<CompareMode>("all");
  const [metric, setMetric] = useState<MetricKey>("rmse");
  useEffect(() => {
    let active = true;
    setBusy(true); setError("");
    apiGet<MetricsSummary>("metrics").then((result) => { if (active) setData(result); }).catch((caught) => { if (active) setError(caught instanceof Error ? caught.message : "Could not load model metrics."); }).finally(() => { if (active) setBusy(false); });
    return () => { active = false; };
  }, [attempt]);
  const primaryKey = useMemo(() => (data ? getPrimaryModelKey(data.models) : "lightgbm"), [data]);
  const sortedOffsets = useMemo(() => (data ? [...data.by_offset].sort((a, b) => a.mins_since_end - b.mins_since_end) : []), [data]);

  if (busy) return <div className="perf-state">Loading held-out model metrics…</div>;
  if (error || !data) return <div className="perf-state perf-error" role="alert"><div><p>{error || "Model metrics are unavailable."}</p><button className="primary-button" onClick={() => { setBusy(true); setAttempt((value) => value + 1); }}>Retry metrics</button></div></div>;
  const primary = data.models[primaryKey];
  const split = data.split_info;
  const offsetRangeLabel = sortedOffsets.length
    ? `${formatTagOffset(sortedOffsets[0].mins_since_end)} TO ${formatTagOffset(sortedOffsets[sortedOffsets.length - 1].mins_since_end)} MIN`
    : "NO OFFSET DATA";

  return <section className="performance-page">
    <div className="perf-heading"><div><div className="eyebrow"><span className="eyebrow-dot"/>MODEL EVALUATION · HELD-OUT TEST</div><h2>How the models performed.</h2><p>Frozen evaluation on events not used to train the models. Test period: {split.test_range}.</p></div><span className="perf-primary-badge"><i/>{primary.label.toUpperCase()} · PRIMARY</span></div>
    <div className="perf-kpis">
      <article><span>{primary.label.toUpperCase()} TEST RMSE</span><strong>{fmt(primary.rmse)}</strong><small>pickups / 15 min · {fmt(primary.rmse_reduction_pct, 1)}% lower than {data.models.baseline.label.toLowerCase()}</small></article>
      <article><span>HELD-OUT EVENTS</span><strong>{split.test_events}</strong><small>test split events</small></article>
      <article><span>TEST INTERVALS</span><strong>{split.test_buckets.toLocaleString()}</strong><small>15-minute observations</small></article>
      <article><span>PRIMARY MODEL</span><strong>{primary.label}</strong><small>{data.selection_reason}</small></article>
    </div>
    <div className="perf-grid-top">
      <article className="perf-card perf-compare"><div className="perf-card-head"><div><span className="perf-kicker">TEST ERROR COMPARISON</span><h3>Compare model accuracy</h3></div><div className="perf-selects"><select aria-label="Comparison view" value={compare} onChange={(e) => setCompare(e.target.value as CompareMode)}><option value="all">All four models</option>{MODEL_ORDER.filter((key) => key !== primaryKey).map((key) => <option key={key} value={key}>{data.models[key].label} vs {primary.label}</option>)}</select><select aria-label="Error metric" value={metric} onChange={(e) => setMetric(e.target.value as MetricKey)}><option value="rmse">Test RMSE</option><option value="mae">Test MAE</option></select></div></div><ModelBars data={data} metric={metric} compare={compare} primaryKey={primaryKey}/>
        <div className="perf-model-table"><div className="perf-table-head"><span>MODEL</span><span>TEST RMSE</span><span>TEST MAE</span><span>RMSE VS BASELINE</span></div>{MODEL_ORDER.map((key) => {
          const entry = data.models[key];
          return <div className={entry.is_primary ? "perf-table-row selected" : "perf-table-row"} key={key}><span>{entry.label}{entry.is_primary ? " · primary" : ""}</span><b>{fmt(entry.rmse)}</b><b>{fmt(entry.mae)}</b><b>{key === "baseline" ? "—" : `${fmt(entry.rmse_reduction_pct, 1)}% lower`}</b></div>;
        })}</div>
      </article>
      <article className="perf-card"><div className="perf-card-head"><div><span className="perf-kicker">MODEL EXPLANATION</span><h3>What influenced predictions</h3></div><span className="perf-mini-tag">TREE SHAP</span></div><ShapChart data={data}/></article>
    </div>
    <div className="perf-grid-bottom">
      <article className="perf-card"><div className="perf-card-head"><div><span className="perf-kicker">ERROR OVER THE EVENT WINDOW</span><h3>{metric.toUpperCase()} by 15-minute offset</h3></div><span className="perf-mini-tag">{offsetRangeLabel}</span></div><OffsetChart rows={sortedOffsets} metric={metric}/><p className="perf-caption">Offsets are measured from event end. This shows where {primary.label} errors are larger or smaller across the egress window.</p></article>
      <article className="perf-card"><div className="perf-card-head"><div><span className="perf-kicker">PREDICTED VS ACTUAL</span><h3>Surge estimate accuracy</h3></div><span className="perf-mini-tag">{data.scatter_points.length} BUCKETS</span></div><div className="scatter-wrap"><ScatterChart data={data}/><div className="scatter-legend"><span><i className="dot-barclays"/>{getVenueName(189)}</span><span><i className="dot-citi"/>{getVenueName(253)}</span><span><i className="dot-reference"/>Perfect prediction</span></div></div></article>
    </div>
    <div className="perf-lower-grid">
      <article className="perf-card"><div className="perf-card-head"><div><span className="perf-kicker">PERFORMANCE BY VENUE & EVENT</span><h3>Slice summary</h3></div></div><div className="table-scroll"><table className="perf-slice-table"><thead><tr><th>VENUE</th><th>EVENT TYPE</th><th>EVENTS</th><th>RMSE</th><th>MAE</th></tr></thead><tbody>{data.by_slice.map((row) => <tr key={`${row.venue_zone_id}-${row.event_type}`}><td>{getVenueName(row.venue_zone_id)}</td><td>{row.event_type.replaceAll("_", " ")}</td><td>{row.event_count}</td><td>{fmt(row.rmse)}</td><td>{fmt(row.mae)}</td></tr>)}</tbody></table></div></article>
    </div>
  </section>;
}
