export type VenueZoneId = 181 | 93;

export type VenueEvent = {
  event_id: string;
  venue_zone_id: VenueZoneId;
  event_type: string;
  event_start: string;
  event_end: string;
  end_time_basis?: string | null;
  attendance?: number | null;
  is_weekend?: number | boolean | null;
  precipitation_mm?: number | null;
  temp_f?: number | null;
};

export type DemandBucket = {
  mins_since_end: number;
  time_bin: string;
  baseline: number;
  actual?: number;
  predicted: number;
  surge_actual?: number;
  surge_predicted: number;
  fare_baseline?: number | null;
  fare_actual?: number | null;
  fare_predicted?: number | null;
  pay_baseline?: number | null;
  pay_actual?: number | null;
  pay_predicted?: number | null;
};

export type SimulateOptions = {
  event_types: Record<string, string[]>;
};

export type SimulationResponse = {
  buckets: DemandBucket[];
  is_weekend: number | boolean;
  precipitation_mm: number;
  defaults_used: string[];
  warnings: string[];
};

export const VENUES: Record<VenueZoneId, { name: string; short: string; city: string }> = {
  181: { name: "Barclays Center", short: "BARCLAYS", city: "Brooklyn, NY" },
  93: { name: "Citi Field", short: "CITI FIELD", city: "Queens, NY" },
};

export function getVenueName(venueZoneId: number): string {
  return VENUES[venueZoneId as VenueZoneId]?.name ?? `Zone ${venueZoneId}`;
}

function apiDateParts(value?: string | null) {
  if (!value) return null;
  const [datePart, timePart = ""] = value.split("T");
  const date = new Date(`${datePart}T12:00:00Z`);
  return { datePart, timePart, date: Number.isNaN(date.getTime()) ? null : date };
}

export function formatDate(value?: string | null) {
  const parts = apiDateParts(value);
  if (!parts) return "Date unavailable";
  return parts.date
    ? new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" }).format(parts.date)
    : parts.datePart;
}

export function formatClock(value?: string | null) {
  const parts = apiDateParts(value);
  if (!parts || !parts.timePart) return "—";
  const match = parts.timePart.match(/^(\d{2}):(\d{2})/);
  if (!match) return parts.timePart;
  const hour = Number(match[1]);
  const suffix = hour >= 12 ? "PM" : "AM";
  const displayHour = hour % 12 || 12;
  return `${displayHour}:${match[2]} ${suffix}`;
}

export function formatOffset(value: number) {
  if (value < 0) return `${Math.abs(value)} min before`;
  if (value === 0) return "Event end";
  return `${value} min after`;
}

export async function apiGet<T>(path: string): Promise<T> {
  const response = await fetch(`/api/${path}`, { cache: "no-store" });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail ?? `Request failed (${response.status})`);
  return body as T;
}

export async function apiPost<T>(path: string, payload: unknown): Promise<T> {
  const response = await fetch(`/api/${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail ?? `Request failed (${response.status})`);
  return body as T;
}

export type MetricsSummary = {
  split_info: {
    train_range: string; val_range: string; test_range: string;
    train_events: number; val_events: number; test_events: number; test_buckets: number;
  };
  models: Record<"baseline" | "ridge" | "xgboost" | "lightgbm", {
    label: string; rmse: number; mae: number; rmse_reduction_pct: number; is_primary: boolean;
  }>;
  selection_reason: string;
  shap_importance: { feature: string; mean_abs_shap: number }[];
  by_offset: { mins_since_end: number; rmse: number; mae: number; mean_actual: number; mean_pred: number }[];
  by_slice: { venue_zone_id: number; event_type: string; event_count: number; rmse: number; mae: number }[];
  scatter_points: { event_id: string; venue_zone_id: number; event_type: string; mins_since_end: number; surge_actual: number; surge_predicted: number }[];
};
