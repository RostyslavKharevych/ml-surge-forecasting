export type VenueZoneId = 189 | 253;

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
};

export type SimulateOptions = {
  event_types: Record<string, string[]>;
  rain: string[];
};

export type SimulationResponse = {
  buckets: DemandBucket[];
  is_weekend: number | boolean;
  precipitation_mm: number;
  defaults_used: string[];
  warnings: string[];
};

export const VENUES: Record<VenueZoneId, { name: string; short: string; city: string }> = {
  189: { name: "Barclays Center", short: "BARCLAYS", city: "Brooklyn, NY" },
  253: { name: "Citi Field", short: "CITI FIELD", city: "Queens, NY" },
};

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
