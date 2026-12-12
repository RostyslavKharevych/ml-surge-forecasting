import { NextRequest } from "next/server";

const API_ORIGIN = (
  process.env.SURGE_API_URL ??
  process.env.NEXT_PUBLIC_API_URL ??
  "http://127.0.0.1:8000"
).replace(/\/$/, "");

type RouteContext = { params: Promise<{ path: string[] }> };

async function forward(request: NextRequest, context: RouteContext) {
  const { path } = await context.params;
  const resource = path.join("/");
  const method = request.method;
  const allowed =
    (method === "GET" &&
      (resource === "events" ||
        resource === "metrics" ||
        resource === "simulate/options" ||
        /^demands\/[^/]+$/.test(resource))) ||
    (method === "POST" && resource === "simulate");

  if (!allowed) {
    return Response.json({ detail: "API route is not available through this proxy." }, { status: 404 });
  }

  const query = request.nextUrl.search;
  const headers = new Headers();
  const contentType = request.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);

  try {
    const upstream = await fetch(`${API_ORIGIN}/${resource}${query}`, {
      method,
      headers,
      body: method === "POST" ? await request.text() : undefined,
      cache: "no-store",
      signal: AbortSignal.timeout(20_000),
    });
    const responseHeaders = new Headers();
    const upstreamType = upstream.headers.get("content-type");
    if (upstreamType) responseHeaders.set("content-type", upstreamType);
    return new Response(upstream.body, {
      status: upstream.status,
      headers: responseHeaders,
    });
  } catch {
    return Response.json(
      { detail: "The forecasting API is unavailable. Check the backend URL and make sure the API is running." },
      { status: 502 },
    );
  }
}

export const GET = forward;
export const POST = forward;
