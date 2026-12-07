import { NextRequest, NextResponse } from 'next/server';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8000';
// Server-only. Must match PROXY_SECRET on the API, which then trusts X-Client-IP.
const PROXY_SECRET = process.env.PROXY_SECRET || '';

/**
 * The visitor's address, so the API can rate-limit per visitor instead of
 * treating every request as coming from this proxy. Vercel sets request.ip and
 * x-real-ip; elsewhere the rightmost x-forwarded-for entry is the one added by
 * the host's own load balancer (entries further left can be set by the client).
 */
function clientIp(request: NextRequest): string | undefined {
  if (request.ip) return request.ip;
  const realIp = request.headers.get('x-real-ip');
  if (realIp) return realIp.trim();
  const forwarded = request.headers.get('x-forwarded-for');
  if (forwarded) return forwarded.split(',').pop()?.trim() || undefined;
  return undefined;
}

function forwardHeaders(request: NextRequest): Record<string, string> {
  const headers: Record<string, string> = {};
  const ip = clientIp(request);
  if (PROXY_SECRET && ip) {
    headers['X-Proxy-Secret'] = PROXY_SECRET;
    headers['X-Client-IP'] = ip;
  }
  return headers;
}

export async function POST(
  request: NextRequest,
  { params }: { params: { path: string[] } }
) {
  try {
    const urlPath = params.path.join('/');
    const targetUrl = `${API_BASE_URL}/${urlPath}`;
    
    // Check if the original request was asking for a stream
    const isStream = request.nextUrl.searchParams.get('stream') === 'true';
    
    // Get the request body
    const body = await request.json();
    
    // Forward the request to FastAPI
    const response = await fetch(targetUrl + (isStream ? '?stream=true' : ''), {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...forwardHeaders(request),
      },
      body: JSON.stringify(body),
    });

    // Handle SSE streaming
    if (isStream && response.headers.get('content-type')?.includes('text/event-stream')) {
      return new NextResponse(response.body, {
        headers: {
          'Content-Type': 'text/event-stream',
          'Cache-Control': 'no-cache',
          'Connection': 'keep-alive',
        },
      });
    }

    // Handle standard JSON response
    const data = await response.json();
    return NextResponse.json(data, { status: response.status });
    
  } catch (error) {
    console.error('Proxy error:', error);
    return NextResponse.json(
      { detail: { message: 'Failed to connect to backend service', error: 'PROXY_ERROR' } },
      { status: 502 }
    );
  }
}

export async function GET(
  request: NextRequest,
  { params }: { params: { path: string[] } }
) {
  try {
    const urlPath = params.path.join('/');
    const searchParams = request.nextUrl.searchParams.toString();
    const targetUrl = `${API_BASE_URL}/${urlPath}${searchParams ? `?${searchParams}` : ''}`;
    
    const response = await fetch(targetUrl, { headers: forwardHeaders(request) });
    const data = await response.json();
    
    return NextResponse.json(data, { status: response.status });
  } catch (error) {
    console.error('Proxy error:', error);
    return NextResponse.json(
      { detail: { message: 'Failed to connect to backend service', error: 'PROXY_ERROR' } },
      { status: 502 }
    );
  }
}
