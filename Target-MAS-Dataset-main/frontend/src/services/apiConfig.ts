const STORAGE_KEY = 'awo_enterprise_api_key';

export function getApiBaseUrl(): string {
  const raw = (import.meta.env.VITE_API_BASE_URL ?? '').trim().replace(/\/+$/, '');
  if (!raw) return '';
  if (/^https?:\/\//i.test(raw)) return raw;
  const proto = raw.startsWith('localhost') || raw.startsWith('127.0.0.1') ? 'http://' : 'https://';
  return `${proto}${raw}`;
}

export function apiUrl(path: string): string {
  const base = getApiBaseUrl();
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return base ? `${base}${normalized}` : normalized;
}

export function wsUrl(path: string, query?: Record<string, string | undefined>): string {
  const normalized = path.startsWith('/') ? path : `/${path}`;
  const base = getApiBaseUrl();
  let urlBase: string;
  if (base) {
    urlBase = base.replace(/^http:/i, 'ws:').replace(/^https:/i, 'wss:') + normalized;
  } else {
    const proto = typeof window !== 'undefined' && window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = typeof window !== 'undefined' ? window.location.host : '127.0.0.1:8000';
    urlBase = `${proto}//${host}${normalized}`;
  }
  const params = new URLSearchParams();
  for (const [k, v] of Object.entries(query ?? {})) {
    if (v) params.set(k, v);
  }
  const qs = params.toString();
  return qs ? `${urlBase}?${qs}` : urlBase;
}

export function getStoredApiKey(): string {
  const envKey = (import.meta.env.VITE_AWO_API_KEY ?? '').trim();
  if (envKey) return envKey;
  try {
    return (typeof window !== 'undefined' ? window.sessionStorage?.getItem(STORAGE_KEY) : '')?.trim() ?? '';
  } catch {
    return '';
  }
}

export function setStoredApiKey(key: string): void {
  try {
    if (typeof window === 'undefined' || !window.sessionStorage) return;
    const trimmed = key.trim();
    if (trimmed) {
      window.sessionStorage.setItem(STORAGE_KEY, trimmed);
    } else {
      window.sessionStorage.removeItem(STORAGE_KEY);
    }
  } catch {
    // ignore storage restriction
  }
}

export function getAuthHeaders(): Record<string, string> {
  const key = getStoredApiKey();
  return key ? { 'X-AWO-API-Key': key } : {};
}

export async function enterpriseFetch(path: string, init?: RequestInit): Promise<Response> {
  const headers = new Headers(init?.headers ?? undefined);
  const authHeaders = getAuthHeaders();
  for (const [k, v] of Object.entries(authHeaders)) {
    if (!headers.has(k)) headers.set(k, v);
  }
  return fetch(apiUrl(path), {
    ...init,
    headers,
  });
}
