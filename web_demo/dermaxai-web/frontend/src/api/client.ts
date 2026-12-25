// Gọi API /api/v1 kèm JWT. Lỗi backend có dạng {"error": {"code", "message"}} -> ném ApiError.
import { t, tServer } from "../lib/i18n";

const TOKEN_KEY = "dermaxai.token";

export class ApiError extends Error {
  status: number;
  code: string;
  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setToken(token: string | null) {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

let onUnauthorized: (() => void) | null = null;
export function setUnauthorizedHandler(fn: () => void) {
  onUnauthorized = fn;
}

type Options = { method?: string; body?: unknown; form?: FormData; query?: Record<string, unknown> };

/** Bản tĩnh (GitHub Pages): không có máy chủ, chỉ đọc số liệu công khai đã xuất sẵn. */
export const STATIC_SITE = import.meta.env.VITE_STATIC === "1";

export async function api<T = any>(path: string, opts: Options = {}): Promise<T> {
  if (STATIC_SITE) {
    if (path === "/public/summary") return (await fetch(`${import.meta.env.BASE_URL}summary.json`)).json();
    throw new ApiError(0, "STATIC", t("Bản trên GitHub Pages chỉ có trang giới thiệu."));
  }
  let url = `/api/v1${path}`;
  if (opts.query) {
    const params = new URLSearchParams();
    for (const [k, v] of Object.entries(opts.query)) {
      if (v !== undefined && v !== null && v !== "") params.set(k, String(v));
    }
    const qs = params.toString();
    if (qs) url += `?${qs}`;
  }
  const headers: Record<string, string> = {};
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  let body: BodyInit | undefined;
  if (opts.form) body = opts.form;
  else if (opts.body !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(opts.body);
  }
  let res: Response;
  try {
    res = await fetch(url, { method: opts.method ?? (body ? "POST" : "GET"), headers, body });
  } catch {
    throw new ApiError(0, "NETWORK", t("Không kết nối được máy chủ"));
  }
  if (res.status === 204) return undefined as T;
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const err = data?.error ?? {};
    if (res.status === 401 && token && onUnauthorized) onUnauthorized();
    throw new ApiError(res.status, err.code ?? "ERROR", err.message ? tServer(err.message) : t("Lỗi {n}", { n: res.status }));
  }
  return data as T;
}

// Ảnh cần JWT nên không dùng thẳng <img src>: tải blob rồi tạo object URL.
const blobCache = new Map<string, string>();
export async function imageUrl(path: string): Promise<string> {
  const hit = blobCache.get(path);
  if (hit) return hit;
  const token = getToken();
  const res = await fetch(`/api/v1${path}`, { headers: token ? { Authorization: `Bearer ${token}` } : {} });
  if (!res.ok) throw new ApiError(res.status, "IMAGE", t("Không tải được ảnh"));
  const url = URL.createObjectURL(await res.blob());
  blobCache.set(path, url);
  return url;
}

/** Tải tệp cần JWT (Word, Excel) rồi mở hộp lưu của trình duyệt. */
export async function download(path: string, query?: Record<string, unknown>): Promise<void> {
  let url = `/api/v1${path}`;
  if (query) {
    const params = new URLSearchParams();
    for (const [k, v] of Object.entries(query)) if (v !== undefined && v !== null && v !== "") params.set(k, String(v));
    if (params.toString()) url += `?${params}`;
  }
  const token = getToken();
  const res = await fetch(url, { headers: token ? { Authorization: `Bearer ${token}` } : {} });
  if (!res.ok) {
    const data = await res.json().catch(() => null);
    throw new ApiError(res.status, data?.error?.code ?? "ERROR", data?.error?.message ? t(data.error.message) : t("Lỗi {n}", { n: res.status }));
  }
  const cd = res.headers.get("Content-Disposition") ?? "";
  const star = /filename\*=UTF-8''([^;]+)/.exec(cd);
  const plain = /filename="([^"]+)"/.exec(cd);
  const name = star ? decodeURIComponent(star[1]) : plain ? plain[1] : "download";
  const href = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = href;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(href), 2000);
}
