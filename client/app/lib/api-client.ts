/* ============================================================================
   DEEP TRUTH — API CLIENT
   ----------------------------------------------------------------------------
   Single source of truth for talking to the FastAPI backend
   (server/app/routers/cases.py + health.py).

   This replaces the older `app/lib/api.ts` and `app/shared/routes.ts`
   contracts, which described a different backend: numeric case ids, a bare
   array from GET /cases, a JSON POST body, and a POST /cases/{id}/process
   endpoint. None of those exist on the real server — ids are strings, the
   list endpoint returns a pagination envelope, uploads are multipart, and
   analysis starts automatically as a BackgroundTask on create.
   ========================================================================= */

import {
  CaseSchema,
  CaseListResponseSchema,
  DashboardStatsSchema,
  HealthResponseSchema,
  JobStateSchema,
  QueueOverviewSchema,
  type Case,
  type CaseListResponse,
  type CaseStatus,
  type DashboardStats,
  type HealthResponse,
  type JobState,
  type MediaType,
  type QueueOverview,
} from "@/app/shared/schema";

/* ── Configuration ───────────────────────────────────────────────────────── */

/** Base URL of the FastAPI service, including the `/api` prefix. */
export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") ?? "http://localhost:8000/api";

/** Origin only — used to resolve `/uploads/...` media URLs. */
export const API_ORIGIN = API_BASE.replace(/\/api$/, "");

/* ── Session token ───────────────────────────────────────────────────────────
   The bearer token from /auth/login or /auth/signup, kept in localStorage and
   sent on every request. A 401 from the API clears it and fires
   AUTH_EXPIRED_EVENT so the console can send the user to sign in. */

const TOKEN_KEY = "deeptruth.token";
export const AUTH_EXPIRED_EVENT = "deeptruth:auth-expired";

export function getToken(): string | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setToken(token: string | null) {
  try {
    if (token) window.localStorage.setItem(TOKEN_KEY, token);
    else window.localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* storage unavailable — the session just won't persist */
  }
}

function authHeaders(): Record<string, string> {
  const t = getToken();
  return t ? { Authorization: `Bearer ${t}` } : {};
}

/** Fired with the server's message when an upload hits a plan limit. */
export const PLAN_LIMIT_EVENT = "deeptruth:plan-limit";

function checkPlanLimit(status: number, message: string) {
  if (typeof window === "undefined") return;
  if (status === 402 || (status === 413 && /plan/i.test(message))) {
    window.dispatchEvent(new CustomEvent(PLAN_LIMIT_EVENT, { detail: message }));
  }
}

function onUnauthorized() {
  if (!getToken()) return;
  setToken(null);
  if (typeof window !== "undefined") window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT));
}

/* ── Error type ──────────────────────────────────────────────────────────── */

export class ApiError extends Error {
  readonly status: number;
  readonly detail: unknown;

  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }

  /** True when the server rejected the file itself (type, size, or contents). */
  get isValidation() {
    return this.status === 422 || this.status === 400;
  }

  get isNotFound() {
    return this.status === 404;
  }

  /**
   * True when the caller is being rate limited.
   *
   * Worth distinguishing from other errors because the correct response is the
   * opposite of the usual one: a 429 must not be retried on the spot, and
   * several console panels poll on intervals that would otherwise keep the
   * bucket permanently empty.
   */
  get isRateLimited() {
    return this.status === 429;
  }

  /** Not signed in, or the session expired. */
  get isUnauthorized() {
    return this.status === 401;
  }

  /** The plan's monthly detections are used up (402) or the media is longer
      than the plan allows (413 with a plan message). */
  get isPlanLimit() {
    return this.status === 402 || (this.status === 413 && /plan/i.test(this.message));
  }
}

/** FastAPI returns errors as `{ detail: string }` or `{ detail: [{msg, loc}] }`. */
function readDetail(body: unknown, fallback: string): string {
  if (typeof body === "string" && body) return body;
  if (body && typeof body === "object" && "detail" in body) {
    const d = (body as { detail: unknown }).detail;
    if (typeof d === "string") return d;
    if (Array.isArray(d)) {
      const first = d[0] as { msg?: string } | undefined;
      if (first?.msg) return first.msg;
    }
  }
  return fallback;
}

/* ── Core fetch ──────────────────────────────────────────────────────────── */

async function request<T>(
  path: string,
  init: RequestInit | undefined,
  parse: (raw: unknown) => T,
): Promise<T> {
  let res: Response;

  try {
    res = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: { Accept: "application/json", ...authHeaders(), ...(init?.headers ?? {}) },
    });
  } catch {
    // Network-level failure: server down, wrong port, or CORS refused.
    throw new ApiError(
      0,
      `Can't reach the analysis server at ${API_ORIGIN}. Start the backend, then try again.`,
    );
  }

  if (res.status === 204) return parse(undefined);

  const body = await res.json().catch(() => null);

  if (!res.ok) {
    if (res.status === 401) onUnauthorized();
    const message = readDetail(body, `Request failed (${res.status})`);
    checkPlanLimit(res.status, message);
    throw new ApiError(res.status, message, body);
  }

  return parse(body);
}

/* ── Query string helper ─────────────────────────────────────────────────── */

export interface CaseListParams {
  page?: number;
  pageSize?: number;
  mediaType?: MediaType;
  status?: CaseStatus;
  /** Free-text search across case titles. */
  q?: string;
}

function toQuery(params: CaseListParams = {}): string {
  const sp = new URLSearchParams();
  if (params.page) sp.set("page", String(params.page));
  if (params.pageSize) sp.set("page_size", String(params.pageSize));
  if (params.mediaType) sp.set("media_type", params.mediaType);
  if (params.status) sp.set("status", params.status);
  if (params.q?.trim()) sp.set("q", params.q.trim());
  const s = sp.toString();
  return s ? `?${s}` : "";
}

/* ── Upload payload ──────────────────────────────────────────────────────── */

export interface CreateCasePayload {
  title: string;
  mediaType: MediaType;
  file: File;
  userId?: string;
  notes?: string;
  /**
   * Page URL this media was captured from. Optional, and only the extension
   * normally sets it: the server uses it as a secondary cache key so the same
   * media encountered again at the same URL resolves without re-downloading
   * and re-analysing it.
   */
  sourceUrl?: string;
}

export interface UpdateCasePayload {
  title?: string;
  status?: CaseStatus;
  riskScore?: number;
  syntheticLikelihood?: number;
  notes?: string;
}

/* ── Endpoints ───────────────────────────────────────────────────────────── */

export const casesApi = {
  /** GET /cases — paginated, filterable. */
  list(params?: CaseListParams): Promise<CaseListResponse> {
    return request(`/cases${toQuery(params)}`, { method: "GET" }, (raw) =>
      CaseListResponseSchema.parse(raw),
    );
  },

  /** GET /cases/{case_id} — looked up by the public `CASE-XXXXXXXX` id. */
  get(caseId: string): Promise<Case> {
    return request(`/cases/${encodeURIComponent(caseId)}`, { method: "GET" }, (raw) =>
      CaseSchema.parse(raw),
    );
  },

  /**
   * POST /cases — multipart upload. Analysis is queued server-side on the
   * BackgroundTask; the case comes back with status `processing` and the
   * caller should poll `get()` until it settles.
   *
   * `onProgress` reports upload progress only (0–100), which is why this one
   * endpoint uses XHR rather than fetch — fetch has no upload progress event.
   */
  /**
   * POST /cases with `media_url` — the server downloads the media itself
   * (and answers instantly if it has seen that URL's bytes before).
   */
  createFromUrl(payload: { title: string; mediaType: MediaType; mediaUrl: string; userId?: string }): Promise<Case> {
    const form = new FormData();
    form.append("title", payload.title);
    form.append("media_type", payload.mediaType);
    form.append("media_url", payload.mediaUrl);
    if (payload.userId) form.append("user_id", payload.userId);
    return request(`/cases`, { method: "POST", body: form }, (raw) => CaseSchema.parse(raw));
  },

  create(payload: CreateCasePayload, onProgress?: (percent: number) => void): Promise<Case> {
    const form = new FormData();
    form.append("title", payload.title);
    form.append("media_type", payload.mediaType);
    form.append("file", payload.file);
    if (payload.userId) form.append("user_id", payload.userId);
    if (payload.notes) form.append("notes", payload.notes);
    if (payload.sourceUrl) form.append("source_url", payload.sourceUrl);

    if (!onProgress) {
      return request(`/cases`, { method: "POST", body: form }, (raw) => CaseSchema.parse(raw));
    }

    return new Promise<Case>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${API_BASE}/cases`);
      xhr.responseType = "json";
      const token = getToken();
      if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);

      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) onProgress(Math.round((e.loaded / e.total) * 100));
      };

      xhr.onload = () => {
        const body = xhr.response;
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(CaseSchema.parse(body));
          } catch (err) {
            reject(new ApiError(xhr.status, "Server returned an unexpected case shape.", err));
          }
        } else {
          if (xhr.status === 401) onUnauthorized();
          const message = readDetail(body, `Upload failed (${xhr.status})`);
          checkPlanLimit(xhr.status, message);
          reject(new ApiError(xhr.status, message, body));
        }
      };

      xhr.onerror = () =>
        reject(new ApiError(0, `Can't reach the analysis server at ${API_ORIGIN}.`));
      xhr.onabort = () => reject(new ApiError(0, "Upload cancelled."));

      xhr.send(form);
    });
  },

  /** PATCH /cases/{case_id} — edit title, notes, or override the verdict. */
  update(caseId: string, payload: UpdateCasePayload): Promise<Case> {
    const body: Record<string, unknown> = {};
    if (payload.title !== undefined) body.title = payload.title;
    if (payload.status !== undefined) body.status = payload.status;
    if (payload.riskScore !== undefined) body.risk_score = payload.riskScore;
    if (payload.syntheticLikelihood !== undefined)
      body.synthetic_likelihood = payload.syntheticLikelihood;
    if (payload.notes !== undefined) body.notes = payload.notes;

    return request(
      `/cases/${encodeURIComponent(caseId)}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      },
      (raw) => CaseSchema.parse(raw),
    );
  },

  /** DELETE /cases/{case_id} — removes the row and the stored evidence file. */
  remove(caseId: string): Promise<void> {
    return request(`/cases/${encodeURIComponent(caseId)}`, { method: "DELETE" }, () => undefined);
  },
};

/* ── Accounts & plans ────────────────────────────────────────────────────── */

export type PlanId = "free" | "starter" | "business" | "enterprise";
export type Billing = "monthly" | "annual";

export interface Account {
  id: string;
  email: string;
  firstName: string | null;
  lastName: string | null;
  name: string;
  plan: PlanId;
  planName: string;
  billing: Billing;
  createdAt: string;
  usage: { used: number; limit: number; maxMediaSeconds: number; periodStart: string; periodEnd: string };
}

export interface Plan {
  id: PlanId;
  name: string;
  tagline: string;
  monthlyPrice: number;
  annualPrice: number;
  annualSavings: number;
  detectionsPerMonth: number;
  maxMediaSeconds: number;
  popular: boolean;
  features: string[];
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const authApi = {
  signup(p: { email: string; password: string; firstName?: string; lastName?: string }) {
    return request(`/auth/signup`, json(p), (raw) => raw as { token: string; user: Account });
  },
  login(p: { email: string; password: string }) {
    return request(`/auth/login`, json(p), (raw) => raw as { token: string; user: Account });
  },
  logout() {
    return request(`/auth/logout`, { method: "POST" }, () => undefined);
  },
  me() {
    return request(`/auth/me`, { method: "GET" }, (raw) => raw as Account);
  },
};

export const plansApi = {
  list() {
    return request(`/plans`, { method: "GET" }, (raw) => raw as { plans: Plan[]; annualDiscount: number; demoBilling: boolean });
  },
  /** DEMO billing — switches plan without payment. */
  change(plan: PlanId, billing: Billing) {
    return request(`/billing/plan`, json({ plan, billing }), (raw) => raw as Account);
  },
};

export const statsApi = {
  /** GET /stats — aggregate counts for the Command Center. */
  get(): Promise<DashboardStats> {
    return request(`/stats`, { method: "GET" }, (raw) => DashboardStatsSchema.parse(raw));
  },
};

export const healthApi = {
  /** GET /health — service, database, Redis, and worker-pool reachability. */
  get(): Promise<HealthResponse> {
    return request(`/health`, { method: "GET" }, (raw) => HealthResponseSchema.parse(raw));
  },
};

/* ── Report download ─────────────────────────────────────────────────────── */

/** Direct URL of a case's PDF. Useful for a link; prefer `downloadCaseReport`. */
export function reportPdfUrl(caseId: string): string {
  return `${API_BASE}/cases/${encodeURIComponent(caseId)}/report.pdf`;
}

/**
 * Download a case's forensic report.
 *
 * Fetched as a blob rather than pointed at with `<a download>`, because the
 * endpoint can legitimately refuse: 409 while a case is still being analysed,
 * 404 for a deleted one, 429 under rate limiting. A plain link navigates the
 * browser to whichever JSON error body comes back, stranding the operator on a
 * page of raw text. Fetching keeps the failure in the UI where it can be
 * explained.
 */
export async function downloadCaseReport(caseId: string): Promise<void> {
  let res: Response;
  try {
    res = await fetch(reportPdfUrl(caseId), { headers: { Accept: "application/pdf", ...authHeaders() } });
  } catch {
    throw new ApiError(0, `Can't reach the analysis server at ${API_ORIGIN}.`);
  }

  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new ApiError(res.status, readDetail(body, `Report failed (${res.status})`), body);
  }

  const blob = await res.blob();
  const href = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = href;
  a.download = `deeptruth-${caseId}.pdf`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  // Revoking immediately can cancel the download in some browsers; one tick
  // is enough for the click to have been handed off.
  setTimeout(() => URL.revokeObjectURL(href), 1000);
}


/* ── Queue ───────────────────────────────────────────────────────────────── */

export const queueApi = {
  /** GET /queue — depth, worker census, cache hit rate. */
  overview(): Promise<QueueOverview> {
    return request(`/queue`, { method: "GET" }, (raw) => QueueOverviewSchema.parse(raw));
  },

  /** GET /queue/cases/{case_id} — one case's live job record. */
  forCase(caseId: string): Promise<JobState> {
    return request(
      `/queue/cases/${encodeURIComponent(caseId)}`,
      { method: "GET" },
      (raw) => JobStateSchema.parse(raw),
    );
  },
};

/* ── Live job events (SSE) ────────────────────────────────────────────────────
   The backend pushes every state transition on `/queue/stream`. This wraps
   `EventSource` so callers get a typed callback and one function to stop.

   EventSource is used rather than a WebSocket because the console only ever
   listens — there is nothing to send upstream — and the browser handles
   reconnection with backoff for free. Note that it cannot carry custom
   headers; that is fine here because the API takes no auth, and it is worth
   knowing before anyone adds a bearer token to this service.

   Callers must keep polling as a fallback. A proxy that buffers responses, a
   sleeping laptop, or a dropped connection can all silence the stream, and a
   verdict that arrives only on a socket nobody is listening to is a verdict
   the operator never sees.
   ------------------------------------------------------------------------- */

export interface JobEvent extends Partial<JobState> {
  caseDbId?: string | null;
}

export interface SubscribeOptions {
  /** Restrict the stream to one case. Omit to receive every transition. */
  caseId?: string;
  onJob?: (event: JobEvent) => void;
  onSnapshot?: (event: JobEvent & { pendingDepth?: number }) => void;
  onError?: (error: Event) => void;
}

/** Opens the stream. Returns an unsubscribe function — always call it on unmount. */
export function subscribeToJobs(options: SubscribeOptions = {}): () => void {
  if (typeof window === "undefined" || typeof EventSource === "undefined") {
    return () => {};
  }

  const qs = options.caseId ? `?case_id=${encodeURIComponent(options.caseId)}` : "";
  const source = new EventSource(`${API_BASE}/queue/stream${qs}`);

  const parse = (raw: string): JobEvent | null => {
    try {
      return JSON.parse(raw) as JobEvent;
    } catch {
      return null;
    }
  };

  source.addEventListener("snapshot", (e) => {
    const payload = parse((e as MessageEvent).data);
    if (payload) options.onSnapshot?.(payload);
  });

  source.addEventListener("job", (e) => {
    const payload = parse((e as MessageEvent).data);
    if (payload) options.onJob?.(payload);
  });

  source.onerror = (e) => options.onError?.(e);

  return () => source.close();
}

/* ── Helpers shared by the UI ────────────────────────────────────────────── */

/** Resolve a stored evidence file to a URL the browser can load. */
export function resolveMediaUrl(fileUrl?: string | null): string | undefined {
  if (!fileUrl) return undefined;
  if (/^https?:\/\//i.test(fileUrl)) return fileUrl;
  return `${API_ORIGIN}${fileUrl.startsWith("/") ? "" : "/"}${fileUrl}`;
}

/** Infer the modality the server expects from the browser's MIME type. */
export function inferMediaType(file: File): MediaType {
  if (file.type.startsWith("video/")) return "video";
  if (file.type.startsWith("audio/")) return "audio";
  return "image";
}

/** MIME types the server accepts, mirrored from analyser.ALLOWED_TYPES. */
export const ACCEPTED_MIME: Record<MediaType, string[]> = {
  image: ["image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff"],
  video: ["video/mp4", "video/quicktime", "video/x-msvideo", "video/webm", "video/x-matroska"],
  audio: ["audio/mpeg", "audio/wav", "audio/x-wav", "audio/flac", "audio/ogg", "audio/mp4"],
};

export const ACCEPT_ATTRIBUTE = Object.values(ACCEPTED_MIME).flat().join(",");

/** Server rejects anything above MAX_FILE_SIZE_MB (default 500). */
export const MAX_FILE_MB = Number(process.env.NEXT_PUBLIC_MAX_FILE_MB ?? 500);

/**
 * Client-side pre-check so an oversized or wrong-typed file fails instantly
 * instead of after a long upload. The server re-validates regardless.
 */
export function validateFile(file: File, mediaType: MediaType): string | null {
  if (!ACCEPTED_MIME[mediaType].includes(file.type)) {
    return `${file.type || "This file type"} isn't supported for ${mediaType}. Accepted: ${ACCEPTED_MIME[
      mediaType
    ]
      .map((m) => m.split("/")[1])
      .join(", ")}.`;
  }
  if (file.size > MAX_FILE_MB * 1024 * 1024) {
    return `File is ${(file.size / 1e6).toFixed(1)} MB. The limit is ${MAX_FILE_MB} MB.`;
  }
  return null;
}

export function formatBytes(bytes?: number | null): string {
  if (!bytes) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}
