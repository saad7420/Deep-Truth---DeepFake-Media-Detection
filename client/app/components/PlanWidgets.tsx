"use client";

/* ============================================================================
   DEEP TRUTH — PLAN WIDGETS
   UsageMeter       compact "used / limit" bar for the top navigation
   UsageBanner      dashboard strip: plan, usage, reset date, upgrade
   PlanLimitDialog  opens whenever the API refuses an upload for a plan limit
                    (PLAN_LIMIT_EVENT from lib/api-client.ts)
   ========================================================================= */

import Link from "next/link";
import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { Sparkles, X } from "lucide-react";

import { useAuth } from "@/app/hooks/use-auth";
import { PLAN_LIMIT_EVENT } from "@/app/lib/api-client";
import { cn } from "@/app/lib/utils";

function pctUsed(used: number, limit: number) {
  return limit > 0 ? Math.min(100, (used / limit) * 100) : 0;
}

function barTone(p: number) {
  return p >= 100 ? "bg-red-500" : p >= 80 ? "bg-amber-400" : "bg-indigo-500";
}

export function resetDate(periodEnd: string) {
  const d = new Date(periodEnd.replace(" ", "T") + "Z");
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

/* ── Top-nav meter ───────────────────────────────────────────────────────── */

export function UsageMeter({ className }: { className?: string }) {
  const { account } = useAuth();
  if (!account) return null;
  const { used, limit } = account.usage;
  const p = pctUsed(used, limit);
  return (
    <Link
      href="/plans"
      title={`${account.planName} plan · ${used.toLocaleString()} of ${limit.toLocaleString()} detections used this month`}
      className={cn("items-center gap-3 rounded-full px-2 py-1.5 transition-colors hover:bg-slate-800/50", className)}
    >
      <span className="h-1.5 w-24 overflow-hidden rounded-full bg-slate-800">
        <span className={cn("block h-full rounded-full", barTone(p))} style={{ width: `${Math.max(p, used ? 4 : 0)}%` }} />
      </span>
      <span className="tabular whitespace-nowrap text-sm text-slate-400">
        {used.toLocaleString()} / {limit.toLocaleString()} detections
      </span>
    </Link>
  );
}

/* ── Dashboard banner ────────────────────────────────────────────────────── */

export function UsageBanner() {
  const { account } = useAuth();
  if (!account) return null;
  const { used, limit, periodEnd, maxMediaSeconds } = account.usage;
  const p = pctUsed(used, limit);
  const left = Math.max(0, limit - used);
  const free = account.plan === "free";

  return (
    <div className="panel flex flex-col gap-5 p-6 md:flex-row md:items-center">
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-3">
          <span className="rounded-full bg-indigo-500/10 px-3 py-1 text-xs font-bold uppercase tracking-[0.1em] text-indigo-400">
            {account.planName} plan
          </span>
          <p className="text-sm text-slate-400">
            <span className="font-semibold text-white">{left.toLocaleString()}</span> of {limit.toLocaleString()} detections left
            this month · up to {Math.round(maxMediaSeconds / 60)} min per voice or video file · resets {resetDate(periodEnd)}
          </p>
        </div>
        <div className="mt-4 h-2 overflow-hidden rounded-full bg-slate-800">
          <div className={cn("h-full rounded-full transition-all", barTone(p))} style={{ width: `${p}%` }} />
        </div>
      </div>
      {account.plan !== "enterprise" && (
        <Link href="/plans" className="pill-btn pill-primary shrink-0 self-start md:self-center">
          {free ? "Upgrade plan" : "Change plan"}
          <span className="pill-dot">
            <Sparkles className="h-4 w-4" />
          </span>
        </Link>
      )}
    </div>
  );
}

/* ── Upgrade dialog ──────────────────────────────────────────────────────── */

export function PlanLimitDialog() {
  const [message, setMessage] = useState<string | null>(null);
  const router = useRouter();

  useEffect(() => {
    const on = (e: Event) => setMessage((e as CustomEvent<string>).detail);
    window.addEventListener(PLAN_LIMIT_EVENT, on);
    return () => window.removeEventListener(PLAN_LIMIT_EVENT, on);
  }, []);

  useEffect(() => {
    if (!message) return;
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setMessage(null);
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [message]);

  if (!message) return null;

  return (
    <div className="fixed inset-0 z-[100] grid place-items-center bg-[#011325]/60 p-4 backdrop-blur-sm" onClick={() => setMessage(null)}>
      <div
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="plan-limit-title"
        onClick={(e) => e.stopPropagation()}
        className="panel animate-fade-up relative w-full max-w-md p-8 shadow-2xl"
      >
        <button
          onClick={() => setMessage(null)}
          aria-label="Close"
          className="absolute right-4 top-4 rounded-full p-2 text-slate-500 hover:bg-slate-800 hover:text-white"
        >
          <X className="h-4 w-4" />
        </button>
        <span className="grid h-12 w-12 place-items-center rounded-full bg-indigo-500/10">
          <Sparkles className="h-6 w-6 text-indigo-400" />
        </span>
        <h2 id="plan-limit-title" className="mt-5 text-2xl font-semibold tracking-tight text-white">
          Time to upgrade
        </h2>
        <p className="mt-3 text-[15px] leading-relaxed text-slate-400">{message}</p>
        <div className="mt-7 flex flex-wrap gap-3">
          <button
            onClick={() => {
              setMessage(null);
              router.push("/plans");
            }}
            className="flex h-12 flex-1 items-center justify-center rounded-full bg-indigo-600 px-6 font-semibold text-snow hover:bg-indigo-500"
          >
            See plans
          </button>
          <button onClick={() => setMessage(null)} className="pill-btn pill-outline h-12 justify-center px-6">
            Not now
          </button>
        </div>
      </div>
    </div>
  );
}
