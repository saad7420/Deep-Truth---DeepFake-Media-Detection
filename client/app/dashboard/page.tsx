"use client";

/* ============================================================================
   DEEP TRUTH — OVERVIEW (dashboard)
   ----------------------------------------------------------------------------
   The console's home. The first thing on the page is the thing people come
   here to do — check a file — with the system's live state beside it. Below:
   verdict totals, the distribution, the media mix and the newest cases, all
   from GET /stats and GET /cases. Nothing on this page is invented: a tile
   with no data shows a dash.
   ========================================================================= */

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Activity, ArrowRight, Database, Link2, Loader2 } from "lucide-react";

import AppShell from "@/app/components/AppShell";
import { CaseTable } from "@/app/components/CaseTable";
import { HeroScanner } from "@/app/components/HeroScanner";
import { PillLink } from "@/app/components/Navigation";
import { UsageBanner } from "@/app/components/PlanWidgets";
import { EmptyState, PageHeader, Panel, PanelHeading } from "@/app/components/Primitives";
import { Button } from "@/app/components/ui/button";
import { useAuth } from "@/app/hooks/use-auth";
import { useCases, useHealth, useJobStream, useQueueOverview, useStats } from "@/app/hooks/use-cases";
import { useToast } from "@/app/hooks/use-toast";
import { casesApi } from "@/app/lib/api-client";
import { riskColour } from "@/app/lib/analysis";
import { cn } from "@/app/lib/utils";
import type { MediaType } from "@/app/shared/schema";

/* Checkpoints shipped per stream (checkpoints/ directory). */
const MODEL_GROUPS = [
  { label: "Video · ViViT", count: 6 },
  { label: "Image · ViT", count: 8 },
  { label: "Voice · WavLM", count: 4 },
  { label: "Noise · SRM", count: 1 },
];

export default function DashboardPage() {
  useJobStream();
  const { data: stats, isLoading: statsLoading } = useStats();
  const { data: list, isLoading: listLoading, isError, error, refetch } = useCases({ pageSize: 6 });

  const total = stats?.totalCases ?? 0;
  const pct = (n?: number) => (total > 0 && typeof n === "number" ? `${Math.round((n / total) * 100)}% of all cases` : "No cases yet");
  const v = (n?: number) => (statsLoading ? "—" : (n ?? 0).toLocaleString());
  const mix = stats?.byMediaType ?? { image: 0, video: 0, audio: 0 };

  return (
    <AppShell width="wide">
      <PageHeader
        eyebrow="Dashboard"
        title="Command Center"
        description="Check a file, and see everything Deep Truth has analysed so far — live from the detection engine."
        actions={
          <PillLink href="/cases" variant="outline">
            All cases
          </PillLink>
        }
      />

      <UsageBanner />

      {/* ── Verdict totals ────────────────────────────────────────────────── */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Kpi label="Cases analysed" value={v(stats?.totalCases)} hint={`${mix.image} image · ${mix.audio} audio · ${mix.video} video`} dot="bg-indigo-400" href="/cases" />
        <Kpi label="Manipulated" value={v(stats?.manipulated)} hint={pct(stats?.manipulated)} dot="bg-red-400" tone="text-red-400" href="/cases?status=manipulated" />
        <Kpi label="Authentic" value={v(stats?.authentic)} hint={pct(stats?.authentic)} dot="bg-emerald-400" tone="text-emerald-400" href="/cases?status=authentic" />
        <Kpi label="Needs review" value={v(stats?.inconclusive)} hint={pct(stats?.inconclusive)} dot="bg-amber-400" tone="text-amber-400" href="/cases?status=inconclusive" />
      </div>

      {/* ── Analyse + system ──────────────────────────────────────────────── */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[1.45fr_1fr]">
        <HeroScanner />
        <div className="space-y-4">
          <SystemPanel />
          <LinkPanel />
        </div>
      </div>

      {/* ── Distribution + risk/mix ───────────────────────────────────────── */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[1.6fr_1fr]">
        <Panel className="p-6">
          <div className="mb-6 flex items-center justify-between">
            <div>
              <p className="eyebrow mb-2">Outcomes</p>
              <h2 className="text-xl font-semibold tracking-tight text-white">Verdict distribution</h2>
            </div>
            <Link href="/analytics" className="inline-flex items-center gap-1 text-sm font-semibold text-indigo-400 hover:text-indigo-300">
              Full analytics <ArrowRight className="h-4 w-4" />
            </Link>
          </div>
          <Distribution
            loading={statsLoading}
            segments={[
              { label: "Manipulated", value: stats?.manipulated ?? 0, color: "bg-red-400" },
              { label: "Authentic", value: stats?.authentic ?? 0, color: "bg-emerald-400" },
              { label: "Needs review", value: stats?.inconclusive ?? 0, color: "bg-amber-400" },
              { label: "Failed", value: stats?.failed ?? 0, color: "bg-slate-500" },
              { label: "Processing", value: stats?.processing ?? 0, color: "bg-sky-400" },
            ]}
          />
        </Panel>

        <Panel className="grid grid-cols-[128px_1fr] items-center gap-6 p-6">
          <RiskRing value={stats?.avgRiskScore} loading={statsLoading} />
          <div className="space-y-3.5">
            <div>
              <p className="eyebrow mb-2">Media mix</p>
              <h2 className="text-xl font-semibold tracking-tight text-white">What&apos;s been checked</h2>
            </div>
            {([
              ["Image", mix.image],
              ["Audio", mix.audio],
              ["Video", mix.video],
            ] as const).map(([label, n]) => (
              <div key={label} className="text-sm text-slate-400">
                <div className="flex justify-between">
                  <span>{label}</span>
                  <span className="tabular font-semibold text-white">{n}</span>
                </div>
                <div className="mt-1.5 h-1.5 rounded-full bg-slate-800">
                  <div className="h-full rounded-full bg-indigo-500" style={{ width: total ? `${(n / total) * 100}%` : 0 }} />
                </div>
              </div>
            ))}
          </div>
        </Panel>
      </div>

      {/* ── Recent cases ──────────────────────────────────────────────────── */}
      <Panel className="overflow-hidden">
        <PanelHeading
          icon={Database}
          title="Recent cases"
          hint="Newest first · updates live while cases are analysing"
          action={
            <Link href="/cases" className="inline-flex items-center gap-1 text-sm font-semibold text-indigo-400 hover:text-indigo-300">
              View all <ArrowRight className="h-4 w-4" />
            </Link>
          }
        />
        <CaseTable
          cases={list?.cases ?? []}
          isLoading={listLoading}
          isError={isError}
          errorMessage={error?.message}
          onRetry={() => refetch()}
          empty={
            <EmptyState
              icon={Database}
              title="No cases yet"
              description="Drop a file in the scanner above to open the first case."
            />
          }
        />
      </Panel>
    </AppShell>
  );
}

/* ── Analyse from a link (file uploads go through HeroScanner above) ─────── */

function LinkPanel() {
  const router = useRouter();
  const { toast } = useToast();
  const { operator } = useAuth();
  const [url, setUrl] = useState("");
  const [urlType, setUrlType] = useState<MediaType>("image");

  const fromUrl = useMutation({
    mutationFn: () =>
      casesApi.createFromUrl({
        title: url.split("?")[0].split("/").pop() || "Linked media",
        mediaType: urlType,
        mediaUrl: url.trim(),
        userId: operator?.id,
      }),
    onSuccess: (c) => router.push(`/cases/${c.caseId}`),
    onError: (e: Error) => toast({ title: "Couldn't analyse that link", description: e.message, variant: "destructive" }),
  });

  return (
    <Panel className="overflow-hidden">
      <PanelHeading icon={Link2} title="Analyse from a link" hint="Seen this file before? The saved verdict is returned instantly." />
      <form
        className="space-y-3 p-6"
        onSubmit={(e) => {
          e.preventDefault();
          if (url.trim() && !fromUrl.isPending) fromUrl.mutate();
        }}
      >
        <input
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          placeholder="https://…/media.jpg"
          aria-label="Media link"
          className="w-full rounded-xl border border-slate-800 bg-slate-950 px-4 py-3 text-sm text-slate-100 placeholder:text-slate-600 focus:border-indigo-400 focus:outline-none"
        />
        <div className="flex gap-2">
          <select
            value={urlType}
            onChange={(e) => setUrlType(e.target.value as MediaType)}
            aria-label="Media type"
            className="rounded-full border border-slate-800 bg-slate-950 px-3 text-sm text-slate-300"
          >
            <option value="image">Image</option>
            <option value="video">Video</option>
            <option value="audio">Audio</option>
          </select>
          <Button type="submit" disabled={!url.trim() || fromUrl.isPending} className="flex-1 rounded-full bg-indigo-600 font-semibold text-snow hover:bg-indigo-500">
            {fromUrl.isPending ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : <Link2 className="mr-2 h-4 w-4" />}
            Fetch and analyse
          </Button>
        </div>
      </form>
    </Panel>
  );
}

/* ── System: is the engine up, and is anything waiting ───────────────────── */

function SystemPanel() {
  const { data: health, isError, isLoading } = useHealth();
  const { data: queue } = useQueueOverview();

  const online = !isError && health?.status === "ok";
  const workers = health?.workers ?? 0;
  const statusText = isLoading ? "Connecting" : online ? "All services running" : isError ? "Server unreachable" : workers === 0 ? "No worker running" : "Degraded";

  return (
    <Panel className="overflow-hidden">
      <PanelHeading
        icon={Activity}
        title="System"
        action={
          <span className={cn("inline-flex items-center gap-1.5 text-xs", online ? "text-emerald-400" : "text-amber-400")}>
            <span className={cn("h-1.5 w-1.5 rounded-full", online ? "bg-emerald-400" : "bg-amber-400")} />
            {statusText}
          </span>
        }
      />
      <div className="px-6 pb-2 pt-1">
        {[
          ["Analysis workers", isError ? "—" : `${workers} online`],
          ["Queue", queue ? `${queue.pendingDepth} waiting` : "—"],
          ["Database · cache", isError ? "—" : `${health?.db === "ok" ? "OK" : "Down"} · ${health?.redis === "ok" ? "OK" : "Down"}`],
        ].map(([k, val]) => (
          <div key={k} className="flex justify-between border-b border-slate-800 py-3 text-sm last:border-b-0">
            <span className="text-slate-400">{k}</span>
            <span className="tabular font-semibold text-white">{val}</span>
          </div>
        ))}
      </div>
      <div className="grid grid-cols-2 gap-2 px-6 pb-6">
        {MODEL_GROUPS.map((m) => (
          <div key={m.label} className="rounded-xl bg-slate-800/40 px-4 py-3">
            <p className="text-xs font-medium text-slate-400">{m.label}</p>
            <p className="tabular mt-1 text-lg font-semibold text-white">
              {m.count} <span className="text-[11px] font-normal text-slate-500">{m.count === 1 ? "model" : "models"}</span>
            </p>
          </div>
        ))}
      </div>
    </Panel>
  );
}

/* ── Pieces ──────────────────────────────────────────────────────────────── */

function Kpi({ label, value, hint, dot, tone, href }: { label: string; value: string; hint: string; dot: string; tone?: string; href: string }) {
  return (
    <Link href={href} className="block">
      <Panel className="panel-hover h-full p-6">
        <p className="flex items-center gap-2 text-sm font-medium text-slate-400">
          <span className={cn("h-2 w-2 rounded-full", dot)} />
          {label}
        </p>
        <p className={cn("tabular mb-2 mt-4 text-5xl font-semibold tracking-[-0.04em]", tone ?? "text-white")}>{value}</p>
        <p className="text-sm text-slate-500">{hint}</p>
      </Panel>
    </Link>
  );
}

function Distribution({ segments, loading }: { segments: { label: string; value: number; color: string }[]; loading?: boolean }) {
  const total = segments.reduce((s, x) => s + x.value, 0);
  if (loading) return <div className="h-3.5 w-full animate-pulse rounded-full bg-slate-800" />;
  if (total === 0) return <p className="py-6 text-center text-sm text-slate-500">The distribution appears after your first case settles.</p>;

  const shown = segments.filter((s) => s.value > 0 || s.label !== "Processing");
  return (
    <div className="space-y-4">
      <div className="flex h-3 w-full gap-0.5 overflow-hidden rounded-full bg-slate-800">
        {segments
          .filter((s) => s.value > 0)
          .map((s) => (
            <div key={s.label} className={cn("h-full", s.color)} style={{ width: `${(s.value / total) * 100}%` }} title={`${s.label}: ${s.value}`} />
          ))}
      </div>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {shown.map((s) => (
          <div key={s.label} className="text-sm text-slate-400">
            <span className={cn("mr-2 inline-block h-2 w-2 rounded-full", s.color)} />
            {s.label}
            <p className="tabular mt-1 text-2xl font-semibold tracking-tight text-white">{s.value}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

function RiskRing({ value, loading }: { value?: number; loading?: boolean }) {
  const v = Math.max(0, Math.min(100, value ?? 0));
  const color = riskColour(v);
  return (
    <div
      className="grid h-32 w-32 place-items-center rounded-full"
      style={{ background: `conic-gradient(${color} 0 ${v * 3.6}deg, var(--color-slate-800) ${v * 3.6}deg 360deg)` }}
    >
      <div className="grid h-[104px] w-[104px] place-items-center rounded-full bg-slate-900 text-center">
        <div>
          <p className="tabular text-3xl font-semibold tracking-tight text-white">{loading ? "—" : v.toFixed(1)}</p>
          <p className="text-[10px] font-bold uppercase tracking-[0.12em] text-slate-500">Mean risk</p>
        </div>
      </div>
    </div>
  );
}
