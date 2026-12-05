"use client";

/* ============================================================================
   DEEP TRUTH — HERO SCANNER
   ----------------------------------------------------------------------------
   The landing page's upload panel. It is a thin view over the same pieces the
   Forensics Hub uses, so nothing about submission is duplicated:

     validateFile / inferMediaType   same type and size rules as the gateway
     useCreateCase                   POST /api/cases (multipart, with progress)
     useJobStream + useCase          live job state over SSE, polling as backup

   The server queues the analysis itself on upload, so this component only
   tracks one case id and renders whatever the API says about it.
   ========================================================================= */

import { useCallback, useRef, useState } from "react";
import Link from "next/link";
import {
  ArrowRight,
  FileAudio,
  FileVideo,
  Image as ImageIcon,
  Loader2,
  RotateCcw,
  ScanLine,
  UploadCloud,
  X,
} from "lucide-react";

import { JobBadge, JobStatusPanel } from "@/app/components/JobStatus";
import { useAuth } from "@/app/hooks/use-auth";
import { useCase, useCreateCase, useJobStream } from "@/app/hooks/use-cases";
import { agreementText, readAnalysis } from "@/app/lib/analysis";
import {
  ACCEPT_ATTRIBUTE,
  MAX_FILE_MB,
  formatBytes,
  inferMediaType,
  validateFile,
} from "@/app/lib/api-client";
import { cn } from "@/app/lib/utils";
import { VERDICT, riskTone, type MediaType } from "@/app/shared/schema";

const KINDS: { id: MediaType; icon: typeof ImageIcon; label: string; formats: string }[] = [
  { id: "image", icon: ImageIcon, label: "Image", formats: "JPG · PNG · WEBP · BMP · TIFF" },
  { id: "video", icon: FileVideo, label: "Video", formats: "MP4 · MOV · AVI · WEBM · MKV" },
  { id: "audio", icon: FileAudio, label: "Audio", formats: "WAV · MP3 · FLAC · OGG · M4A" },
];

export function HeroScanner() {
  const { operator, isAuthenticated } = useAuth();
  const inputRef = useRef<HTMLInputElement>(null);

  const [file, setFile] = useState<File | null>(null);
  const [mediaType, setMediaType] = useState<MediaType>("image");
  const [fileError, setFileError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [progress, setProgress] = useState(0);
  const [caseId, setCaseId] = useState<string | null>(null);

  const createCase = useCreateCase(setProgress);
  const { data: tracked } = useCase(caseId ?? undefined);
  useJobStream(caseId ?? undefined);

  const pick = useCallback((picked: File) => {
    const detected = inferMediaType(picked);
    setFile(picked);
    setMediaType(detected);
    setFileError(validateFile(picked, detected));
  }, []);

  function chooseKind(kind: MediaType) {
    setMediaType(kind);
    if (file) setFileError(validateFile(file, kind));
  }

  function reset() {
    setFile(null);
    setFileError(null);
    setProgress(0);
    setCaseId(null);
    createCase.reset();
    if (inputRef.current) inputRef.current.value = "";
  }

  function submit() {
    if (!file || fileError) return;
    const title = file.name.replace(/\.[^.]+$/, "").slice(0, 200) || "Untitled evidence";
    createCase.mutate(
      { title, mediaType, file, userId: operator?.id },
      { onSuccess: (created) => setCaseId(created.caseId) },
    );
  }

  const uploading = createCase.isPending;

  return (
    <div className="panel relative h-full overflow-hidden">
      <div>
        <div className="flex items-center justify-between border-b border-slate-800 px-6 py-4">
          <span className="flex items-center gap-3">
            <span className="grid h-9 w-9 place-items-center rounded-full bg-indigo-500/10">
              <ScanLine className="h-4 w-4 text-indigo-400" />
            </span>
            <span>
              <span className="block text-base font-semibold tracking-tight text-white">Analyse a file</span>
              <span className="block text-xs text-slate-500">Image, video or audio · up to {MAX_FILE_MB} MB</span>
            </span>
          </span>
        </div>

        <div className="p-6">
          {tracked ? (
            <TrackedCase onReset={reset} caseData={tracked} />
          ) : (
            <>
              {/* Drop zone */}
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragging(false);
                  const dropped = e.dataTransfer.files?.[0];
                  if (dropped) pick(dropped);
                }}
                className={cn(
                  "relative overflow-hidden rounded-2xl border-2 border-dashed transition-colors",
                  dragging
                    ? "border-indigo-400 bg-indigo-500/5"
                    : fileError
                      ? "border-red-500/50 bg-red-500/5"
                      : "border-slate-700 bg-slate-950/40 hover:border-indigo-400",
                )}
              >
                <input
                  ref={inputRef}
                  type="file"
                  accept={ACCEPT_ATTRIBUTE}
                  disabled={uploading}
                  onChange={(e) => {
                    const picked = e.target.files?.[0];
                    if (picked) pick(picked);
                  }}
                  className="absolute inset-0 z-10 cursor-pointer opacity-0 disabled:cursor-not-allowed"
                  aria-label="Choose an image, video or audio file to analyse"
                />
                {!dragging && !file && <span aria-hidden className="scan-sweep" />}

                {file ? (
                  <div className="flex items-center gap-3 p-4">
                    <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-md border border-slate-800 bg-slate-900">
                      {(() => {
                        const Icon = KINDS.find((k) => k.id === mediaType)!.icon;
                        return <Icon className="h-5 w-5 text-cyan-400" />;
                      })()}
                    </div>
                    <div className="min-w-0 flex-1 text-left">
                      <p className="truncate text-sm font-medium text-white">{file.name}</p>
                      <p className="font-mono text-[11px] text-slate-500">{formatBytes(file.size)}</p>
                    </div>
                    {!uploading && (
                      <button
                        type="button"
                        onClick={reset}
                        aria-label="Remove selected file"
                        className="relative z-20 rounded-md p-1.5 text-slate-500 hover:bg-slate-800 hover:text-white"
                      >
                        <X className="h-4 w-4" />
                      </button>
                    )}
                  </div>
                ) : (
                  <div className="pointer-events-none flex flex-col items-center gap-3 px-6 py-12 text-center">
                    <span className="grid h-14 w-14 place-items-center rounded-full bg-indigo-500/10">
                      <UploadCloud className="h-6 w-6 text-indigo-400" />
                    </span>
                    <div>
                      <p className="text-base font-semibold text-white">Drop evidence here</p>
                      <p className="mt-1 text-sm text-slate-500">or click to choose a file</p>
                    </div>
                  </div>
                )}
              </div>

              {/* Modality — auto-detected, can be corrected */}
              <div role="radiogroup" aria-label="Media type" className="mt-3 grid grid-cols-3 gap-2">
                {KINDS.map((k) => {
                  const active = mediaType === k.id;
                  return (
                    <button
                      key={k.id}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      disabled={uploading}
                      onClick={() => chooseKind(k.id)}
                      className={cn(
                        "rounded-xl border px-3 py-2.5 text-left transition-colors",
                        active
                          ? "border-indigo-500/60 bg-indigo-500/10"
                          : "border-slate-800 hover:border-slate-700",
                      )}
                    >
                      <span className={cn("flex items-center gap-1.5 text-sm font-semibold", active ? "text-indigo-300" : "text-slate-300")}>
                        <k.icon className="h-3.5 w-3.5" />
                        {k.label}
                      </span>
                      <span className="mt-0.5 block truncate text-[11px] text-slate-500">
                        {k.formats}
                      </span>
                    </button>
                  );
                })}
              </div>

              {fileError && (
                <p className="mt-3 rounded-md border border-red-500/20 bg-red-500/10 px-3 py-2 text-xs leading-relaxed text-red-300">
                  {fileError}
                </p>
              )}
              {createCase.isError && (
                <p className="mt-3 rounded-md border border-red-500/20 bg-red-500/10 px-3 py-2 text-xs leading-relaxed text-red-300">
                  {createCase.error.message}
                </p>
              )}

              {uploading ? (
                <div className="mt-4 space-y-2">
                  <div className="flex justify-between font-mono text-[11px] text-slate-400">
                    <span>Uploading</span>
                    <span className="tabular">{progress}%</span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-emerald-400 transition-all duration-200"
                      style={{ width: `${progress}%` }}
                    />
                  </div>
                </div>
              ) : !isAuthenticated ? (
                <div className="mt-5 space-y-3">
                  <Link
                    href="/login?mode=signup&next=/dashboard"
                    className="flex h-12 w-full items-center justify-center gap-2 rounded-full bg-indigo-600 text-[15px] font-semibold text-snow transition-colors hover:bg-indigo-500"
                  >
                    Create a free account to analyse
                    <ArrowRight className="h-4 w-4" />
                  </Link>
                  <p className="text-center text-sm text-slate-500">
                    50 free detections a month ·{" "}
                    <Link href="/login?next=/dashboard" className="font-semibold text-indigo-400 hover:text-indigo-300">
                      Sign in
                    </Link>
                  </p>
                </div>
              ) : (
                <button
                  type="button"
                  onClick={submit}
                  disabled={!file || Boolean(fileError)}
                  className="mt-5 flex h-12 w-full items-center justify-center gap-2 rounded-full bg-indigo-600 text-[15px] font-semibold text-snow transition-colors hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  Analyse evidence
                  <ArrowRight className="h-4 w-4" />
                </button>
              )}
              <p className="mt-3 text-center text-xs leading-relaxed text-slate-500">
                The file is checked by its bytes, stored with its case, and analysed on this
                server. Nothing is sent to a third party.
              </p>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

/* ── After upload: live state, then the verdict ─────────────────────────── */

function TrackedCase({
  caseData,
  onReset,
}: {
  caseData: NonNullable<ReturnType<typeof useCase>["data"]>;
  onReset: () => void;
}) {
  const view = readAnalysis(caseData.analysisResults);
  const processing = caseData.status === "processing";
  const meta = VERDICT[caseData.status];
  const band =
    caseData.analysisResults.find((r) => r.details?.tier === "summary")?.details?.verdict_label ??
    meta.label;
  const agreement = agreementText(view.summary?.evidence);
  const tone = riskTone(caseData.riskScore);

  return (
    <div className="space-y-4" aria-live="polite">
      <div className="flex items-center justify-between gap-3">
        <div className="min-w-0">
          <p className="font-mono text-[11px] text-slate-500">{caseData.caseId}</p>
          <p className="truncate text-sm font-medium text-white">{caseData.title}</p>
        </div>
        <JobBadge job={caseData.job} />
      </div>

      {processing ? (
        <div className="space-y-3">
          <div className="flex items-center gap-2 text-sm text-slate-300">
            <Loader2 className="h-4 w-4 animate-spin text-cyan-400" />
            Running the {caseData.mediaType} models
          </div>
          <div className="shimmer h-1 overflow-hidden rounded-full bg-slate-800" />
          <JobStatusPanel job={caseData.job} />
          <p className="text-[11px] leading-relaxed text-slate-600">
            On a CPU-only server an image takes about a minute and a video several minutes. You can
            leave this page; the case keeps running and stays in the archive.
          </p>
        </div>
      ) : caseData.status === "failed" ? (
        <JobStatusPanel job={caseData.job} />
      ) : (
        <div className={cn("rounded-lg border p-4", meta.border, meta.bg)}>
          <p className={cn("font-mono text-[10px] uppercase tracking-[0.18em]", meta.text)}>
            {meta.label}
          </p>
          <div className="mt-1 flex items-baseline gap-3">
            <span className={cn("tabular text-4xl font-bold", tone.text)}>
              {caseData.riskScore.toFixed(1)}
              <span className="text-lg">%</span>
            </span>
            <span className="text-sm text-slate-300">{band}</span>
          </div>
          <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-slate-800">
            <div
              className={cn("h-full rounded-full bg-gradient-to-r", tone.bar)}
              style={{ width: `${Math.min(100, Math.max(0, caseData.riskScore))}%` }}
            />
          </div>
          {agreement && <p className="mt-2 font-mono text-[11px] text-slate-400">{agreement}</p>}
        </div>
      )}

      <div className="flex gap-2">
        <Link
          href={`/cases/${caseData.caseId}`}
          className="flex h-10 flex-1 items-center justify-center gap-2 rounded-md border border-slate-700 text-sm text-slate-200 transition-colors hover:border-slate-500 hover:text-white"
        >
          {processing ? "Open case" : "Full report"}
          <ArrowRight className="h-4 w-4" />
        </Link>
        <button
          type="button"
          onClick={onReset}
          className="flex h-10 items-center justify-center gap-2 rounded-md border border-slate-800 px-3 text-sm text-slate-400 transition-colors hover:text-white"
        >
          <RotateCcw className="h-4 w-4" />
          New
        </button>
      </div>
    </div>
  );
}
