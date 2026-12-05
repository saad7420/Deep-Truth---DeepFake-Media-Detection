"use client";

/* ============================================================================
   DEEP TRUTH — HOME
   ----------------------------------------------------------------------------
   Clarity-style layout: a navy hero with the orbiting detector orbs, then one
   alternating section per detector (eyebrow · headline · copy · device orb),
   a live scanner, the pipeline cards, the verdict scale, a navy CTA band and
   the footer. All artwork is CSS/SVG (components/HomeVisuals.tsx).

   Every figure is real: model counts match checkpoints/ and fitted_heads.py,
   and the live counters come from GET /stats (em-dashes when it's offline).
   ========================================================================= */

import Link from "next/link";
import type { LucideIcon } from "lucide-react";
import {
  AudioWaveform,
  ChevronRight,
  Database,
  Fingerprint,
  GitMerge,
  Image as ImageIcon,
  Layers,
  ShieldCheck,
  Video,
} from "lucide-react";

import { HeroScanner } from "@/app/components/HeroScanner";
import { DeviceOrb, HeroOrbit } from "@/app/components/HomeVisuals";
import { Brand, PillLink, PublicHeader } from "@/app/components/Navigation";
import { useStats } from "@/app/hooks/use-cases";
import { cn } from "@/app/lib/utils";

/* ── Content ─────────────────────────────────────────────────────────────── */

const FEATURES: {
  id: string;
  eyebrow: string;
  title: string;
  body: string;
  stats: string[];
  icon: LucideIcon;
}[] = [
  {
    id: "image",
    eyebrow: "Image detection agent",
    title: "Every pixel, questioned",
    body: "Generalist detectors for diffusion and GAN images work alongside face specialists that only weigh in when MTCNN finds a face — so a portrait and a landscape are each judged by the models that know them best.",
    stats: ["8 ViT-B/16 checkpoints", "XGBoost fusion head"],
    icon: ImageIcon,
  },
  {
    id: "video",
    eyebrow: "Video detection agent",
    title: "Every frame, verified",
    body: "Up to four 4-second windows of 16 frames each are read by face-swap specialists and a whole-frame model built for fully generated video. Long clips are sampled, never skipped.",
    stats: ["6 ViViT checkpoints", "Logistic fusion head"],
    icon: Video,
  },
  {
    id: "voice",
    eyebrow: "Voice detection agent",
    title: "The voice behind the voice",
    body: "Four WavLM-Large models, each trained on a different spoofing corpus — ASVspoof 2021, WaveFake, In-the-Wild and Fake-or-Real — score the recording window by window to catch cloned and synthetic speech.",
    stats: ["4 WavLM-Large checkpoints", "Logistic fusion head"],
    icon: AudioWaveform,
  },
  {
    id: "fusion",
    eyebrow: "Audio-visual fusion",
    title: "When picture and sound disagree",
    body: "Real footage dubbed with a cloned voice fools a frames-only detector. For video with a soundtrack, a Gaussian fusion head reads picture and voice together and says which one looks edited — or both.",
    stats: ["Video + audio heads", "Gaussian fusion"],
    icon: GitMerge,
  },
  {
    id: "noise",
    eyebrow: "Noise forensics",
    title: "The sensor's fingerprint",
    body: "SRM filters look for broken camera-noise patterns that editing leaves behind. Shown as supporting evidence in every report — it informs the investigator, it never moves the verdict.",
    stats: ["SRM residual model", "Supporting evidence"],
    icon: Fingerprint,
  },
];

const STEPS: { icon: LucideIcon; t: string; d: string }[] = [
  { icon: ShieldCheck, t: "Check the bytes", d: "Type, size and the file's own signature are verified before a case opens. A ZIP renamed to .jpg is refused." },
  { icon: Database, t: "Queue or replay", d: "Content is hashed. Media seen before is answered from cache at once; anything new becomes a background job." },
  { icon: Layers, t: "Run every model", d: "Frames, faces and soundtrack are sampled and every checkpoint for that modality scores them." },
  { icon: GitMerge, t: "Fuse and report", d: "A trained head turns the readings into one score and band, with a PDF report of every checkpoint." },
];

const BANDS = [
  { range: "≥ 75%", label: "Highly likely manipulated", dot: "bg-red-500", w: "100%" },
  { range: "60 – 75%", label: "Likely manipulated", dot: "bg-red-400", w: "75%" },
  { range: "50 – 60%", label: "Weak evidence — review", dot: "bg-amber-400", w: "60%" },
  { range: "< 50%", label: "Likely authentic", dot: "bg-emerald-500", w: "50%" },
];

/* ── Page ────────────────────────────────────────────────────────────────── */

export default function HomePage() {
  const { data: stats } = useStats();
  const fmt = (n?: number) => (typeof n === "number" ? n.toLocaleString() : "—");

  return (
    <div className="min-h-screen overflow-x-clip bg-slate-950 text-white">
      <PublicHeader />

      {/* ── Hero ──────────────────────────────────────────────────────────── */}
      <section className="force-dark hero-navy relative overflow-hidden pt-[72px]">
        <div className="mx-auto grid min-h-[640px] max-w-7xl grid-cols-1 items-center gap-10 px-4 py-20 sm:px-6 lg:grid-cols-[1.05fr_1fr] lg:px-8 lg:py-24">
          <div className="animate-fade-up">
            <p className="mb-5 text-sm font-semibold uppercase tracking-[0.08em] text-[#7ee2b8]">Deepfake detection</p>
            <h1 className="text-[2.75rem] font-bold leading-[1.04] tracking-[-0.035em] text-white sm:text-6xl lg:text-[4.5rem]">
              Forensic AI, exposing sophisticated deepfakes
            </h1>
            <p className="mt-8 max-w-xl text-[17px] leading-relaxed text-slate-300">
              Deep Truth is powered by <strong className="font-bold text-white">18 specialised detectors</strong> — a
              coordinated bank of image, video and voice models whose readings are weighed by trained fusion heads.
              Drop in a file and get a colour-coded verdict with the evidence behind it, not a bare yes or no.
            </p>
            <div className="mt-10 flex flex-wrap items-center gap-3">
              <PillLink href="#try-it">Analyze a file</PillLink>
              <PillLink href="#how-it-works" variant="outline" className="border-white/30 text-white hover:border-white">
                How it works
              </PillLink>
            </div>
          </div>
          <HeroOrbit className="animate-fade-up [animation-delay:150ms]" />
        </div>
      </section>

      {/* ── One section per detector ──────────────────────────────────────── */}
      <div id="technology" className="scroll-mt-20">
        {FEATURES.map((f, i) => {
          const flip = i % 2 === 1;
          return (
            <section key={f.id} id={f.id} className="border-b border-slate-800/70 py-20 lg:py-28">
              <div className="mx-auto grid max-w-7xl grid-cols-1 items-center gap-14 px-4 sm:px-6 lg:grid-cols-2 lg:px-8">
                <div className={cn(flip && "lg:order-2")}>
                  <p className="eyebrow mb-4">{f.eyebrow}</p>
                  <h2 className="text-4xl font-semibold leading-[1.08] tracking-[-0.03em] text-white sm:text-5xl lg:text-[3.5rem]">
                    {f.title}
                  </h2>
                  <p className="mt-6 max-w-xl text-[17px] leading-relaxed text-slate-400">{f.body}</p>
                  <div className="mt-8 flex flex-wrap gap-2">
                    {f.stats.map((s) => (
                      <span key={s} className="rounded-full border border-slate-800 bg-slate-900 px-4 py-2 text-sm font-semibold text-slate-300">
                        {s}
                      </span>
                    ))}
                  </div>
                </div>
                <div className={cn(flip && "lg:order-1")}>
                  <DeviceOrb icon={f.icon} />
                </div>
              </div>
            </section>
          );
        })}
      </div>

      {/* ── Live scanner ──────────────────────────────────────────────────── */}
      <section id="try-it" className="scroll-mt-20 border-b border-slate-800/70 py-20 lg:py-28">
        <div className="mx-auto grid max-w-7xl grid-cols-1 items-center gap-12 px-4 sm:px-6 lg:grid-cols-[1fr_1.1fr] lg:px-8">
          <div>
            <p className="eyebrow mb-4">Try it now</p>
            <h2 className="text-4xl font-semibold leading-[1.08] tracking-[-0.03em] text-white sm:text-5xl">
              Run a check, right here
            </h2>
            <p className="mt-6 max-w-lg text-[17px] leading-relaxed text-slate-400">
              The scanner is the real pipeline — the file is stored with its case, analysed on this server and never sent
              to a third party.
            </p>
            <dl className="mt-10 grid max-w-md grid-cols-3 gap-6">
              {[
                { label: "Cases analysed", value: fmt(stats?.totalCases) },
                { label: "Likely authentic", value: fmt(stats?.authentic) },
                { label: "Manipulated", value: fmt(stats?.manipulated) },
              ].map((s) => (
                <div key={s.label}>
                  <dd className="tabular text-4xl font-semibold tracking-tight text-white">{s.value}</dd>
                  <dt className="mt-1 text-sm text-slate-500">{s.label}</dt>
                </div>
              ))}
            </dl>
          </div>
          <HeroScanner />
        </div>
      </section>

      {/* ── Pipeline cards ────────────────────────────────────────────────── */}
      <section id="how-it-works" className="scroll-mt-20 py-20 lg:py-28">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="mx-auto max-w-3xl text-center">
            <p className="eyebrow mb-4">A unified pipeline</p>
            <h2 className="text-4xl font-semibold leading-[1.08] tracking-[-0.03em] text-white sm:text-5xl">
              One pipeline from upload to verdict
            </h2>
            <p className="mt-5 text-[17px] leading-relaxed text-slate-400">
              Every file follows the same four steps, and every step is visible in the case report.
            </p>
          </div>

          <ol className="mt-16 grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
            {STEPS.map((s, i) => (
              <li key={s.t} className="panel panel-hover overflow-hidden">
                <div className="force-dark hero-navy relative h-40">
                  <span className="orb" style={{ left: "50%", top: "50%", ["--s" as string]: "78px", animationDelay: `${i * 0.5}s` }}>
                    <span className="orb-core">
                      <s.icon className="h-6 w-6" strokeWidth={2.2} />
                    </span>
                  </span>
                  <span className="absolute left-4 top-4 text-xs font-bold tracking-[0.12em] text-white/50">
                    {String(i + 1).padStart(2, "0")}
                  </span>
                </div>
                <div className="p-6">
                  <h3 className="text-lg font-semibold tracking-tight text-white">{s.t}</h3>
                  <p className="mt-2 text-[15px] leading-relaxed text-slate-400">{s.d}</p>
                  <Link href="/docs" className="mt-4 inline-flex items-center gap-1 text-sm font-semibold text-indigo-400 hover:text-indigo-300">
                    Learn more <ChevronRight className="h-4 w-4" />
                  </Link>
                </div>
              </li>
            ))}
          </ol>
        </div>
      </section>

      {/* ── Verdict scale ─────────────────────────────────────────────────── */}
      <section id="verdicts" className="scroll-mt-20 border-t border-slate-800/70 py-20 lg:py-28">
        <div className="mx-auto grid max-w-7xl grid-cols-1 items-center gap-12 px-4 sm:px-6 lg:grid-cols-2 lg:px-8">
          <div>
            <p className="eyebrow mb-4">Reading a verdict</p>
            <h2 className="text-4xl font-semibold leading-[1.08] tracking-[-0.03em] text-white sm:text-5xl">
              One scale, everywhere
            </h2>
            <p className="mt-6 max-w-lg text-[17px] leading-relaxed text-slate-400">
              The console, the browser extension and the PDF report share the same bands. Alongside the score, every
              report shows how many individual checkpoints agree — for example &ldquo;6/8 checkpoints agree&rdquo;.
            </p>
          </div>
          <ul className="panel divide-y divide-slate-800 p-2">
            {BANDS.map((b) => (
              <li key={b.range} className="flex items-center gap-5 px-5 py-5">
                <span className={cn("h-3 w-3 shrink-0 rounded-full", b.dot)} />
                <div className="min-w-0 flex-1">
                  <p className="text-base font-semibold text-white">{b.label}</p>
                  <div className="mt-2 h-1.5 rounded-full bg-slate-800">
                    <div className={cn("h-full rounded-full", b.dot)} style={{ width: b.w }} />
                  </div>
                </div>
                <span className="tabular w-24 shrink-0 text-right text-sm font-semibold text-slate-400">{b.range}</span>
              </li>
            ))}
          </ul>
        </div>
      </section>

      {/* ── CTA band ──────────────────────────────────────────────────────── */}
      <section className="force-dark cta-navy overflow-hidden">
        <div className="mx-auto grid max-w-7xl grid-cols-1 items-center gap-10 px-4 py-20 sm:px-6 lg:grid-cols-[0.9fr_1.1fr] lg:px-8 lg:py-24">
          <DeviceOrb icon={ShieldCheck} className="max-w-[300px]" />
          <div>
            <h2 className="text-4xl font-semibold leading-[1.12] tracking-[-0.03em] text-white sm:text-5xl">
              Deep Truth doesn&apos;t just detect fakes — it{" "}
              <span className="text-signal">restores trust</span> in what you see and hear.
            </h2>
            <p className="mt-6 max-w-xl text-[17px] leading-relaxed text-slate-300">
              From a single suspicious image to a long interview recording, verify media before it&apos;s shared,
              published or acted on.
            </p>
            <PillLink href="/dashboard" variant="outline" dot className="mt-8 border-white/30 text-white hover:border-white">
              Get started
            </PillLink>
          </div>
        </div>
      </section>

      {/* ── Footer ────────────────────────────────────────────────────────── */}
      <footer className="bg-slate-950 pt-16">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="grid grid-cols-2 gap-10 md:grid-cols-[1.6fr_1fr_1fr_1fr]">
            <div className="col-span-2 md:col-span-1">
              <Brand />
              <p className="mt-4 max-w-xs text-[15px] leading-relaxed text-slate-500">
                Before you share it, question it. Multimodal deepfake forensics for images, video and voice.
              </p>
            </div>
            <FooterCol
              title="Console"
              links={[
                ["/dashboard", "Dashboard"],
                ["/forensics", "Analyze"],
                ["/cases", "Cases"],
                ["/docs", "Docs"],
              ]}
            />
            <FooterCol
              title="Technology"
              links={[
                ["#image", "Image detection"],
                ["#video", "Video detection"],
                ["#voice", "Voice detection"],
                ["#noise", "Noise forensics"],
              ]}
            />
            <div>
              <p className="mb-4 text-sm font-bold text-white">Project</p>
              <p className="text-[15px] leading-relaxed text-slate-500">
                Saad Mehmood
                <br />
                Ramish Naseer
                <br />
                COMSATS University Islamabad
              </p>
            </div>
          </div>

          <p className="mt-14 max-w-3xl text-xs leading-relaxed text-slate-500">
            Scores come from statistical models: a high score means the media resembles synthetic content the models were
            trained on — evidence, not proof on its own. Heavily recompressed social-media files are harder, and long videos
            are judged on up to four 4-second windows.{" "}
            <Link href="/docs" className="text-indigo-400 hover:underline">
              Read the limits in full
            </Link>
            .
          </p>

          <div className="mt-8 flex flex-col gap-3 border-t border-slate-800 py-6 text-sm text-slate-500 sm:flex-row sm:items-center sm:justify-between">
            <p>© 2026 Deep Truth. Final Year Project 2023–2027.</p>
            <p>Built for verification, not virality.</p>
          </div>
        </div>
      </footer>
    </div>
  );
}

function FooterCol({ title, links }: { title: string; links: [string, string][] }) {
  return (
    <div>
      <p className="mb-4 text-sm font-bold text-white">{title}</p>
      <ul className="space-y-2.5 text-[15px] text-slate-500">
        {links.map(([href, label]) => (
          <li key={href}>
            <a href={href} className="transition-colors hover:text-white">
              {label}
            </a>
          </li>
        ))}
      </ul>
    </div>
  );
}
