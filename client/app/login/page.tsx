"use client";

/* ============================================================================
   DEEP TRUTH — SIGN IN / CREATE ACCOUNT
   ----------------------------------------------------------------------------
   Split layout: a navy brand panel on the left, the form on the right.
   Accounts are real (server/app/routers/auth.py): every upload needs one, and
   new accounts start on the Free plan. `?mode=signup` opens the create-account
   form; `?next=/path` is where to go afterwards.
   ========================================================================= */

import { Suspense, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { ArrowRight, Eye, EyeOff, Globe, Loader2, ShieldCheck, Sparkles, Zap } from "lucide-react";

import { Brand } from "@/app/components/Navigation";
import { ThemeToggle } from "@/app/components/Theme";
import { useAuth } from "@/app/hooks/use-auth";

const FEATURES = [
  { icon: ShieldCheck, t: "Privacy-first processing", d: "Files are analysed on your own server — never sent to a third party." },
  { icon: Zap, t: "Explainable results", d: "Risk score, verdict band and how many checkpoints agree." },
  { icon: Globe, t: "Built to stop deception", d: "Image, video and voice detection in one console." },
];

const inputCls =
  "h-14 w-full rounded-xl border border-slate-800 bg-slate-900 px-5 text-[15px] text-white placeholder:text-slate-600 transition-colors focus:border-indigo-400 focus:outline-none focus:ring-4 focus:ring-indigo-500/15";

export default function LoginPage() {
  return (
    <Suspense>
      <LoginInner />
    </Suspense>
  );
}

function safeNext(raw: string | null) {
  // Only same-site paths — never an absolute URL from the query string.
  return raw && raw.startsWith("/") && !raw.startsWith("//") ? raw : "/dashboard";
}

function LoginInner() {
  const router = useRouter();
  const params = useSearchParams();
  const { signIn, signUp } = useAuth();
  const next = safeNext(params.get("next"));

  const [mode, setMode] = useState<"signin" | "signup">(params.get("mode") === "signup" ? "signup" : "signin");
  const [email, setEmail] = useState("");
  const [first, setFirst] = useState("");
  const [last, setLast] = useState("");
  const [password, setPassword] = useState("");
  const [show, setShow] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const signup = mode === "signup";

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    const mail = email.trim();
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(mail)) return setError("Enter a valid email address.");
    if (signup && password.length < 8) return setError("Use at least 8 characters for your password.");
    if (!password) return setError("Enter your password.");

    setBusy(true);
    setError(null);
    try {
      if (signup) await signUp({ email: mail, password, firstName: first.trim() || undefined, lastName: last.trim() || undefined });
      else await signIn(mail, password);
      router.replace(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong. Try again.");
      setBusy(false);
    }
  }

  function switchMode(m: "signin" | "signup") {
    setMode(m);
    setError(null);
  }

  return (
    <div className="grid min-h-screen grid-cols-1 bg-slate-950 lg:grid-cols-[46%_54%]">
      {/* ── Brand panel ───────────────────────────────────────────────────── */}
      <aside className="force-dark relative hidden flex-col overflow-hidden bg-[#020b17] px-14 py-12 lg:flex">
        <div
          aria-hidden
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              "radial-gradient(ellipse 55% 40% at 70% 22%, rgba(12,107,216,0.32), transparent 70%), radial-gradient(ellipse 80% 55% at 0% 100%, rgba(12,107,216,0.28), transparent 70%)",
          }}
        />
        <div className="relative">
          <Brand />
        </div>

        <div className="relative my-auto max-w-xl py-16">
          <h1 className="text-[2.75rem] font-bold leading-[1.1] tracking-[-0.03em] text-white xl:text-5xl">
            Detect AI-generated content with confidence
          </h1>
          <p className="mt-6 text-lg leading-relaxed text-slate-400">
            Run checks on voice, images and video — and export a forensic report for every case.
          </p>

          <ul className="mt-14 space-y-7">
            {FEATURES.map((f) => (
              <li key={f.t} className="flex items-start gap-5">
                <span className="grid h-14 w-14 shrink-0 place-items-center rounded-xl border border-white/10 bg-white/[0.06]">
                  <f.icon className="h-6 w-6 text-slate-300" strokeWidth={1.6} />
                </span>
                <span className="pt-1.5">
                  <span className="block text-lg font-semibold text-white">{f.t}</span>
                  <span className="mt-1 block text-[15px] text-slate-400">{f.d}</span>
                </span>
              </li>
            ))}
          </ul>
        </div>

        <p className="relative text-sm text-slate-500">© 2026 Deep Truth. All rights reserved.</p>
      </aside>

      {/* ── Form ──────────────────────────────────────────────────────────── */}
      <main className="relative flex flex-col px-5 py-8 sm:px-10">
        <div className="flex items-center justify-between lg:justify-end">
          <Brand className="lg:hidden" />
          <ThemeToggle />
        </div>

        <div className="animate-fade-up mx-auto my-auto w-full max-w-[540px] py-12">
          <h2 className="text-4xl font-bold tracking-[-0.03em] text-white">
            {signup ? "Create your free account" : "Welcome back"}
          </h2>
          <p className="mt-3 text-lg text-slate-400">
            {signup ? "Get 50 free detections every month. No card required." : "Sign in to analyse media and see your cases."}
          </p>

          <form onSubmit={submit} className="mt-10 space-y-6" noValidate>
            <div>
              <label htmlFor="email" className="mb-2.5 block text-base font-semibold text-slate-200">
                Email
              </label>
              <input
                id="email"
                type="email"
                value={email}
                onChange={(e) => {
                  setEmail(e.target.value);
                  setError(null);
                }}
                placeholder="you@example.com"
                autoComplete="email"
                autoFocus
                className={inputCls}
              />
            </div>

            {signup && (
              <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
                <div>
                  <label htmlFor="first" className="mb-2.5 block text-base font-semibold text-slate-200">
                    First name
                  </label>
                  <input id="first" value={first} onChange={(e) => setFirst(e.target.value)} placeholder="John" autoComplete="given-name" className={inputCls} />
                  <p className="mt-2 text-sm text-slate-500">Optional</p>
                </div>
                <div>
                  <label htmlFor="last" className="mb-2.5 block text-base font-semibold text-slate-200">
                    Last name
                  </label>
                  <input id="last" value={last} onChange={(e) => setLast(e.target.value)} placeholder="Doe" autoComplete="family-name" className={inputCls} />
                  <p className="mt-2 text-sm text-slate-500">Optional</p>
                </div>
              </div>
            )}

            <div>
              <label htmlFor="password" className="mb-2.5 block text-base font-semibold text-slate-200">
                Password
              </label>
              <div className="relative">
                <input
                  id="password"
                  type={show ? "text" : "password"}
                  value={password}
                  onChange={(e) => {
                    setPassword(e.target.value);
                    setError(null);
                  }}
                  placeholder={signup ? "Create a password" : "Your password"}
                  autoComplete={signup ? "new-password" : "current-password"}
                  className={`${inputCls} pr-14`}
                />
                <button
                  type="button"
                  onClick={() => setShow((v) => !v)}
                  aria-label={show ? "Hide password" : "Show password"}
                  className="absolute right-3 top-1/2 grid h-9 w-9 -translate-y-1/2 place-items-center rounded-lg text-slate-500 hover:text-white"
                >
                  {show ? <EyeOff className="h-5 w-5" /> : <Eye className="h-5 w-5" />}
                </button>
              </div>
              {signup && <p className="mt-2 text-sm text-slate-500">At least 8 characters</p>}
            </div>

            {error && (
              <p role="alert" className="rounded-xl border border-red-500/25 bg-red-500/10 px-4 py-3 text-sm text-red-300">
                {error}
              </p>
            )}

            <button
              type="submit"
              disabled={busy}
              className="flex h-14 w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 text-base font-semibold text-snow transition-colors hover:bg-indigo-500 disabled:opacity-60"
            >
              {busy ? <Loader2 className="h-5 w-5 animate-spin" /> : null}
              {signup ? "Create account" : "Sign in"}
              {!busy && <ArrowRight className="h-5 w-5" />}
            </button>
          </form>

          {signup && (
            <div className="mt-6 flex flex-wrap items-center justify-center gap-x-6 gap-y-2 text-sm text-slate-500">
              <span className="inline-flex items-center gap-1.5">
                <ShieldCheck className="h-4 w-4" /> No credit card required
              </span>
              <span className="inline-flex items-center gap-1.5">
                <Sparkles className="h-4 w-4" /> 50 free detections/month
              </span>
            </div>
          )}

          <p className="mt-8 text-center text-base text-slate-400">
            {signup ? "Already have an account? " : "New to Deep Truth? "}
            <button
              type="button"
              onClick={() => switchMode(signup ? "signin" : "signup")}
              className="font-semibold text-indigo-400 hover:text-indigo-300"
            >
              {signup ? "Sign in" : "Create a free account"}
            </button>
          </p>
        </div>
      </main>
    </div>
  );
}
