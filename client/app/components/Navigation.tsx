"use client";

/* ============================================================================
   DEEP TRUTH — NAVIGATION
   ----------------------------------------------------------------------------
   A single horizontal top bar (Clarity-style) for the console: logo on the
   left, the routes in the middle, theme switch, engine status, account and the
   primary "New analysis" pill on the right. One NAV_ITEMS list drives both the
   desktop bar and the mobile drawer.

   Removed on purpose: "Configuration" (read-only, no backend endpoint behind
   it) and the invented operator id / clearance badge.
   ========================================================================= */

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { ArrowRight, ChevronDown, LogOut, Menu, Settings, Sparkles, X } from "lucide-react";

import { UsageMeter } from "@/app/components/PlanWidgets";
import { LogoMark, ThemeToggle } from "@/app/components/Theme";
import { useAuth } from "@/app/hooks/use-auth";
import { cn } from "@/app/lib/utils";

interface NavItem {
  href: string;
  label: string;
  /** Match nested routes, e.g. /cases/CASE-123 highlights "Cases". */
  prefix?: boolean;
}

export const NAV_ITEMS: NavItem[] = [
  { href: "/dashboard", label: "Dashboard" },
  { href: "/forensics", label: "Analyze" },
  { href: "/cases", label: "Cases", prefix: true },
  { href: "/analytics", label: "Analytics" },
  { href: "/vault", label: "Vault" },
  { href: "/plans", label: "Plans" },
  { href: "/docs", label: "Docs" },
];

const isActive = (pathname: string, item: NavItem) =>
  item.prefix ? pathname.startsWith(item.href) : pathname === item.href;

/* ── Brand ───────────────────────────────────────────────────────────────── */

export function Brand({ className }: { className?: string }) {
  return (
    <Link href="/" className={cn("flex items-center gap-2.5", className)} aria-label="Deep Truth home">
      <LogoMark className="h-8 w-8" />
      <span className="whitespace-nowrap text-[19px] font-bold tracking-tight text-white">
        Deep<span className="font-medium text-slate-400"> Truth</span>
      </span>
    </Link>
  );
}

/* ── Pill CTA with the green arrow dot ───────────────────────────────────── */

export function PillLink({
  href,
  children,
  variant = "primary",
  dot,
  className,
  onClick,
}: {
  href: string;
  children: React.ReactNode;
  variant?: "primary" | "outline";
  /** Show the green arrow dot. Defaults to on for primary pills. */
  dot?: boolean;
  className?: string;
  onClick?: () => void;
}) {
  const showDot = dot ?? variant === "primary";
  return (
    <Link
      href={href}
      onClick={onClick}
      className={cn("pill-btn", variant === "primary" ? "pill-primary" : "pill-outline", showDot && variant === "outline" && "py-[5px] pr-[5px]", className)}
    >
      {children}
      {showDot && (
        <span className="pill-dot">
          <ArrowRight className="h-4 w-4" />
        </span>
      )}
    </Link>
  );
}

/* ── Account menu ────────────────────────────────────────────────────────── */

function AccountMenu() {
  const { account, initials, isAuthenticated, signOut } = useAuth();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", esc);
    };
  }, [open]);

  if (!isAuthenticated) {
    return (
      <Link href="/login" className="text-sm font-semibold text-slate-300 transition-colors hover:text-white">
        Sign in
      </Link>
    );
  }

  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-haspopup="menu"
        className="flex items-center gap-1.5 rounded-full border border-slate-800 p-1 pr-2.5 transition-colors hover:border-slate-700"
      >
        <span className="grid h-7 w-7 place-items-center rounded-full bg-indigo-600 text-[11px] font-bold text-snow">{initials}</span>
        <ChevronDown className="h-3.5 w-3.5 text-slate-500" />
      </button>
      {open && (
        <div role="menu" className="panel absolute right-0 top-11 z-50 w-60 p-1.5 shadow-xl">
          <div className="px-3 py-2.5">
            <p className="truncate text-sm font-semibold text-white">{account?.name}</p>
            <p className="truncate text-xs text-slate-500">{account?.email}</p>
            <p className="mt-2 inline-flex rounded-full bg-indigo-500/10 px-2.5 py-0.5 text-[11px] font-bold uppercase tracking-wider text-indigo-400">
              {account?.planName} plan
            </p>
          </div>
          <div className="my-1 h-px bg-slate-800" />
          <Link
            href="/plans"
            role="menuitem"
            onClick={() => setOpen(false)}
            className="flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm text-slate-300 hover:bg-slate-800/60 hover:text-white"
          >
            <Sparkles className="h-4 w-4" /> {account?.plan === "free" ? "Upgrade plan" : "Plans & usage"}
          </Link>
          <Link
            href="/settings"
            role="menuitem"
            onClick={() => setOpen(false)}
            className="flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm text-slate-300 hover:bg-slate-800/60 hover:text-white"
          >
            <Settings className="h-4 w-4" /> Settings
          </Link>
          <button
            role="menuitem"
            onClick={() => {
              signOut();
              setOpen(false);
            }}
            className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-sm text-slate-300 hover:bg-red-500/10 hover:text-red-400"
          >
            <LogOut className="h-4 w-4" /> Sign out
          </button>
        </div>
      )}
    </div>
  );
}

/* ── Console top bar ─────────────────────────────────────────────────────── */

export function TopNav() {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);
  const [openedOn, setOpenedOn] = useState(pathname);

  // Close the drawer on navigation (state adjusted during render).
  if (openedOn !== pathname) {
    setOpenedOn(pathname);
    setOpen(false);
  }

  useEffect(() => {
    document.body.style.overflow = open ? "hidden" : "";
    return () => {
      document.body.style.overflow = "";
    };
  }, [open]);

  return (
    <>
    <header className="no-print sticky top-0 z-50 border-b border-slate-800/70 bg-[var(--nav-bg)] backdrop-blur-xl">
      <div className="mx-auto flex h-[72px] max-w-[96rem] items-center gap-6 px-4 sm:px-6 lg:px-10">
        <Brand />

        <nav className="ml-6 hidden items-center gap-1 lg:flex" aria-label="Main">
          {NAV_ITEMS.map((item) => {
            const active = isActive(pathname, item);
            return (
              <Link
                key={item.href}
                href={item.href}
                aria-current={active ? "page" : undefined}
                className={cn(
                  "rounded-full px-3.5 py-2 text-[15px] font-medium transition-colors",
                  active ? "bg-slate-800/70 text-white" : "text-slate-400 hover:text-white",
                )}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>

        <div className="ml-auto flex items-center gap-3">
          <UsageMeter className="hidden xl:inline-flex" />
          <ThemeToggle className="hidden sm:inline-flex" />
          <div className="hidden lg:block">
            <AccountMenu />
          </div>
          <PillLink href="/forensics" className="hidden md:inline-flex">
            New analysis
          </PillLink>
          <button
            type="button"
            className="grid h-10 w-10 place-items-center rounded-full border border-slate-800 text-slate-300 lg:hidden"
            aria-label={open ? "Close menu" : "Open menu"}
            aria-expanded={open}
            onClick={() => setOpen((v) => !v)}
          >
            {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>
      </div>
    </header>

      {open && (
        <div className="no-print fixed inset-x-0 bottom-0 top-[72px] z-40 overflow-y-auto bg-slate-950 px-4 pb-8 pt-4 lg:hidden">
          <nav className="flex flex-col" aria-label="Mobile">
            {NAV_ITEMS.map((item) => {
              const active = isActive(pathname, item);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={cn(
                    "border-b border-slate-800 py-4 text-2xl font-semibold tracking-tight",
                    active ? "text-white" : "text-slate-400",
                  )}
                >
                  {item.label}
                </Link>
              );
            })}
            <Link href="/settings" className="border-b border-slate-800 py-4 text-2xl font-semibold tracking-tight text-slate-400">
              Settings
            </Link>
          </nav>
          <div className="mt-6 flex items-center justify-between">
            <ThemeToggle />
            <AccountMenu />
          </div>
          <PillLink href="/forensics" className="mt-6 w-full justify-between">
            New analysis
          </PillLink>
        </div>
      )}
    </>
  );
}

/* ── Public marketing header (home page) — Clarity layout: logo with the
   links beside it, theme switch, sign in and an outline pill on the right. */

const PUBLIC_LINKS = [
  { href: "/", label: "Home" },
  { href: "#technology", label: "Technology" },
  { href: "#how-it-works", label: "How it works" },
  { href: "#verdicts", label: "Verdicts" },
  { href: "/docs", label: "Docs" },
];

export function PublicHeader() {
  const [open, setOpen] = useState(false);
  return (
    <>
      <nav className="fixed inset-x-0 top-0 z-50 border-b border-slate-800/60 bg-[var(--nav-bg)] backdrop-blur-xl">
        <div className="mx-auto flex h-[72px] max-w-7xl items-center gap-10 px-4 sm:px-6 lg:px-8">
          <Brand />
          <div className="hidden items-center gap-1 lg:flex">
            {PUBLIC_LINKS.map((l) => (
              <a key={l.label} href={l.href} className="rounded-full px-3.5 py-2 text-[15px] font-medium text-slate-400 transition-colors hover:text-white">
                {l.label}
              </a>
            ))}
          </div>
          <div className="ml-auto flex items-center gap-4">
            <ThemeToggle className="hidden sm:inline-flex" />
            <Link href="/login" className="hidden text-[15px] font-semibold text-slate-300 hover:text-white md:block">
              Sign in
            </Link>
            <PillLink href="/dashboard" variant="outline" dot className="hidden sm:inline-flex">
              Open console
            </PillLink>
            <button
              type="button"
              className="grid h-10 w-10 place-items-center rounded-full border border-slate-800 text-slate-300 lg:hidden"
              aria-label={open ? "Close menu" : "Open menu"}
              aria-expanded={open}
              onClick={() => setOpen((v) => !v)}
            >
              {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>
        </div>
      </nav>
      {open && (
        <div className="fixed inset-x-0 bottom-0 top-[72px] z-40 overflow-y-auto bg-slate-950 px-4 pb-8 pt-4 lg:hidden">
          {PUBLIC_LINKS.map((l) => (
            <a key={l.label} href={l.href} onClick={() => setOpen(false)} className="block border-b border-slate-800 py-4 text-2xl font-semibold tracking-tight text-slate-300">
              {l.label}
            </a>
          ))}
          <div className="mt-6 flex items-center justify-between">
            <ThemeToggle />
            <Link href="/login" className="text-sm font-semibold text-slate-300">Sign in</Link>
          </div>
          <PillLink href="/dashboard" className="mt-6 w-full justify-between">Open console</PillLink>
        </div>
      )}
    </>
  );
}
