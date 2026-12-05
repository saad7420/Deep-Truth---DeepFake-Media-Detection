"use client";

/* ============================================================================
   DEEP TRUTH — THEME + LOGO
   The theme lives on <html class="light|dark"> (set before paint by the
   script in layout.tsx) and the choice is saved in localStorage. Reading it
   through useSyncExternalStore keeps every toggle on the page in sync.
   ========================================================================= */

import { useSyncExternalStore } from "react";
import { Moon, Sun } from "lucide-react";
import { cn } from "@/app/lib/utils";

export type Theme = "light" | "dark";
const KEY = "deeptruth.theme";

function subscribe(cb: () => void) {
  const obs = new MutationObserver(cb);
  obs.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  return () => obs.disconnect();
}

const getTheme = (): Theme =>
  document.documentElement.classList.contains("light") ? "light" : "dark";

export function useTheme() {
  const theme = useSyncExternalStore<Theme>(subscribe, getTheme, () => "dark");
  const setTheme = (t: Theme) => {
    const c = document.documentElement.classList;
    c.remove("light", "dark");
    c.add(t);
    try {
      localStorage.setItem(KEY, t);
    } catch {
      /* private mode: the choice just isn't remembered */
    }
  };
  return { theme, setTheme, toggle: () => setTheme(theme === "dark" ? "light" : "dark") };
}

export function ThemeToggle({ className }: { className?: string }) {
  const { theme, toggle } = useTheme();
  const dark = theme === "dark";
  return (
    <button
      type="button"
      onClick={toggle}
      aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
      title={dark ? "Light mode" : "Dark mode"}
      className={cn(
        "relative inline-flex h-9 w-[68px] shrink-0 items-center rounded-full border border-slate-800 bg-slate-900 p-1 transition-colors hover:border-slate-700",
        className,
      )}
    >
      <span
        aria-hidden
        className={cn(
          "absolute top-1 h-7 w-7 rounded-full bg-indigo-600 shadow transition-transform duration-200",
          dark ? "translate-x-[30px]" : "translate-x-0",
        )}
      />
      <Sun className={cn("relative z-10 mx-1.5 h-4 w-4", dark ? "text-slate-500" : "text-snow")} />
      <Moon className={cn("relative z-10 mx-1.5 ml-auto h-4 w-4", dark ? "text-snow" : "text-slate-500")} />
    </button>
  );
}

/* The Deep Truth mark — same drawing as app/icon.svg (the favicon). */
export function LogoMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 64 64" className={className} aria-hidden>
      <defs>
        <linearGradient id="dt-bg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#0b2340" />
          <stop offset="1" stopColor="#001c38" />
        </linearGradient>
        <linearGradient id="dt-hex" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#4c93ee" />
          <stop offset="1" stopColor="#7c6cf0" />
        </linearGradient>
      </defs>
      <rect width="64" height="64" rx="14" fill="url(#dt-bg)" />
      <path d="M11 19v-8h8M45 11h8v8M53 45v8h-8M19 53h-8v-8" fill="none" stroke="#4c93ee" strokeWidth="3" strokeLinecap="round" />
      <path d="M32 12.5 49 22.25v19.5L32 51.5 15 41.75v-19.5Z" fill="none" stroke="url(#dt-hex)" strokeWidth="3" strokeLinejoin="round" />
      <path d="M32 46s-9-8.4-9-15.2a9 9 0 0 1 18 0C41 37.6 32 46 32 46Z" fill="none" stroke="#61f393" strokeWidth="3" strokeLinejoin="round" />
      <circle cx="32" cy="30.5" r="3.6" fill="#f87171" />
    </svg>
  );
}
