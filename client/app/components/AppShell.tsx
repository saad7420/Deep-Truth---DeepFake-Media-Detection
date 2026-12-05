"use client";

/* ============================================================================
   DEEP TRUTH — CONSOLE SHELL
   ----------------------------------------------------------------------------
   The single layout wrapper for every signed-in page (it redirects visitors
   without a session to /login): the top navigation bar,
   a soft blue/green wash behind the page header, and the content column.
   ========================================================================= */

import { useEffect } from "react";
import { usePathname, useRouter } from "next/navigation";
import { Loader2 } from "lucide-react";

import { cn } from "@/app/lib/utils";
import { TopNav } from "@/app/components/Navigation";
import { useAuth } from "@/app/hooks/use-auth";

export default function AppShell({
  children,
  /** Turn off the header wash on pages that carry their own artwork. */
  grid = true,
  /** Wider container for dense tables and dashboards. */
  width = "default",
}: {
  children: React.ReactNode;
  grid?: boolean;
  width?: "default" | "wide" | "narrow";
}) {
  // Every console page needs an account: send visitors to sign in, then back.
  const { isAuthenticated, isLoading, isOffline, refresh } = useAuth();
  const router = useRouter();
  const pathname = usePathname();
  useEffect(() => {
    if (!isLoading && !isAuthenticated && !isOffline) router.replace(`/login?next=${encodeURIComponent(pathname)}`);
  }, [isLoading, isAuthenticated, isOffline, pathname, router]);

  if (isOffline) {
    return (
      <div className="grid min-h-screen place-items-center bg-slate-950 px-6 text-center">
        <div>
          <p className="text-xl font-semibold text-white">Can&apos;t reach the Deep Truth server</p>
          <p className="mt-2 text-slate-400">Start the backend, then try again.</p>
          <button onClick={() => refresh()} className="pill-btn pill-outline mt-6">
            Try again
          </button>
        </div>
      </div>
    );
  }

  if (!isAuthenticated) {
    return (
      <div className="grid min-h-screen place-items-center bg-slate-950">
        <Loader2 className="h-6 w-6 animate-spin text-slate-500" aria-label="Checking your session" />
      </div>
    );
  }

  const maxWidth = {
    narrow: "max-w-3xl",
    default: "max-w-7xl",
    wide: "max-w-[96rem]",
  }[width];

  return (
    <div className="relative min-h-screen overflow-x-clip bg-slate-950">
      <TopNav />

      {grid && (
        <div aria-hidden className="pointer-events-none absolute inset-x-0 top-0 h-[560px]">
          <div className="aurora absolute inset-0" />
        </div>
      )}

      <main className={cn("relative mx-auto w-full px-4 pb-24 pt-10 sm:px-6 lg:px-10 lg:pt-14", maxWidth)}>
        <div className="animate-fade-up space-y-8">{children}</div>
      </main>
    </div>
  );
}
