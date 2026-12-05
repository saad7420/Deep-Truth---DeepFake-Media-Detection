"use client";

/* ============================================================================
   DEEP TRUTH — ACCOUNT SESSION
   ----------------------------------------------------------------------------
   Real accounts on the FastAPI service (server/app/routers/auth.py). The
   bearer token lives in localStorage (lib/api-client.ts); the account, its
   plan and this month's usage come from GET /auth/me through React Query, so
   every component sees the same, fresh numbers after an upload or upgrade.
   ========================================================================= */

import { useCallback, useSyncExternalStore } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";

import { AUTH_EXPIRED_EVENT, authApi, getToken, setToken, type Account } from "@/app/lib/api-client";

const TOKEN_EVENT = "deeptruth:token";
export const ME_KEY = ["auth", "me"] as const;

function subscribe(cb: () => void) {
  window.addEventListener("storage", cb);
  window.addEventListener(TOKEN_EVENT, cb);
  window.addEventListener(AUTH_EXPIRED_EVENT, cb);
  return () => {
    window.removeEventListener("storage", cb);
    window.removeEventListener(TOKEN_EVENT, cb);
    window.removeEventListener(AUTH_EXPIRED_EVENT, cb);
  };
}

/** `undefined` during SSR / first paint, then the token or null. */
function useToken() {
  return useSyncExternalStore<string | null | undefined>(subscribe, getToken, () => undefined);
}

function storeToken(token: string | null) {
  setToken(token);
  window.dispatchEvent(new Event(TOKEN_EVENT));
}

export function useAuth() {
  const token = useToken();
  const qc = useQueryClient();

  const me = useQuery({
    queryKey: ME_KEY,
    queryFn: () => authApi.me(),
    enabled: Boolean(token),
    staleTime: 30_000,
    retry: false,
  });

  const account: Account | null = token ? (me.data ?? null) : null;

  const finish = useCallback(
    ({ token, user }: { token: string; user: Account }) => {
      storeToken(token);
      qc.clear();
      qc.setQueryData(ME_KEY, user);
      return user;
    },
    [qc],
  );

  const signIn = useCallback(
    async (email: string, password: string) => finish(await authApi.login({ email, password })),
    [finish],
  );

  const signUp = useCallback(
    async (p: { email: string; password: string; firstName?: string; lastName?: string }) =>
      finish(await authApi.signup(p)),
    [finish],
  );

  const signOut = useCallback(async () => {
    try {
      await authApi.logout();
    } catch {
      /* the session ends locally either way */
    }
    storeToken(null);
    qc.clear();
  }, [qc]);

  const initials =
    (account?.name ?? "")
      .split(/\s+/)
      .map((p) => p[0])
      .filter(Boolean)
      .slice(0, 2)
      .join("")
      .toUpperCase() || "DT";

  return {
    account,
    /** Back-compat alias used by older components. */
    operator: account,
    initials,
    /** True until we know whether there's a valid session. */
    isLoading: token === undefined || (Boolean(token) && me.isLoading),
    isAuthenticated: Boolean(account),
    /** Has a session token, but the server couldn't be reached to check it. */
    isOffline: Boolean(token) && me.isError,
    refresh: () => qc.invalidateQueries({ queryKey: ME_KEY }),
    signIn,
    signUp,
    signOut,
  };
}
