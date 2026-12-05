"use client";

/* A JSON value in localStorage, read through useSyncExternalStore.

   Replaces the "read localStorage in a useEffect, then setState" pattern,
   which renders twice and which React's lint rules flag. The server snapshot
   is `null`, so server-rendered HTML and the first client render agree (no
   hydration mismatch); the stored value appears on the next render.

   Writes go through `writeStored`, which also notifies every subscriber in
   this tab. The browser's own `storage` event covers other tabs. */

import { useSyncExternalStore } from "react";

const LOCAL_EVENT = "deeptruth:local-store";

// Parsing returns a new object each time, and useSyncExternalStore needs a
// stable snapshot, so the last parse is cached per key by its raw string.
const cache = new Map<string, { raw: string | null; value: unknown }>();

function readStored<T>(key: string): T | null {
  let raw: string | null = null;
  try {
    raw = window.localStorage.getItem(key);
  } catch {
    raw = null;
  }
  const hit = cache.get(key);
  if (hit && hit.raw === raw) return hit.value as T | null;
  let value: T | null = null;
  try {
    value = raw ? (JSON.parse(raw) as T) : null;
  } catch {
    value = null;
  }
  cache.set(key, { raw, value });
  return value;
}

function subscribe(onChange: () => void): () => void {
  window.addEventListener("storage", onChange);
  window.addEventListener(LOCAL_EVENT, onChange);
  return () => {
    window.removeEventListener("storage", onChange);
    window.removeEventListener(LOCAL_EVENT, onChange);
  };
}

export function writeStored(key: string, value: unknown): void {
  if (value === null || value === undefined) window.localStorage.removeItem(key);
  else window.localStorage.setItem(key, JSON.stringify(value));
  window.dispatchEvent(new Event(LOCAL_EVENT));
}

/** The stored value, `null` when absent, or `undefined` during server render
    and hydration (i.e. "not read yet"). */
export function useStored<T>(key: string): T | null | undefined {
  return useSyncExternalStore(
    subscribe,
    () => readStored<T>(key),
    () => undefined,
  );
}
