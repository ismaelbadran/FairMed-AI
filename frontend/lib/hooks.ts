"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "./api";

export interface AsyncState<T> { data: T | null; error: ApiError | null; loading: boolean; reload: () => void }

/** Fetches once per `key` change. Never fabricates data: on failure `data` stays null and `error` is set. */
export function useApi<T>(fn: () => Promise<T>, key: string): AsyncState<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState(true);
  const [tick, setTick] = useState(0);
  const fnRef = useRef(fn);
  useEffect(() => { fnRef.current = fn; });
  useEffect(() => {
    let alive = true;
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setLoading(true); setError(null);
    fnRef.current().then((d) => { if (alive) { setData(d); setLoading(false); } })
      .catch((e) => { if (alive) { setError(e instanceof ApiError ? e : new ApiError("network", String(e))); setData(null); setLoading(false); } });
    return () => { alive = false; };
  }, [key, tick]);
  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { data, error, loading, reload };
}

/** Debounces a value. Compared by content (JSON), so passing a fresh object literal each render does not retrigger it. */
export function useDebounced<T>(value: T, ms = 250): T {
  const [v, setV] = useState(value);
  const key = JSON.stringify(value);
  useEffect(() => { const t = setTimeout(() => setV(JSON.parse(key) as T), ms); return () => clearTimeout(t); }, [key, ms]);
  return v;
}
