"use client";

import { useCallback, useEffect, useState } from "react";
import { clearRuntimeAssetCache } from "@confluence/compute-core/runtime-asset-cache";

interface StorageSummary {
  usage: number | null;
  quota: number | null;
  persisted: boolean | null;
  persistenceSupported: boolean;
}

function formatBytes(value: number): string {
  if (value < 1024) return `${value} B`;
  if (value < 1024 ** 2) return `${(value / 1024).toFixed(1)} KB`;
  if (value < 1024 ** 3) return `${(value / 1024 ** 2).toFixed(1)} MB`;
  return `${(value / 1024 ** 3).toFixed(2)} GB`;
}

export function LocalStorageStatus() {
  const [summary, setSummary] = useState<StorageSummary | null>(null);
  const [checking, setChecking] = useState(false);
  const [requesting, setRequesting] = useState(false);
  const [clearingRuntime, setClearingRuntime] = useState(false);
  const [message, setMessage] = useState("");

  const refresh = useCallback(async () => {
    if (typeof navigator === "undefined" || !navigator.storage) {
      setSummary({ usage: null, quota: null, persisted: null, persistenceSupported: false });
      return;
    }

    setChecking(true);
    const storage = navigator.storage;
    const estimatePromise: Promise<StorageEstimate | null> = Promise.resolve().then(() => storage.estimate()).catch(() => null);
    const persistedPromise: Promise<boolean | null> = typeof storage.persisted === "function"
      ? Promise.resolve().then(() => storage.persisted()).catch(() => null)
      : Promise.resolve(null);
    const [estimate, persisted] = await Promise.all([estimatePromise, persistedPromise]);
    const validBytes = (value: unknown): number | null => typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null;
    setSummary({
      usage: validBytes(estimate?.usage),
      quota: validBytes(estimate?.quota),
      persisted,
      persistenceSupported: typeof storage.persist === "function",
    });
    setChecking(false);
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);

  const requestPersistence = async () => {
    if (typeof navigator === "undefined" || typeof navigator.storage?.persist !== "function") {
      setMessage("This browser does not expose a persistent-storage request.");
      return;
    }
    setRequesting(true);
    setMessage("");
    try {
      const granted = await navigator.storage.persist();
      const persisted = typeof navigator.storage.persisted === "function"
        ? await navigator.storage.persisted()
        : granted;
      setSummary((current) => current ? { ...current, persisted } : current);
      setMessage(persisted
        ? "The browser granted persistent storage for this origin. This reduces automatic eviction risk; it cannot prevent manual clearing or device loss."
        : "The browser did not grant persistent storage. Your runs remain local, but may be evicted; export important work.");
    } catch {
      setMessage("The browser could not confirm persistent storage. Your runs remain local; export important work.");
    } finally {
      setRequesting(false);
      await refresh();
    }
  };

  const removeRuntimeAssets = async () => {
    setClearingRuntime(true);
    setMessage("");
    try {
      const result = await clearRuntimeAssetCache();
      if (!result.supported) {
        setMessage("This browser does not expose Cache Storage. Your local runs and drafts were not changed.");
      } else if (!result.found) {
        setMessage("No cached local Python runtime was found. Your local runs and drafts were not changed.");
      } else if (result.removed === result.found) {
        setMessage(`Removed ${result.removed} cached local Python runtime ${result.removed === 1 ? "cache" : "caches"}. The next local run may need to download pinned assets again; your runs and drafts were not changed.`);
      } else {
        setMessage(`Removed ${result.removed} of ${result.found} cached runtime caches. Some cached assets may remain; your local runs and drafts were not changed.`);
      }
      await refresh();
    } catch {
      setMessage("The cached local runtime could not be removed. Your local runs and drafts were not changed.");
    } finally {
      setClearingRuntime(false);
    }
  };

  return (
    <section className="rounded border border-border bg-background/60 p-3" aria-labelledby="local-storage-title">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id="local-storage-title" className="text-xs font-semibold">Browser storage</h3>
        <button type="button" onClick={() => void refresh()} disabled={checking || requesting} className="rounded border border-border px-2 py-1 text-[10px] hover:bg-accent disabled:opacity-50">
          {checking ? "Checking…" : "Refresh estimate"}
        </button>
      </div>
      <p className="mt-1 text-[10px] leading-4 text-muted-foreground">
        {summary?.usage !== null && summary?.usage !== undefined && summary.quota !== null
          ? `This browser estimates ${formatBytes(summary.usage)} used of ${formatBytes(summary.quota)} for this origin.`
          : "This browser does not provide a storage estimate."}
        {" "}The estimate can include other Confluence data and may be approximate. Browser storage can be cleared or evicted; export runs you need.
      </p>
      {summary?.persisted === true ? (
        <p className="mt-2 text-[10px] text-muted-foreground">Persistent storage is enabled for this origin. Manual clearing and device loss can still remove local data.</p>
      ) : summary?.persistenceSupported ? (
        <button type="button" onClick={() => void requestPersistence()} disabled={requesting || checking} className="mt-2 rounded border border-border px-2 py-1 text-[10px] hover:bg-accent disabled:opacity-50">
          {requesting ? "Asking browser…" : "Ask browser to reduce automatic eviction"}
        </button>
      ) : (
        <p className="mt-2 text-[10px] text-muted-foreground">Persistent-storage requests are unavailable in this browser.</p>
      )}
      <button type="button" onClick={() => void removeRuntimeAssets()} disabled={clearingRuntime || checking || requesting} className="mt-2 rounded border border-border px-2 py-1 text-[10px] hover:bg-accent disabled:opacity-50">
        {clearingRuntime ? "Removing cached runtime…" : "Remove cached local Python runtime"}
      </button>
      <p className="mt-1 text-[10px] leading-4 text-muted-foreground">This clears Confluence’s versioned Pyodide assets and local compute worker entry cache. It does not clear saved runs or drafts.</p>
      {message && <p role="status" className="mt-2 text-[10px] text-muted-foreground">{message}</p>}
    </section>
  );
}
