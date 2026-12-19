"use client";

import React, { useCallback, useState, useEffect, useRef } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useAppStore, LAB_INTENT_PARAM_KEYS, applyLabFreshEntry, isAtSharedStoreDefaults } from "@confluence/ui-core/store";
import { TrainingPlayground } from "@/components/training";
import { PCAExplorer, CodeGenerator, AIAssistant } from "@/components/tools";
import { TaxonomyExplorer } from "@/components/taxonomy/TaxonomyExplorer";
import { StreamingViz } from "@/components/streaming/StreamingViz";
import { HelpPanel } from "@/components/controls/HelpPanel";
import { AppNavbar, LAB_EXPORT_EVENT, LAB_GOTO_EVENT, LAB_READING_VIEW_EVENT } from "@/components/layout/AppNavbar";
import { COLLAPSED_SIDEBAR_WIDTH, DEFAULT_SIDEBAR_WIDTH, MAX_SIDEBAR_WIDTH, MIN_SIDEBAR_WIDTH, SIDEBAR_RESIZER_WIDTH, clampSidebarWidth, readSidebarWidth, resizeSidebarWidth } from "@/components/layout/workspace-layout-contract.cjs";
import { useUrlState, parseLabView, type LabView } from "@/components/ui/UrlState";
import { LocalMlWorkerClient } from "@confluence/compute-core/local-ml";
import { PyodideRunCoordinator } from "@confluence/compute-core/pyodide-run-coordinator";
import { loadAudienceMode, saveAudienceMode, type AudienceMode } from "@confluence/app-core/audience-mode";
const queryClient = new QueryClient();

type Tab = "explore" | "compare" | "notebook" | "taxonomy" | "stream" | "playground" | "tools" | "help";

/** Map a validated `?view=` destination onto the shell tab (ML_LAB_DESIGN §1). */
function labViewToTab(view: LabView | null): Tab {
  if (view === "compare") return "compare";
  if (view === "notebook") return "notebook";
  return "explore";
}

const LAB_SECONDARY_TABS: { value: Tab; label: string }[] = [
  { value: "taxonomy", label: "Taxonomy" },
  { value: "playground", label: "Train playback" },
  { value: "stream", label: "Live training" },
  { value: "tools", label: "Tools" },
  { value: "help", label: "Help" },
];

import { ExploreView, useWindowSize } from "@/components/lab/ExperimentView";
import { LabSetupFolder } from "@/components/lab/SetupFolder";
import { NotebookView } from "@/components/lab/NotebookView";
import { CompareView } from "@/components/lab/CompareView";
import type { NotebookWorkspaceProps } from "@/components/lab/LabSession";
function LabShellInner() {
  const [tab, setTab] = useState<Tab>(() =>
    typeof window === "undefined" ? "explore" : labViewToTab(parseLabView(window.location.search)),
  );
  // Notebook lift-out (§6): live workspace props published by ExploreView.
  const [notebookProps, setNotebookProps] = useState<NotebookWorkspaceProps | null>(null);
  const handleNotebookProps = useCallback((next: NotebookWorkspaceProps) => {
    setNotebookProps((prev) =>
      prev
      && prev.result === next.result
      && prev.config === next.config
      && prev.provenance === next.provenance
      && prev.sourceData === next.sourceData
      && prev.onReplay === next.onReplay
      && prev.onRestoreConfig === next.onRestoreConfig
        ? prev
        : next,
    );
  }, []);
  // Mobile setup sheet (§7): snapshot on open; Apply keeps edits, Cancel
  // (button, backdrop or FAB close) restores the pre-sheet configuration.
  const setupSnapshotRef = useRef<null | {
    family: import("@confluence/ui-core/store").AlgorithmFamily;
    algorithm: string;
    hyperparameters: Record<string, number>;
    datasetName: string;
    noise: number;
    nSamples: number;
    resolution: number;
    uploadedDatasetId: string | null;
    customDatasetId: string | null;
  }>(null);
  const applyMobileSetup = useCallback(() => {
    setupSnapshotRef.current = null;
    setSidebarOpen(false);
  }, []);
  const cancelMobileSetup = useCallback(() => {
    const snapshot = setupSnapshotRef.current;
    if (snapshot) useAppStore.setState(snapshot);
    setupSnapshotRef.current = null;
    setSidebarOpen(false);
  }, []);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [sidebarWidth, setSidebarWidth] = useState(DEFAULT_SIDEBAR_WIDTH);
  const [audienceMode, setAudienceMode] = useState<AudienceMode>("explore");
  const sidebarResizeRef = useRef<{ pointerId: number; startX: number; startWidth: number; lastWidth: number } | null>(null);
  const { algorithm, hyperparameters, datasetName, resolution, noise, nSamples } = useAppStore();
  const sharedLocalWorkerRef = useRef<LocalMlWorkerClient | null>(null);
  const sharedLocalCoordinatorRef = useRef<PyodideRunCoordinator | null>(null);
  const runCataloguedLocal = useCallback(<T,>(request: Record<string, unknown>, onProgress: (message: string) => void) => {
    const worker = sharedLocalWorkerRef.current ?? (sharedLocalWorkerRef.current = new LocalMlWorkerClient());
    const coordinator = sharedLocalCoordinatorRef.current ?? (sharedLocalCoordinatorRef.current = new PyodideRunCoordinator(worker));
    return coordinator.start<T>(request, onProgress);
  }, []);
  const cancelLocalRequest = useCallback((runHandle: number | string | null) => {
    if (runHandle === null) return;
    if (typeof runHandle === "number") sharedLocalWorkerRef.current?.cancel(runHandle);
    else void sharedLocalCoordinatorRef.current?.cancel(runHandle);
  }, []);
  const { width: appWinW } = useWindowSize();
  const streamSize = Math.max(280, Math.min(600, (appWinW || 360) - 32));
  useUrlState();

  // Fresh lab entry (ML_LAB_DESIGN §3): with no explicit URL intent and the
  // store still at its shared defaults, propose Two moons · Logistic
  // regression · 150 samples · noise 0.20 · C = 1. Old links, handoffs and
  // presets keep their configuration; the seeded rows are the fit rows.
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const hasIntent = LAB_INTENT_PARAM_KEYS.some((key) => params.has(key));
    if (hasIntent) return;
    const state = useAppStore.getState();
    if (!isAtSharedStoreDefaults(state)) return;
    applyLabFreshEntry(state);
    // Run once on entry; later edits are the visitor's draft.
  }, []);

  // Keep the destination in step with browser Back/Forward `?view=` changes.
  useEffect(() => {
    const syncFromUrl = () => setTab(labViewToTab(parseLabView(window.location.search)));
    window.addEventListener("popstate", syncFromUrl);
    return () => window.removeEventListener("popstate", syncFromUrl);
  }, []);

  // Menu handoffs from AppNavbar (reading view, tools, export) act on this
  // shell without unmounting the experiment session.
  useEffect(() => {
    const onReadingView = (event: Event) => {
      const mode = (event as CustomEvent<AudienceMode>).detail;
      if (mode !== "explore" && mode !== "learn" && mode !== "research") return;
      setAudienceMode(mode);
      try {
        saveAudienceMode(window.localStorage, mode);
      } catch {
        // The preference remains active for this session if storage is unavailable.
      }
    };
    const onGoto = (event: Event) => {
      const next = (event as CustomEvent<string>).detail;
      const valid: Tab[] = ["explore", "compare", "notebook", "taxonomy", "stream", "playground", "tools", "help"];
      if (valid.includes(next as Tab)) {
        setTab(next as Tab);
        applyMobileSetup();
      }
    };
    const onExport = () => {
      setTab("explore");
      window.setTimeout(() => {
        document.querySelector<HTMLButtonElement>("[data-export-png]")?.click();
      }, 50);
    };
    window.addEventListener(LAB_READING_VIEW_EVENT, onReadingView);
    window.addEventListener(LAB_GOTO_EVENT, onGoto);
    window.addEventListener(LAB_EXPORT_EVENT, onExport);
    return () => {
      window.removeEventListener(LAB_READING_VIEW_EVENT, onReadingView);
      window.removeEventListener(LAB_GOTO_EVENT, onGoto);
      window.removeEventListener(LAB_EXPORT_EVENT, onExport);
    };
  }, [applyMobileSetup]);

  useEffect(() => () => sharedLocalWorkerRef.current?.dispose(), []);

  useEffect(() => {
    try {
      setAudienceMode(loadAudienceMode(window.localStorage));
    } catch {
      setAudienceMode("explore");
    }
  }, []);

  const selectAudienceMode = (nextMode: AudienceMode) => {
    setAudienceMode(nextMode);
    try {
      saveAudienceMode(window.localStorage, nextMode);
    } catch {
      // The preference remains active for this session if storage is unavailable.
    }
  };

  useEffect(() => {
    try {
      setSidebarCollapsed(window.localStorage.getItem("confluence:app-sidebar-collapsed:v1") === "true");
      setSidebarWidth(readSidebarWidth(window.localStorage.getItem("confluence:app-sidebar-width:v1")));
    } catch {
      // Keep the expanded default when browser storage is unavailable.
    }
  }, []);

  useEffect(() => {
    if (sidebarOpen && !setupSnapshotRef.current) {
      const state = useAppStore.getState();
      setupSnapshotRef.current = {
        family: state.family,
        algorithm: state.algorithm,
        hyperparameters: { ...state.hyperparameters },
        datasetName: state.datasetName,
        noise: state.noise,
        nSamples: state.nSamples,
        resolution: state.resolution,
        uploadedDatasetId: state.uploadedDatasetId,
        customDatasetId: state.customDatasetId,
      };
    }
  }, [sidebarOpen]);

  const toggleSidebarCollapsed = () => {
    const nextCollapsed = !sidebarCollapsed;
    setSidebarCollapsed(nextCollapsed);
    try {
      window.localStorage.setItem("confluence:app-sidebar-collapsed:v1", String(nextCollapsed));
    } catch {
      // The control remains usable when browser storage is unavailable.
    }
  };

  const persistSidebarWidth = (width: number) => {
    try {
      window.localStorage.setItem("confluence:app-sidebar-width:v1", String(width));
    } catch {
      // Resizing remains available when browser storage is unavailable.
    }
  };

  const updateSidebarWidth = (width: number, persist = true) => {
    const nextWidth = clampSidebarWidth(width);
    setSidebarWidth(nextWidth);
    if (persist) persistSidebarWidth(nextWidth);
  };

  const resetSidebarLayout = () => {
    setSidebarCollapsed(false);
    setSidebarWidth(DEFAULT_SIDEBAR_WIDTH);
    try {
      window.localStorage.setItem("confluence:app-sidebar-collapsed:v1", "false");
      window.localStorage.setItem("confluence:app-sidebar-width:v1", String(DEFAULT_SIDEBAR_WIDTH));
    } catch {
      // The reset remains effective for this session when storage is unavailable.
    }
  };

  const handleSidebarResizeStart = (event: React.PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || sidebarCollapsed) return;
    event.preventDefault();
    sidebarResizeRef.current = { pointerId: event.pointerId, startX: event.clientX, startWidth: sidebarWidth, lastWidth: sidebarWidth };
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const handleSidebarResizeMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const drag = sidebarResizeRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    const nextWidth = clampSidebarWidth(drag.startWidth + event.clientX - drag.startX);
    sidebarResizeRef.current = { ...drag, lastWidth: nextWidth };
    // Avoid synchronous localStorage writes for every pointer event; persist on pointer release.
    updateSidebarWidth(nextWidth, false);
  };

  const stopSidebarResize = (event: React.PointerEvent<HTMLDivElement>) => {
    const drag = sidebarResizeRef.current;
    if (drag?.pointerId === event.pointerId) {
      sidebarResizeRef.current = null;
      persistSidebarWidth(drag.lastWidth);
    }
  };

  const handleSidebarResizeKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    const nextWidth = resizeSidebarWidth(sidebarWidth, event.key);
    if (nextWidth === null) return;
    event.preventDefault();
    updateSidebarWidth(nextWidth);
  };

  // One persistent session, three destinations (ML_LAB_DESIGN §1). Secondary
  // views live in the Menu select so Experiment/Compare/Notebook stay primary;
  // ExploreView stays mounted underneath so draft, run and inspection survive.
  const DESTINATION_ICONS: Record<string, React.ReactNode> = {
    explore: (
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d="M10 3h4" />
        <path d="M11 3v5.2L5.8 17a2.4 2.4 0 0 0 2.1 3.5h8.2A2.4 2.4 0 0 0 18.2 17L13 8.2V3" />
        <path d="M8.5 14h7" />
      </svg>
    ),
    compare: (
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <rect x="3.5" y="4" width="6.5" height="16" rx="1.5" />
        <rect x="14" y="4" width="6.5" height="16" rx="1.5" />
      </svg>
    ),
    notebook: (
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d="M5 3h13a1 1 0 0 1 1 1v16a1 1 0 0 1-1 1H5z" />
        <path d="M5 3v18" />
        <path d="M9 8h6" />
        <path d="M9 12h6" />
      </svg>
    ),
  };

  const LAB_DESTINATION_ITEMS: { value: Tab; label: string }[] = [
    { value: "explore", label: "Experiment" },
    { value: "compare", label: "Compare" },
    { value: "notebook", label: "Notebook" },
  ];

  const destinationButtons = (
    <div className="mb-5" role="group" aria-label="Lab destinations">
      <nav aria-label="Lab workspace" className="space-y-1">
        {LAB_DESTINATION_ITEMS.map((t) => (
          <button key={t.value} type="button" aria-pressed={tab === t.value} onClick={() => { setTab(t.value); applyMobileSetup(); }} className={`relative flex min-h-11 w-full items-center gap-3 rounded-lg px-3 text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${tab === t.value ? "bg-accent text-accent-foreground" : "text-muted-foreground hover:bg-accent hover:text-foreground"}`}>
            {tab === t.value && <span aria-hidden="true" className="absolute inset-y-2 left-0 w-1 rounded-full bg-accent-2" />}
            <span aria-hidden="true" className="inline-flex">{DESTINATION_ICONS[t.value]}</span>
            {t.label}
          </button>
        ))}
      </nav>
      <label className="mt-3 flex items-center gap-2 text-sm text-muted-foreground">
        More views
        <select
          aria-label="More lab views"
          value={LAB_SECONDARY_TABS.some((t) => t.value === tab) ? tab : ""}
          onChange={(event) => {
            const next = event.target.value as Tab;
            if (next) {
              setTab(next);
              applyMobileSetup();
            }
          }}
          className="min-h-11 flex-1 rounded-lg border border-border bg-background px-2 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <option value="" disabled>Choose a view…</option>
          {LAB_SECONDARY_TABS.map((t) => (
            <option key={t.value} value={t.value}>{t.label}</option>
          ))}
        </select>
      </label>
    </div>
  );

  const compactDestinations = (
    <div role="group" aria-label="Lab destinations" className="mb-4 hidden flex-col items-center gap-1.5 px-1 md:flex">
      {LAB_DESTINATION_ITEMS.map((t) => (
        <button key={t.value} type="button" aria-pressed={tab === t.value} aria-label={t.label} title={t.label} onClick={() => setTab(t.value)} className={`inline-flex min-h-11 min-w-11 items-center justify-center rounded-lg transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${tab === t.value ? "bg-accent text-accent-foreground" : "text-muted-foreground hover:bg-accent hover:text-foreground"}`}>
          <span aria-hidden="true" className="inline-flex">{DESTINATION_ICONS[t.value]}</span>
        </button>
      ))}
    </div>
  );


  return (
    <div className="ml-lab flex flex-col min-h-screen bg-background">
      <AppNavbar workspaceLabel="ML Lab" />
      {/* No floating assistant bubble on first view (§9): the assistant
          lives in Menu → Tools as a dismissible panel (AIAssistant). */}
      <div className="flex flex-1 flex-col items-start md:flex-row">
        {/* Mobile sidebar toggle */}
        <button
          onClick={() => (sidebarOpen ? cancelMobileSetup() : setSidebarOpen(true))}
          className="md:hidden fixed bottom-[calc(1rem+env(safe-area-inset-bottom))] left-4 z-50 w-11 h-11 rounded-full bg-primary text-primary-foreground shadow-lg flex items-center justify-center"
          aria-label={sidebarOpen ? "Cancel setup and close" : "Open setup"}
          aria-expanded={sidebarOpen}
          aria-controls="app-sidebar-content"
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            {sidebarOpen ? (
              <><line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" /></>
            ) : (
              <><line x1="3" y1="6" x2="21" y2="6" /><line x1="3" y1="12" x2="21" y2="12" /><line x1="3" y1="18" x2="21" y2="18" /></>
            )}
          </svg>
        </button>

        {/* Sidebar - desktop always visible, mobile overlay */}
        <aside className={`
          ${sidebarOpen ? "translate-x-0" : "-translate-x-full"}
          md:translate-x-0
          fixed md:static inset-y-0 left-0 z-40
          ${sidebarCollapsed ? "md:w-16" : "md:w-[var(--app-sidebar-width)]"}
          w-80 max-md:w-[86vw] max-md:max-w-[320px]
          ${sidebarCollapsed ? "md:p-2" : "md:p-3"}
          border-r border-border bg-card p-4 max-md:pb-[calc(1rem+env(safe-area-inset-bottom))] overflow-y-auto flex-shrink-0 md:sticky md:top-0 md:h-dvh
          transition-[transform,width] duration-[180ms] ease-in-out motion-reduce:transition-none
        `} style={{ "--app-sidebar-width": `${sidebarWidth}px` } as React.CSSProperties} aria-label="Algorithm controls">
          {/* Mobile setup sheet header (§7): Cancel restores the pre-sheet
              configuration; Apply returns to the chart keeping edits. */}
          <div className="mb-3 flex items-center justify-between gap-2 md:hidden">
            <span className="text-sm font-semibold text-foreground">Setup</span>
            <span className="flex gap-2">
              <button type="button" onClick={cancelMobileSetup} className="min-h-11 rounded-md border border-border px-3 py-1.5 text-xs font-medium transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
                Cancel
              </button>
              <button type="button" onClick={applyMobileSetup} className="min-h-11 rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground transition-colors duration-150 hover:bg-primary/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
                Apply
              </button>
            </span>
          </div>
          <div className={`mb-3 flex items-center gap-2 border-b border-border pb-3 max-md:hidden ${sidebarCollapsed ? "flex-col" : "justify-between"}`}>
            {!sidebarCollapsed && <span className="min-w-0 text-xs font-semibold uppercase tracking-[0.12em] text-muted-foreground">Setup</span>}
            <span className={`flex items-center gap-1 ${sidebarCollapsed ? "flex-col" : "shrink-0"}`}>
            <button
              type="button"
              onClick={toggleSidebarCollapsed}
              aria-label={sidebarCollapsed ? "Expand algorithm controls" : "Collapse algorithm controls"}
              aria-expanded={!sidebarCollapsed}
              aria-controls="app-sidebar-content"
              title={sidebarCollapsed ? "Expand controls" : "Collapse controls"}
              className="inline-flex h-10 w-10 items-center justify-center rounded-md border border-border bg-background text-muted-foreground transition-colors hover:border-primary/40 hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                {sidebarCollapsed ? <><path d="m9 18 6-6-6-6" /><path d="M4 4v16" /></> : <><path d="m15 18-6-6 6-6" /><path d="M20 4v16" /></>}
              </svg>
            </button>
            <button
              type="button"
              onClick={resetSidebarLayout}
              aria-label="Reset sidebar layout"
              title="Reset sidebar width and expanded state"
              className="inline-flex h-10 w-10 items-center justify-center rounded-md border border-border bg-background text-muted-foreground transition-colors hover:border-primary/40 hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M3 12a9 9 0 1 0 2.6-6.4L3 8" /><path d="M3 3v5h5" />
              </svg>
            </button>
            </span>
          </div>
          {sidebarCollapsed && compactDestinations}
          <div id="app-sidebar-content" className={sidebarCollapsed ? "md:hidden" : ""}>
          {destinationButtons}
          {(tab === "explore" || tab === "stream" || tab === "playground") && <LabSetupFolder />}
          {tab === "tools" && (
            <div className="p-4 text-xs text-muted-foreground">
              Use the tools panel on the right to explore PCA, generate code, and ask AI questions.
            </div>
          )}
          {tab === "stream" && (
            <div className="mt-4 px-4">
              <div className="text-[10px] text-muted-foreground bg-muted/50 rounded-md p-2">
                Streaming supports: AdaBoost, Gradient Boosting, Random Forest, SGD, Decision Tree, MLP
              </div>
            </div>
          )}
          {tab === "taxonomy" && <div className="px-4 text-xs text-muted-foreground">Filter algorithms by boundary geometry</div>}
          {tab === "help" && <HelpPanel />}
          </div>
        </aside>

        {!sidebarCollapsed && (
          <div
            role="separator"
            aria-label="Resize algorithm controls panel"
            aria-orientation="vertical"
            aria-controls="app-sidebar-content"
            aria-valuemin={MIN_SIDEBAR_WIDTH}
            aria-valuemax={MAX_SIDEBAR_WIDTH}
            aria-valuenow={sidebarWidth}
            aria-valuetext={`${sidebarWidth} pixels wide`}
            tabIndex={0}
            onPointerDown={handleSidebarResizeStart}
            onPointerMove={handleSidebarResizeMove}
            onPointerUp={stopSidebarResize}
            onPointerCancel={stopSidebarResize}
            onLostPointerCapture={stopSidebarResize}
            onKeyDown={handleSidebarResizeKeyDown}
            className="hidden md:flex flex-none items-center justify-center cursor-col-resize touch-none group focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
            style={{ width: SIDEBAR_RESIZER_WIDTH }}
            title="Drag to resize; use arrow keys, Home, or End"
          >
            <span aria-hidden="true" className="h-10 w-1 rounded-full bg-border group-hover:bg-primary/60 group-focus-visible:bg-primary" />
          </div>
        )}

        {/* Mobile sidebar backdrop */}
        {sidebarOpen && (
          <div
            className="md:hidden fixed inset-0 bg-black/50 z-30"
            onClick={cancelMobileSetup}
            aria-hidden="true"
          />
        )}

        <main className="flex-1 min-w-0 w-full bg-background">
          {/* The experiment session stays mounted under Compare/Notebook and
              secondary views: draft, committed run, chart domain, active row
              and selected analysis are retained when leaving (design §1). */}
          <div hidden={tab !== "explore"}>
            <ExploreView sidebarWidth={sidebarCollapsed ? COLLAPSED_SIDEBAR_WIDTH : sidebarWidth + SIDEBAR_RESIZER_WIDTH} audienceMode={audienceMode} onAudienceModeChange={selectAudienceMode} onNotebookProps={handleNotebookProps} onOpenNotebook={() => setTab("notebook")} />
          </div>
          {tab === "notebook" && (
            <NotebookView notebookProps={notebookProps} onNavigate={(destination) => setTab(destination)} />
          )}
          {tab === "taxonomy" && <div className="p-4 md:p-8"><TaxonomyExplorer /></div>}
          {tab === "compare" && (
            <CompareView runLocalExperiment={runCataloguedLocal} cancelLocalExperiment={cancelLocalRequest} baselineAlgorithm={notebookProps?.config?.algorithm} baselineFamily={notebookProps?.config?.family} algorithm={algorithm} datasetName={datasetName} noise={noise} nSamples={nSamples} />
          )}
          {tab === "stream" && (
            <div className="flex items-center justify-center p-4 max-md:p-3 md:p-8">
              <div className="w-full max-w-[600px]">
                <StreamingViz algorithm={algorithm} datasetName={datasetName} hyperparameters={hyperparameters} resolution={resolution} noise={noise} nSamples={nSamples} width={streamSize} height={streamSize} localFirstMode={true} />
              </div>
            </div>
          )}
          {tab === "playground" && (
            <div className="p-4 md:p-8 max-w-4xl mx-auto">
              <TrainingPlayground
                algorithm={algorithm}
                datasetName={datasetName}
                hyperparameters={hyperparameters}
                noise={noise}
                nSamples={nSamples}
                localFirstMode={true}
              />
            </div>
          )}
          {tab === "tools" && (
            <div className="p-4 md:p-8 max-w-4xl mx-auto space-y-6 md:space-y-8">
              <PCAExplorer datasetName={datasetName} noise={noise} nSamples={nSamples}
                runLocal={runCataloguedLocal} cancelLocal={cancelLocalRequest} />
              <div className="border-t border-border pt-6 md:pt-8">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6 md:gap-8">
                  <div>
                    <CodeGenerator algorithm={algorithm} datasetName={datasetName} hyperparameters={hyperparameters} noise={noise} nSamples={nSamples} resolution={resolution} />
                  </div>
                  <div className="h-72 md:h-96">
                    <AIAssistant algorithm={algorithm} datasetName={datasetName} />
                  </div>
                </div>
              </div>
            </div>
          )}
          {tab === "help" && (
            <div className="flex-1 flex items-center justify-center p-4 md:p-8">
              <div className="text-center max-w-md">
                <div className="text-4xl mb-4">?</div>
                <h2 className="text-lg font-semibold text-foreground mb-2">Confluence Help</h2>
                <p className="text-sm text-muted-foreground mb-4">
                  Browse the help topics in the left panel to learn how to use the visualization tool, understand algorithm outputs, and master the analysis tools.
                </p>
                <div className="flex flex-wrap gap-2 justify-center">
                  <button onClick={() => setTab("explore")} className="px-3 py-1.5 rounded-md bg-primary text-primary-foreground text-xs font-medium hover:bg-primary/90 transition-colors">
                    Start Exploring
                  </button>
                  <button onClick={() => setTab("compare")} className="px-3 py-1.5 rounded-md border border-border text-foreground text-xs font-medium hover:bg-accent transition-colors">
                    Compare Algorithms
                  </button>
                </div>
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
export function LabShell() {
  return (
    <QueryClientProvider client={queryClient}>
      <LabShellInner />
    </QueryClientProvider>
  );
}
