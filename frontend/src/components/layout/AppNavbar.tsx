"use client";

import React, { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useAppStore } from "@confluence/ui-core/store";
import type { AudienceMode } from "@confluence/app-core/audience-mode";
import { parseLabView, ThemeToggle } from "@/components/ui/UrlState";
import { SearchPalette } from "@/components/layout/SearchPalette";

/**
 * ML-lab header (ML_LAB_DESIGN §1): wordmark goes home, Search keeps
 * Cmd/Ctrl + K, and one Menu carries All labs, Datasets, Reading view,
 * Tools, Share settings, Export, Appearance and Help. Reading-view and
 * tool destinations are handed to the lab shell via CustomEvents so the
 * shared session above the Experiment/Compare/Notebook switches is kept.
 */
export const LAB_READING_VIEW_EVENT = "confluence:reading-view";
export const LAB_GOTO_EVENT = "confluence:lab-goto";
export const LAB_EXPORT_EVENT = "confluence:lab-export";

const READING_VIEW_OPTIONS: { value: AudienceMode; label: string }[] = [
  { value: "explore", label: "Explore — concise" },
  { value: "learn", label: "Learn — guided prompts" },
  { value: "research", label: "Research — raw evidence" },
];

export function AppNavbar({ center, workspaceLabel }: { center?: React.ReactNode; workspaceLabel?: string } = {}) {
  const [searchOpen, setSearchOpen] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [shareFeedback, setShareFeedback] = useState("");
  const menuButtonRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const { algorithm, hyperparameters, datasetName, resolution, noise, nSamples } = useAppStore();

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setSearchOpen((isOpen) => !isOpen);
      }
      if (event.key === "Escape") setMenuOpen(false);
    };
    const onPointerDown = (event: PointerEvent) => {
      if (menuRef.current && !menuRef.current.contains(event.target as Node)) setMenuOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("pointerdown", onPointerDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("pointerdown", onPointerDown);
    };
  }, []);

  const closeMenu = (restoreFocus = false) => {
    setMenuOpen(false);
    if (restoreFocus) menuButtonRef.current?.focus();
  };

  const chooseReadingView = (mode: AudienceMode) => {
    window.dispatchEvent(new CustomEvent<AudienceMode>(LAB_READING_VIEW_EVENT, { detail: mode }));
    closeMenu(true);
  };

  const goToTab = (tab: string) => {
    window.dispatchEvent(new CustomEvent<string>(LAB_GOTO_EVENT, { detail: tab }));
    closeMenu(true);
  };

  const copyShareSettings = async () => {
    const params = new URLSearchParams();
    params.set("algo", algorithm);
    params.set("dataset", datasetName);
    params.set("resolution", String(resolution));
    params.set("noise", String(noise));
    params.set("nSamples", String(nSamples));
    Object.entries(hyperparameters).forEach(([k, v]) => params.set(k, String(v)));
    const currentView = parseLabView(window.location.search);
    if (currentView && currentView !== "experiment") params.set("view", currentView);
    const url = `${window.location.origin}/app?${params.toString()}`;
    try {
      await navigator.clipboard.writeText(url);
      setShareFeedback("Share link copied. It carries settings only — reattach custom data to reopen uploaded rows.");
    } catch {
      setShareFeedback(`Copy this link manually: ${url}`);
    }
  };

  const exportChart = () => {
    window.dispatchEvent(new Event(LAB_EXPORT_EVENT));
    closeMenu(true);
  };

  const menuItemClass =
    "flex min-h-11 w-full items-center rounded-md px-3 py-2 text-left text-sm text-foreground transition-colors duration-150 hover:bg-foreground/[0.05] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring";

  return (
    <>
      <nav className="chrome-blur flex h-14 flex-shrink-0 items-center border-b border-border bg-card/90 px-4 md:h-14 md:px-5" aria-label="ML lab">
        <Link href="/" className="mr-3 flex items-center gap-2 transition-opacity duration-150 hover:opacity-70 md:mr-4">
          <span className="font-montserrat text-sm font-bold uppercase tracking-[0.08em] text-foreground">Confluence</span>
        </Link>
        {workspaceLabel && (
          <>
            <span aria-hidden="true" className="hidden h-5 w-px bg-border sm:block" />
            <span className="ml-3 hidden text-sm font-medium text-muted-foreground sm:block">{workspaceLabel}</span>
          </>
        )}
        <div className="flex flex-1 items-center justify-center">{center}</div>
        <button
          type="button"
          onClick={() => setSearchOpen(true)}
          aria-label="Search Confluence (Command or Control K)"
          className="mr-2 inline-flex min-h-9 items-center gap-2 border border-border bg-foreground/[0.03] px-3 text-xs text-muted-foreground transition-colors duration-150 hover:border-border-strong hover:bg-foreground/[0.05] hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          style={{ borderRadius: 999 }}
        >
          <span aria-hidden="true">⌕</span>
          Search
          <kbd className="font-mono hidden border border-border bg-card px-1 py-0.5 text-[10px] sm:inline" style={{ borderRadius: 6 }}>⌘K / Ctrl K</kbd>
        </button>
        <div className="relative" ref={menuRef}>
          <button
            ref={menuButtonRef}
            type="button"
            aria-haspopup="menu"
            aria-expanded={menuOpen}
            aria-controls="ml-lab-menu"
            onClick={() => setMenuOpen((open) => !open)}
            className="inline-flex min-h-9 items-center gap-1.5 rounded-full px-3 text-xs font-medium text-foreground transition-colors duration-150 hover:bg-foreground/[0.05] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring md:text-sm"
          >
            Menu
            <span aria-hidden="true">{menuOpen ? "▴" : "▾"}</span>
          </button>
          {menuOpen && (
            <div
              id="ml-lab-menu"
              role="menu"
              aria-label="ML lab menu"
              className="absolute right-0 top-[calc(100%+8px)] z-50 w-72 max-w-[calc(100vw-2rem)] rounded-xl border border-border bg-card p-2 shadow-lg"
            >
              <Link href="/labs" role="menuitem" className={menuItemClass} onClick={() => closeMenu()}>All labs</Link>
              <Link href="/datasets" role="menuitem" className={menuItemClass} onClick={() => closeMenu()}>Datasets</Link>
              <p className="px-3 pb-1 pt-2 text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">Reading view</p>
              <div role="group" aria-label="Reading view">
                {READING_VIEW_OPTIONS.map((option) => (
                  <button key={option.value} type="button" role="menuitem" className={menuItemClass} onClick={() => chooseReadingView(option.value)}>
                    {option.label}
                  </button>
                ))}
              </div>
              <p className="px-3 pb-1 pt-2 text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">Tools</p>
              <button type="button" role="menuitem" className={menuItemClass} onClick={() => goToTab("tools")}>Projection, code &amp; assistant</button>
              <button type="button" role="menuitem" className={menuItemClass} onClick={() => goToTab("playground")}>Training playback</button>
              <button type="button" role="menuitem" className={menuItemClass} onClick={() => goToTab("stream")}>Live training</button>
              <button type="button" role="menuitem" className={menuItemClass} onClick={() => goToTab("taxonomy")}>Model taxonomy</button>
              <button type="button" role="menuitem" className={menuItemClass} onClick={() => goToTab("notebook")}>Save run (Notebook)</button>
              <p className="px-3 pb-1 pt-2 text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">Share, export &amp; appearance</p>
              <button type="button" role="menuitem" className={menuItemClass} onClick={() => void copyShareSettings()}>Share settings</button>
              {shareFeedback && <p role="status" className="px-3 py-1 text-[11px] leading-4 text-muted-foreground">{shareFeedback}</p>}
              <button type="button" role="menuitem" className={menuItemClass} onClick={exportChart}>Export chart (PNG)</button>
              <div className="flex items-center justify-between px-3 py-2">
                <span className="text-sm text-foreground">Appearance</span>
                <ThemeToggle />
              </div>
              <button type="button" role="menuitem" className={menuItemClass} onClick={() => goToTab("help")}>Help &amp; keyboard shortcuts</button>
            </div>
          )}
        </div>
      </nav>
      <SearchPalette open={searchOpen} onClose={() => setSearchOpen(false)} />
    </>
  );
}
