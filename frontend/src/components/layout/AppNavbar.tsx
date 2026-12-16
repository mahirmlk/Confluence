"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { SearchPalette } from "@/components/layout/SearchPalette";

export function AppNavbar() {
  const [searchOpen, setSearchOpen] = useState(false);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setSearchOpen((isOpen) => !isOpen);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  return (
    <>
      <nav className="chrome-blur flex h-12 flex-shrink-0 items-center border-b border-border bg-card/80 px-4 md:px-6">
        <Link href="/" className="mr-4 flex items-center gap-2 transition-opacity duration-150 hover:opacity-70 md:mr-6">
          <span className="font-montserrat text-sm font-bold uppercase tracking-[0.08em] text-foreground">Confluence</span>
        </Link>
        <div className="flex-1" />
        <Link href="/datasets" className="mr-2 rounded-full px-2.5 py-1 text-xs text-muted-foreground transition-colors duration-150 hover:bg-foreground/[0.05] hover:text-foreground focus-visible:bg-foreground/[0.06] md:text-sm">
          Datasets
        </Link>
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
        <Link href="/" className="rounded-full px-2.5 py-1 text-xs text-muted-foreground transition-colors duration-150 hover:bg-foreground/[0.05] hover:text-foreground focus-visible:bg-foreground/[0.06] md:text-sm">
          Back to Home
        </Link>
      </nav>
      <SearchPalette open={searchOpen} onClose={() => setSearchOpen(false)} />
    </>
  );
}
