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
      <nav className="h-12 border-b border-border bg-card/80 backdrop-blur-xl flex items-center px-3 md:px-4 flex-shrink-0 font-instrument-serif text-lg">
        <Link href="/" className="flex items-center gap-2 mr-4 md:mr-6">
          <span className="text-sm font-bold text-foreground tracking-wider font-montserrat uppercase">Confluence</span>
        </Link>
        <div className="flex-1" />
        <Link href="/datasets" className="mr-3 text-xs md:text-sm text-muted-foreground hover:text-foreground transition-colors">
          Datasets
        </Link>
        <button
          type="button"
          onClick={() => setSearchOpen(true)}
          aria-label="Search Confluence (Command or Control K)"
          className="mr-3 inline-flex min-h-9 items-center gap-2 border border-border bg-background px-3 text-xs text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          style={{ borderRadius: 999 }}
        >
          <span aria-hidden="true">⌕</span>
          Search
          <kbd className="font-mono hidden border border-border px-1 py-0.5 text-[10px] sm:inline" style={{ borderRadius: 4 }}>⌘K / Ctrl K</kbd>
        </button>
        <Link href="/" className="text-xs md:text-sm text-muted-foreground hover:text-foreground transition-colors">
          Back to Home
        </Link>
      </nav>
      <SearchPalette open={searchOpen} onClose={() => setSearchOpen(false)} />
    </>
  );
}
