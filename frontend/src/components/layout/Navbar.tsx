"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { SearchPalette } from "@/components/layout/SearchPalette";

const NAV_LINKS = [
  { href: "/labs", label: "Labs" },
  { href: "/#features", label: "Features" },
  { href: "/#algorithms", label: "Algorithms" },
  { href: "/resources", label: "Resources" },
  { href: "/#architecture", label: "Architecture" },
];

export function Navbar() {
  const [isScrolled, setIsScrolled] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);

  useEffect(() => {
    const handleScroll = () => {
      setIsScrolled(window.scrollY > 8);
    };
    window.addEventListener("scroll", handleScroll, { passive: true });
    handleScroll();
    return () => window.removeEventListener("scroll", handleScroll);
  }, []);

  useEffect(() => {
    document.body.style.overflow = mobileOpen ? "hidden" : "";
    return () => {
      document.body.style.overflow = "";
    };
  }, [mobileOpen]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setSearchOpen((v) => !v);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <header
      className={`fixed top-0 right-0 left-0 z-50 border-b transition-[background-color,border-color,box-shadow] duration-200 ${
        isScrolled || mobileOpen
          ? "chrome-blur border-border/70 bg-background/75 shadow-hairline"
          : "border-border/50 bg-background/40 backdrop-blur-[2px]"
      }`}
    >
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:top-4 focus:left-4 focus:z-[60] focus:rounded-full focus:bg-background focus:px-4 focus:py-2 focus:text-sm focus:shadow-card"
      >
        Skip to content
      </a>
      <nav
        aria-label="Primary"
        className="mx-auto flex h-14 max-md:h-16 w-full max-w-(--nav-max) items-center px-6"
      >
        <Link
          href="/"
          className="group flex items-center gap-2.5 transition-opacity duration-150 hover:opacity-70 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-foreground"
          aria-label="Confluence home"
        >
          <svg width="26" height="26" viewBox="0 0 26 26" fill="none" aria-hidden="true" className="shrink-0">
            <path d="M2 5 C8 5, 10 10, 13 13" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
            <path d="M2 13 L13 13" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
            <path d="M2 21 C8 21, 10 16, 13 13" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
            <circle cx="20" cy="13" r="3.2" fill="currentColor" />
          </svg>
          <span className="font-display text-[17px] font-bold tracking-[var(--tracking-display)] text-foreground">Confluence</span>
        </Link>

        {/* Desktop nav — left-aligned editorial index beside the masthead */}
        <div className="ml-10 hidden flex-1 items-center gap-1 md:flex">
          {NAV_LINKS.map((link, index) => (
            <Link
              key={link.href}
              href={link.href}
              className="group font-ui rounded-full px-3.5 py-1.5 text-sm font-normal tracking-[-0.01em] text-foreground/70 transition-colors duration-200 hover:bg-foreground/[0.05] hover:text-foreground focus-visible:bg-foreground/[0.06]"
            >
              <span aria-hidden="true" className="mr-1.5 font-mono text-[10px] tabular-nums text-muted-foreground transition-colors group-hover:text-foreground">
                {String(index + 1).padStart(2, "0")}
              </span>
              {link.label}
            </Link>
          ))}
        </div>

        <div className="ml-auto hidden items-center gap-2.5 md:flex">
          <button
            type="button"
            onClick={() => setSearchOpen(true)}
            aria-label="Search (Control K)"
            className="font-ui group inline-flex h-9 items-center gap-2 border border-border bg-foreground/[0.03] pr-1.5 pl-3 text-sm text-muted-foreground transition-colors duration-200 hover:border-border-strong hover:bg-foreground/[0.05] hover:text-foreground"
            style={{ borderRadius: 999 }}
          >
            <svg
              width="13"
              height="13"
              viewBox="0 0 16 16"
              fill="none"
              aria-hidden="true"
            >
              <circle cx="7" cy="7" r="5" stroke="currentColor" strokeWidth="1.5" />
              <line x1="11" y1="11" x2="14.5" y2="14.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
            </svg>
            Search
            <kbd className="font-mono border border-border bg-card px-1.5 py-px text-[10px] tracking-wider text-muted-foreground" style={{ borderRadius: 999 }}>
              ⌘K
            </kbd>
          </button>
          <Link
            href="/app"
            className="font-ui inline-flex h-9 items-center bg-primary px-4 text-sm font-medium text-primary-foreground transition-[transform,opacity] duration-150 hover:scale-[1.02] hover:opacity-90 active:scale-[0.98]"
            style={{ borderRadius: 999 }}
          >
            Launch Tool
          </Link>
        </div>

        {/* Mobile toggle */}
        <button
          type="button"
          onClick={() => setMobileOpen((v) => !v)}
          aria-expanded={mobileOpen}
          aria-label={mobileOpen ? "Close menu" : "Open menu"}
          className="ml-auto flex h-10 w-10 max-md:h-11 max-md:w-11 flex-col items-center justify-center gap-1.5 rounded-full transition-colors duration-150 hover:bg-foreground/[0.05] md:hidden"
        >
          <span
            className={`block h-px w-5 max-md:w-6 bg-foreground transition-transform duration-200 ${
              mobileOpen ? "translate-y-[3.5px] rotate-45" : ""
            }`}
          />
          <span
            className={`block h-px w-5 max-md:w-6 bg-foreground transition-transform duration-200 ${
              mobileOpen ? "-translate-y-[3.5px] -rotate-45" : ""
            }`}
          />
        </button>
      </nav>

      {/* Mobile menu */}
      {mobileOpen && (
        <div className="chrome-blur border-t border-border bg-background/85 md:hidden">
          <nav
            aria-label="Mobile"
            className="flex flex-col gap-1 px-5 max-md:px-4 py-6 max-md:py-4 max-h-[calc(100dvh-3.5rem)] overflow-y-auto mobile-safe-bottom"
          >
            <button
              type="button"
              onClick={() => {
                setMobileOpen(false);
                setSearchOpen(true);
              }}
              className="font-ui mb-3 inline-flex min-h-[44px] items-center gap-3 border border-border bg-foreground/[0.03] px-4 text-[15px] text-muted-foreground"
              style={{ borderRadius: 10 }}
            >
              <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <circle cx="7" cy="7" r="5" stroke="currentColor" strokeWidth="1.5" />
                <line x1="11" y1="11" x2="14.5" y2="14.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
              </svg>
              Search algorithms…
            </button>
            {NAV_LINKS.map((link) => (
              <Link
                key={link.href}
                href={link.href}
                onClick={() => setMobileOpen(false)}
                className="font-ui border-b border-border py-3 max-md:min-h-[48px] max-md:flex max-md:items-center text-[15px] text-foreground/80 transition-colors hover:bg-foreground/[0.03] hover:text-foreground focus-visible:bg-foreground/[0.05]"
              >
                {link.label}
              </Link>
            ))}
            <Link
              href="/app"
              onClick={() => setMobileOpen(false)}
              className="font-ui mt-5 inline-flex min-h-[44px] items-center justify-center bg-primary text-[15px] font-medium text-primary-foreground transition-opacity duration-150 hover:opacity-90"
              style={{ borderRadius: 999 }}
            >
              Launch Tool
            </Link>
          </nav>
        </div>
      )}
      <SearchPalette open={searchOpen} onClose={() => setSearchOpen(false)} />
    </header>
  );
}
