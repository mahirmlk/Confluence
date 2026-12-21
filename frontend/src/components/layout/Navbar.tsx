"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { SearchPalette } from "@/components/layout/SearchPalette";

const NAV_LINKS = [
  { href: "/", label: "Inside Confluence" },
  { href: "/labs", label: "The lab bench" },
  { href: "/paper-trail", label: "Paper trail" },
];

function SearchIcon() {
  return (
    <svg width="17" height="17" viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <circle cx="8.8" cy="8.8" r="5.8" stroke="currentColor" strokeWidth="1.5" />
      <path d="m13 13 4.2 4.2" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  );
}

export function Navbar() {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);

  useEffect(() => {
    document.body.style.overflow = mobileOpen ? "hidden" : "";
    return () => {
      document.body.style.overflow = "";
    };
  }, [mobileOpen]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setSearchOpen((open) => !open);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <header className="landing-nav landing-nav--light">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:top-4 focus:left-4 focus:z-[60] focus:rounded-full focus:bg-white focus:px-4 focus:py-2 focus:text-sm focus:text-black">
        Skip to content
      </a>
      <nav aria-label="Primary" className="landing-nav__inner">
        <div className="landing-nav__links">
          {NAV_LINKS.map((link) => (
            <Link key={link.href} href={link.href} aria-current={pathname === link.href ? "page" : undefined} className="landing-nav__link">
              {link.label}
            </Link>
          ))}
        </div>

        <div className="landing-nav__actions">
          <button type="button" className="landing-nav__search" aria-label="Find a model (Control K)" onClick={() => setSearchOpen(true)}>
            <SearchIcon />
          </button>
          <Link href="/app" className="landing-nav__cta">Run a model</Link>
        </div>

        <button
          type="button"
          className="landing-nav__mobile-toggle"
          onClick={() => setMobileOpen((open) => !open)}
          aria-expanded={mobileOpen}
          aria-label={mobileOpen ? "Close menu" : "Open menu"}
        >
          <span>{mobileOpen ? "Close" : "Menu"}</span>
          <span className="landing-nav__mobile-icon" aria-hidden="true"><span /><span /></span>
        </button>
      </nav>

      {mobileOpen && (
        <nav aria-label="Mobile" className="landing-nav__mobile-menu">
          <button
            type="button"
            className="landing-nav__mobile-search"
            onClick={() => {
              setMobileOpen(false);
              setSearchOpen(true);
            }}
          >
            <SearchIcon />
            Find a model
          </button>
          {NAV_LINKS.map((link) => (
            <Link key={link.href} href={link.href} aria-current={pathname === link.href ? "page" : undefined} onClick={() => setMobileOpen(false)} className="landing-nav__mobile-link">
              {link.label}
            </Link>
          ))}
          <Link href="/app" onClick={() => setMobileOpen(false)} className="landing-nav__mobile-cta">
            Run a model
          </Link>
        </nav>
      )}
      <SearchPalette open={searchOpen} onClose={() => setSearchOpen(false)} />
    </header>
  );
}
