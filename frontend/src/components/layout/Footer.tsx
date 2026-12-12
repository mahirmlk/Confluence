"use client";

import Link from "next/link";
import { AnalyticsConsentControl } from "@/components/privacy/AnalyticsConsentControl";

const FOOTER_COLUMNS: { heading: string; links: { label: string; href: string }[] }[] = [
  {
    heading: "Product",
    links: [
      { label: "Features", href: "/#features" },
      { label: "Algorithms", href: "/#algorithms" },
      { label: "Datasets", href: "/#datasets" },
      { label: "Architecture", href: "/#architecture" },
    ],
  },
  {
    heading: "Learn",
    links: [
      { label: "Resources", href: "/#resources" },
      { label: "Algorithm encyclopedia", href: "/algorithms" },
      { label: "Learning roadmap", href: "/resources" },
    ],
  },
  {
    heading: "Project",
    links: [
      { label: "Launch visualizer", href: "/app" },
      { label: "GitHub", href: "https://github.com/mahirmlk" },
      { label: "API reference", href: "/app" },
    ],
  },
];

const SOCIAL_LINKS = [
  {
    label: "GitHub",
    href: "https://github.com/mahirmlk",
    icon: (
      <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
        <path d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.531 1.032 1.531 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z" />
      </svg>
    ),
  },
  {
    label: "X / Twitter",
    href: "https://x.com/mahirmllk",
    icon: (
      <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
        <path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z" />
      </svg>
    ),
  },
  {
    label: "Portfolio",
    href: "https://www.mahirmalik.in/",
    icon: (
      <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
        <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-1 17.93c-3.95-.49-7-3.85-7-7.93 0-.62.08-1.21.21-1.79L9 15v1c0 1.1.9 2 2 2v1.93zm6.9-2.54c-.26-.81-1-1.39-1.9-1.39h-1v-3c0-.55-.45-1-1-1H8v-2h2c.55 0 1-.45 1-1V7h2c1.1 0 2-.9 2-2v-.41c2.93 1.19 5 4.06 5 7.41 0 2.08-.8 3.97-2.1 5.39z" />
      </svg>
    ),
  },
];

export function Footer() {
  const year = new Date().getFullYear();

  const scrollToTop = () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <footer className="border-t border-border bg-surface">
      <div className="page-shell pt-16 max-md:pt-12 md:pt-20">
        <div className="grid gap-12 lg:grid-cols-[1.3fr_2fr]">
          {/* Brand + status */}
          <div>
            <p className="flex items-center gap-2.5 font-display text-[17px] font-bold tracking-[var(--tracking-display)] text-foreground">
              <svg width="22" height="22" viewBox="0 0 26 26" fill="none" aria-hidden="true" className="shrink-0">
                <path d="M2 5 C8 5, 10 10, 13 13" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
                <path d="M2 13 L13 13" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
                <path d="M2 21 C8 21, 10 16, 13 13" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
                <circle cx="20" cy="13" r="3.2" fill="currentColor" />
              </svg>
              Confluence
            </p>
            <p className="font-ui mt-4 max-w-xs text-[0.9rem] max-md:text-base leading-relaxed text-muted-foreground">
              Explore supported experiments computed in your browser, inspect the evidence, and keep guest runs on this device. Account sync is a separate, explicit action.
            </p>
            <p className="font-ui mt-6 inline-flex items-center gap-2.5 rounded-full border border-border bg-card px-3.5 py-2 text-xs font-medium text-muted-foreground shadow-hairline">
              <span className="inline-block h-1.5 w-1.5 rounded-full bg-status-ok" aria-hidden="true" />
              Local compute · supported experiments
            </p>
            <AnalyticsConsentControl />
            <div className="mt-6 flex items-center gap-2.5">
              {SOCIAL_LINKS.map((s) => (
                <a
                  key={s.label}
                  href={s.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  aria-label={s.label}
                  className="flex h-9 w-9 max-md:h-11 max-md:w-11 items-center justify-center rounded-lg border border-border bg-card text-muted-foreground shadow-hairline transition-[border-color,background-color,color] duration-150 hover:border-foreground/40 hover:text-foreground"
                >
                  {s.icon}
                </a>
              ))}
            </div>
          </div>

          {/* Link columns */}
          <nav aria-label="Footer" className="grid grid-cols-2 gap-8 max-sm:grid-cols-1 max-sm:gap-6 sm:grid-cols-3">
            {FOOTER_COLUMNS.map((col) => (
              <div key={col.heading}>
                <h2 className="mono-label">{col.heading}</h2>
                <ul className="mt-5 space-y-3">
                  {col.links.map((link) => (
                    <li key={link.label}>
                      <Link
                        href={link.href}
                        className="font-ui text-[0.9rem] max-md:text-base text-muted-foreground transition-colors duration-150 hover:text-foreground hover:underline hover:decoration-border-strong hover:underline-offset-4"
                      >
                        {link.label}
                      </Link>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </nav>
        </div>

        {/* Giant wordmark */}
        <div aria-hidden="true" className="mt-16 overflow-hidden select-none md:mt-20">
          <p
            className="footer-wordmark font-display text-center text-[13.5vw] leading-[0.85] font-extrabold tracking-[-0.05em] lg:text-[10rem]"
          >
            CONFLUENCE
          </p>
        </div>

        {/* Bottom bar */}
        <div className="flex flex-col gap-3 border-t border-border py-7 md:flex-row md:items-center md:justify-between">
          <p className="font-ui text-[0.85rem] text-muted-foreground">
            Built for learning how ML actually works.
          </p>
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
            <p className="font-ui text-xs text-muted-foreground">
              © {year} Confluence ·{" "}
              <a
                href="https://www.mahirmalik.in/"
                target="_blank"
                rel="noopener noreferrer"
                className="underline underline-offset-2 transition-colors hover:text-foreground"
              >
                Mahir Malik
              </a>{" "}
              · MIT License
            </p>
            <button
              type="button"
              onClick={scrollToTop}
              className="font-ui group inline-flex items-center gap-2 text-xs font-medium text-muted-foreground transition-colors duration-150 hover:text-foreground"
            >
              Back to top
              <span aria-hidden="true" className="inline-block transition-transform duration-150 group-hover:-translate-y-0.5">
                ↑
              </span>
            </button>
          </div>
        </div>
      </div>
    </footer>
  );
}
