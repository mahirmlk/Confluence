import React from "react";
import Link from "next/link";
import { Reveal } from "./Reveal";

const ASSURANCES = ["Real computation", "Runs locally", "First principles"];

export function FinalCTA() {
  return (
    <section aria-labelledby="final-cta-heading" className="scroll-reveal border-t border-border bg-white">
      <div className="page-shell py-20 max-md:py-16 md:py-28">
        <Reveal>
          <h2
            id="final-cta-heading"
            className="max-w-5xl text-[clamp(2.6rem,6.5vw,5.5rem)] leading-[1.02] font-bold tracking-[var(--tracking-display)] text-foreground"
          >
            Understand the model.
            <br />
            <span className="text-muted-foreground/70">Don&rsquo;t just run it.</span>
          </h2>
        </Reveal>

        <Reveal delay={120}>
          <p className="mt-6 max-w-xl text-lg leading-relaxed text-muted-foreground">
            Open the ML lab and watch a fit happen — on your data, in your browser, with the evidence attached.
          </p>
        </Reveal>

        <Reveal delay={180}>
          <div className="mt-10 flex flex-col gap-4 max-md:gap-3 sm:flex-row">
            <Link
              href="/app"
              className="inline-flex h-[54px] items-center justify-center rounded-full bg-foreground px-9 text-[0.95rem] font-medium text-background shadow-card transition-[transform,opacity] duration-150 hover:scale-[1.02] hover:opacity-90 active:scale-[0.98] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-foreground"
            >
              Open the ML lab
            </Link>
            <Link
              href="/labs"
              className="inline-flex h-[54px] items-center justify-center rounded-full border border-border bg-white px-9 text-[0.95rem] font-medium text-foreground transition-[border-color,transform] duration-150 hover:border-foreground/50 active:scale-[0.98] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-foreground"
            >
              Explore the labs
            </Link>
          </div>
        </Reveal>

        <Reveal delay={240}>
          <ul
            aria-label="Assurances"
            className="mt-14 flex flex-col gap-3 border-t border-border pt-6 text-sm text-muted-foreground sm:flex-row sm:items-center sm:gap-0 sm:divide-x sm:divide-border"
          >
            {ASSURANCES.map((a) => (
              <li key={a} className="flex items-center gap-2.5 sm:px-6 sm:first:pl-0">
                <span aria-hidden="true" className="inline-block h-1 w-1 rounded-full bg-foreground/40" />
                {a}
              </li>
            ))}
          </ul>
        </Reveal>
      </div>
    </section>
  );
}
