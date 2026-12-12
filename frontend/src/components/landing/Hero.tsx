import React from "react";
import Link from "next/link";
import { LAB_MODULES } from "@/lib/compute/lab-registry.cjs";
import { BoundaryPlayground } from "./BoundaryPlayground";

const STATS = [
  { value: `${LAB_MODULES.length}`, label: "interactive labs" },
  { value: "8", label: "interactive paper pages" },
  { value: "0", label: "servers needed for core labs" },
];

export function Hero() {
  return (
    <section aria-labelledby="hero-heading" className="relative overflow-hidden bg-white">
      <div className="page-shell relative pt-32 pb-14 max-md:pt-28 md:pt-40 md:pb-20">
        <div className="max-w-4xl">
          <h1
            id="hero-heading"
            className="font-display text-[clamp(2.9rem,7.5vw,6rem)] leading-[0.98] font-bold tracking-[var(--tracking-display)] text-foreground"
          >
            Machine learning,
            <br />
            <span
              className="bg-clip-text text-transparent"
              style={{ backgroundImage: "linear-gradient(100deg, var(--hero-secondary-from), var(--hero-secondary-to))" }}
            >
              made visible.
            </span>
          </h1>
          <p className="mt-6 max-w-xl text-lg leading-relaxed text-muted-foreground md:text-xl">
            Confluence is a local-first machine-learning laboratory: {LAB_MODULES.length} browser labs, 38 algorithms, and 8 paper deep-dives where every boundary, loss curve, and attribution is computed live on your device. Try the fit below — drag the noise.
          </p>
          <div className="mt-9 flex flex-col gap-3 sm:flex-row sm:items-center">
            <Link
              href="/app"
              className="inline-flex h-12 items-center justify-center rounded-full bg-foreground px-7 text-[0.95rem] font-medium text-background shadow-card transition-[transform,opacity] duration-150 hover:scale-[1.02] hover:opacity-90 active:scale-[0.98] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-foreground"
            >
              Open the ML lab
            </Link>
            <Link
              href="/labs"
              className="inline-flex h-12 items-center justify-center rounded-full border border-border bg-white px-7 text-[0.95rem] font-medium text-foreground transition-[border-color,transform] duration-150 hover:border-foreground/50 active:scale-[0.98] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-foreground"
            >
              Browse {LAB_MODULES.length} labs
            </Link>
          </div>
        </div>

        <div className="scroll-reveal mt-12 md:mt-16">
          <BoundaryPlayground />
        </div>

        <dl className="mt-10 grid grid-cols-3 gap-6 border-t border-border pt-8 max-md:grid-cols-1 max-md:gap-4 sm:grid-cols-3">
          {STATS.map((stat) => (
            <div key={stat.label}>
              <dd className="font-display text-3xl font-semibold tracking-[var(--tracking-display)] tabular-nums text-foreground">{stat.value}</dd>
              <dt className="mt-1 text-sm text-muted-foreground">{stat.label}</dt>
            </div>
          ))}
        </dl>
      </div>
    </section>
  );
}
