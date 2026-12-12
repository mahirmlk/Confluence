import React from "react";
import Link from "next/link";
import { HeroVideo } from "./HeroVideo";

export function Hero() {
  return (
    <section aria-labelledby="hero-heading" className="overflow-hidden bg-white">
      <div className="hero-intro">
        <HeroVideo />
        <div className="hero-intro__content page-shell">
          <p className="hero-intro__eyebrow">A hands-on machine learning lab</p>
          <h1 id="hero-heading" className="hero-intro__title">
            <span className="hero-intro__title-line">See what your model</span>
            <span className="hero-intro__title-line hero-intro__title-line--light">is <span className="hero-intro__title-accent">learning</span>.</span>
          </h1>
          <p className="hero-intro__copy">
            Move a point or change a setting. Confluence shows how the model&apos;s
            boundary and predictions respond, right in your browser.
          </p>
          <div className="hero-intro__actions">
            <Link href="/app" className="hero-intro__primary">
              Open the ML lab
            </Link>
            <Link href="/labs" className="hero-intro__secondary">
              Explore the labs
            </Link>
          </div>
        </div>
      </div>
    </section>
  );
}
