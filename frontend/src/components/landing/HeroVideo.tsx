"use client";

import { useEffect, useRef } from "react";

export function HeroVideo() {
  const videoRef = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
    const syncPlayback = () => {
      if (motionPreference.matches) {
        videoRef.current?.pause();
      } else {
        void videoRef.current?.play().catch(() => {
          // A still background remains visible when autoplay is unavailable.
        });
      }
    };

    syncPlayback();
    motionPreference.addEventListener("change", syncPlayback);
    return () => motionPreference.removeEventListener("change", syncPlayback);
  }, []);

  return (
    <video
      ref={videoRef}
      aria-hidden="true"
      className="hero-video"
      autoPlay
      loop
      muted
      playsInline
      preload="metadata"
      poster="/hero-poster.jpg"
    >
      <source src="/hero.mp4" type="video/mp4" />
    </video>
  );
}
