import React from "react";
import { Navbar } from "@/components/layout/Navbar";
import { Footer } from "@/components/layout/Footer";
import { Hero } from "@/components/landing/Hero";
import { LabsFolders } from "@/components/landing/LabsFolders";
import { HomepageChapters } from "@/components/landing/HomepageChapters";

export default function LandingPage() {
  return (
    <div className="landing-tint min-h-screen overflow-x-clip text-foreground">
      <Navbar />
      <main id="main">
        <Hero />
        <LabsFolders />
        <HomepageChapters />
      </main>
      <Footer />
    </div>
  );
}
