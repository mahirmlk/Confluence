import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { SamplingLesson } from "@/components/math/SamplingLesson";

export const metadata = {
  title: "Statistics and Sampling — Confluence",
  description: "Simulate 200 experiments to see the sampling distribution of the mean, σ/√n concentration and empirical confidence-interval coverage, checked against theory.",
};

export default function SamplingStatisticsPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><SamplingLesson /></main>
      <Footer />
    </div>
  );
}
