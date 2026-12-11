import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { DiscreteProbabilityLesson } from "@/components/math/DiscreteProbabilityLesson";

export const metadata = {
  title: "Discrete Probability — Confluence",
  description: "Exact binomial probabilities: PMF, CDF, upper tails, mean and variance for editable n, p and k, with no sampling involved.",
};

export default function DiscreteProbabilityPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><DiscreteProbabilityLesson /></main>
      <Footer />
    </div>
  );
}
