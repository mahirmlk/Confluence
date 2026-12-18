import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { DiscreteProbabilityLesson } from "@/components/math/DiscreteProbabilityLesson";
import { DiscretePoissonSection } from "@/components/math/DiscretePoissonSection";

export const metadata = {
  title: "Discrete Probability — Confluence",
  description: "Exact binomial and Poisson probabilities: PMF, CDF, upper tails, mean and variance for editable n, p, k and lambda, with no sampling involved.",
};

export default function DiscreteProbabilityPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><DiscreteProbabilityLesson /><DiscretePoissonSection /></main>
      <Footer />
    </div>
  );
}
