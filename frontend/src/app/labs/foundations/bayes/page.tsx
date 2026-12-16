import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { BayesLesson } from "@/components/math/BayesLesson";

export const metadata = {
  title: "Conditional Probability and Bayes — Confluence",
  description: "Prevalence, sensitivity and specificity turned into posteriors and expected frequency tables, computed live with the base-rate lesson front and centre.",
};

export default function BayesPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><BayesLesson /></main>
      <Footer />
    </div>
  );
}
