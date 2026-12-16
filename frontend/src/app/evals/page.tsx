import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { EvaluationStudio } from "@/components/evals/EvaluationStudio";

export const metadata = {
  title: "Evaluation Studio — Confluence",
  description: "Adapt saved Model Autopsy artifacts into versioned classification suites: coverage, macro metrics, per-case failures and regression gates over your local evidence.",
};

export default function EvalsPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><EvaluationStudio /></main>
      <Footer />
    </div>
  );
}
