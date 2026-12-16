import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { ChainRuleLesson } from "@/components/math/ChainRuleLesson";

export const metadata = {
  title: "Chain Rule and Automatic Differentiation — Confluence",
  description: "Forward values, local derivatives and backward gradients on a one-neuron chain, verified against finite differences and previewed as a gradient step.",
};

export default function ChainRulePage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><ChainRuleLesson /></main>
      <Footer />
    </div>
  );
}
