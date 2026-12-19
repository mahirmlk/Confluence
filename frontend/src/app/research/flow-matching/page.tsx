import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { FlowMatchingPaper } from "./FlowMatchingPaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "Flow Matching — Interactive Paper — Confluence",
  description: "Read the Flow Matching paper through conditional OT particle paths: constant conditional velocity, exact midpoint integration, and diffusion/normalizing-flow distinctions.",
};

export default function FlowMatchingPaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><FlowMatchingPaper /><PaperGuide slug="flow-matching" /></main>
      <Footer />
    </div>
  );
}
