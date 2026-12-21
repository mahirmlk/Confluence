import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { BatchNormPaper } from "./BatchNormPaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "Batch Normalization — Interactive Paper — Confluence",
  description: "Normalize one mini-batch exactly and see how gamma and beta rescale the result.",
};

export default function BatchNormPaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><BatchNormPaper /><PaperGuide slug="batch-norm" /></main>
      <Footer />
    </div>
  );
}
