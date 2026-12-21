import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { GanPaper } from "./GanPaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "Generative Adversarial Nets — Interactive Paper — Confluence",
  description: "Score real and generated samples with the GAN minimax value and split its two terms.",
};

export default function GanPaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><GanPaper /><PaperGuide slug="gan" /></main>
      <Footer />
    </div>
  );
}
