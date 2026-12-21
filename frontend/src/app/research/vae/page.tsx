import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { VaePaper } from "./VaePaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "Auto-Encoding Variational Bayes — Interactive Paper — Confluence",
  description: "Split the variational bound into reconstruction and the closed-form KL charge.",
};

export default function VaePaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><VaePaper /><PaperGuide slug="vae" /></main>
      <Footer />
    </div>
  );
}
