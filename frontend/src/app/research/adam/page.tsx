import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { AdamPaper } from "./AdamPaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "Adam — Interactive Paper — Confluence",
  description: "Run Adam bias correction and adaptive steps for one parameter through a gradient sequence.",
};

export default function AdamPaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><AdamPaper /><PaperGuide slug="adam" /></main>
      <Footer />
    </div>
  );
}
