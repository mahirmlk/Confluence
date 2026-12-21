import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { ClipPaper } from "./ClipPaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "CLIP — Interactive Paper — Confluence",
  description: "Score matched and mismatched captions with temperature-scaled cosine similarity.",
};

export default function ClipPaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><ClipPaper /><PaperGuide slug="clip" /></main>
      <Footer />
    </div>
  );
}
