import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { VitPaper } from "./VitPaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "Vision Transformer — Interactive Paper — Confluence",
  description: "Count patch tokens and sequence length for an image size and patch size.",
};

export default function VitPaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><VitPaper /><PaperGuide slug="vit" /></main>
      <Footer />
    </div>
  );
}
