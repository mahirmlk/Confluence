import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { MoEPaper } from "./MoEPaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "Switch Transformer (Mixture of Experts) — Interactive Paper — Confluence",
  description: "Read the Switch Transformer paper through exact router arithmetic: top-1 dispatch, capacity factor and the load-balancing loss — no experts executed here.",
};

export default function MoEPaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><MoEPaper /><PaperGuide slug="moe" /></main>
      <Footer />
    </div>
  );
}
