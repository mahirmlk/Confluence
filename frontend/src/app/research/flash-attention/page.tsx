import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { FlashAttentionPaper } from "./FlashAttentionPaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "FlashAttention — Interactive Paper — Confluence",
  description: "Read the FlashAttention paper through exact accounting: materialized N×N memory, tile working sets, HBM-access model and online softmax — no kernel benchmark claimed.",
};

export default function FlashAttentionPaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><FlashAttentionPaper /><PaperGuide slug="flash-attention" /></main>
      <Footer />
    </div>
  );
}
