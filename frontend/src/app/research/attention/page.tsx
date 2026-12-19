import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { AttentionPaper } from "./AttentionPaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "Attention Is All You Need — Interactive Paper — Confluence",
  description: "Read the Transformer paper through a live causal-attention demo computed by Confluence's tiny teaching transformer.",
};

export default function AttentionPaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><AttentionPaper /><PaperGuide slug="attention" /></main>
      <Footer />
    </div>
  );
}
