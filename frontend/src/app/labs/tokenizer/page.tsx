import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { TokenizerLab } from "@/components/llm/TokenizerLab";

export const metadata = {
  title: "Tokenizer & Position Lab — Confluence",
  description: "Inspect deterministic byte-level BPE, source spans, corpus context vectors, and positional encoding calculations locally.",
};

export default function TokenizerLabPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><TokenizerLab /></main>
      <Footer />
    </div>
  );
}
