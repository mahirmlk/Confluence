import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { RetrievalLab } from "@/components/retrieval/RetrievalLab";

export const metadata = {
  title: "Retrieval Lab — Confluence",
  description: "Inspect deterministic chunking, BM25 scores, source offsets, and retrieval metrics in a local retrieval experiment.",
};

export default function RetrievalLabPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><RetrievalLab /></main>
      <Footer />
    </div>
  );
}
