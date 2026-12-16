import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { UserCorpusIngestion } from "@/components/retrieval/UserCorpusIngestion";

export const metadata = {
  title: "Your Documents — RAG Ingestion — Confluence",
  description: "Upload text or Markdown files entirely in your browser: chunk them locally, search with BM25, and delete documents with index invalidation.",
};

export default function RagIngestionPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><UserCorpusIngestion /></main>
      <Footer />
    </div>
  );
}
