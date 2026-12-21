import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { BertPaper } from "./BertPaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "BERT — Interactive Paper — Confluence",
  description: "Count masked targets at a chosen rate and average their prediction losses.",
};

export default function BertPaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><BertPaper /><PaperGuide slug="bert" /></main>
      <Footer />
    </div>
  );
}
