import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { MutualInformationLesson } from "@/components/math/MutualInformationLesson";

export const metadata = {
  title: "Mutual Information — Confluence",
  description: "Mutual information, conditional entropies and decomposition identities for an editable joint distribution over two discrete variables, computed exactly.",
};

export default function MutualInformationPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><MutualInformationLesson /></main>
      <Footer />
    </div>
  );
}
