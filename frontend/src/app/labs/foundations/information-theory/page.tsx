import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { InfoTheoryLesson } from "@/components/math/InfoTheoryLesson";

export const metadata = {
  title: "Information Theory — Confluence",
  description: "Entropy, cross-entropy and KL divergence for editable discrete distributions, computed live with honest infinite-support handling.",
};

export default function InfoTheoryPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><InfoTheoryLesson /></main>
      <Footer />
    </div>
  );
}
