import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { SvdLesson } from "@/components/math/SvdLesson";

export const metadata = {
  title: "SVD and Low-Rank Approximation — Confluence",
  description: "Decompose editable 2×2 matrices into singular values and vectors: ellipse images, rank-1 reconstruction error and condition number computed live.",
};

export default function SvdPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><SvdLesson /></main>
      <Footer />
    </div>
  );
}
