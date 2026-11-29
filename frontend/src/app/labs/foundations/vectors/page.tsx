import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { VectorsLesson } from "@/components/math/VectorsLesson";

export const metadata = {
  title: "Vectors and Similarity — Confluence",
  description: "Explore dot products, cosine similarity, distance and vector projection with computed 2D examples.",
};

export default function VectorsPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><VectorsLesson /></main>
      <Footer />
    </div>
  );
}
