import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { SpanLesson } from "@/components/math/SpanLesson";

export const metadata = {
  title: "Span, Bases and Linear Independence — Confluence",
  description: "Two editable vectors span a parallelogram whose area is the determinant: combinations, Cramer's-rule coordinates and the dependent collapse, computed live.",
};

export default function SpanBasesPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><SpanLesson /></main>
      <Footer />
    </div>
  );
}
