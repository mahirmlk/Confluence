import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { DerivativesLesson } from "@/components/math/DerivativesLesson";

export const metadata = {
  title: "Derivatives and Calculus — Confluence",
  description: "Cubic derivatives inspected four ways: analytic slope, tangent line, secant approximation and finite-difference check, with classified critical points.",
};

export default function DerivativesPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><DerivativesLesson /></main>
      <Footer />
    </div>
  );
}
