import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { MultivariableLesson } from "@/components/math/MultivariableLesson";

export const metadata = {
  title: "Multivariable Calculus — Confluence",
  description: "Partial derivatives, gradient, Hessian classification, stationary points and directional derivatives on a two-variable quadratic, computed live.",
};

export default function MultivariableCalculusPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><MultivariableLesson /></main>
      <Footer />
    </div>
  );
}
