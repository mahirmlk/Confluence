import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { OptimizationLesson } from "@/components/math/OptimizationLesson";

export const metadata = {
  title: "Optimization Contours — Confluence",
  description: "Race gradient descent, momentum and Adam on ill-conditioned quadratic contours: trajectories, stability limits and conditioning computed live.",
};

export default function OptimizationPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><OptimizationLesson /></main>
      <Footer />
    </div>
  );
}
