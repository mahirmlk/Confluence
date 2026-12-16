import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { MatricesLesson } from "@/components/math/MatricesLesson";

export const metadata = {
  title: "Matrices and Transformations — Confluence",
  description: "Transform the plane with editable 2×2 matrices: determinant, inverse, rank and eigenvalues computed live in a local worker.",
};

export default function MatricesPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><MatricesLesson /></main>
      <Footer />
    </div>
  );
}
