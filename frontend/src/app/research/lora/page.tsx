import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { LoRAPaper } from "./LoRAPaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "LoRA: Low-Rank Adaptation — Interactive Paper — Confluence",
  description: "Read the LoRA paper through exact computations: frozen weights, rank-r updates B·A, parameter budgets 2dr vs d², scaling and merging — no pretrained model claimed.",
};

export default function LoRAPaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><LoRAPaper /><PaperGuide slug="lora" /></main>
      <Footer />
    </div>
  );
}
