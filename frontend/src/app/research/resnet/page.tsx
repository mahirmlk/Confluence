import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { ResNetPaper } from "./ResNetPaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "Deep Residual Learning (ResNet) — Interactive Paper — Confluence",
  description: "Read the ResNet paper through a live residual-gradient computation: degradation, identity shortcuts, and why (1+a)^L survives depth while a^L vanishes.",
};

export default function ResNetPaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><ResNetPaper /><PaperGuide slug="resnet" /></main>
      <Footer />
    </div>
  );
}
