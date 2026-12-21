import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { PpoPaper } from "./PpoPaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "Proximal Policy Optimization — Interactive Paper — Confluence",
  description: "Evaluate the PPO clipped surrogate and find where the clip binds for chosen ratios.",
};

export default function PpoPaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><PpoPaper /><PaperGuide slug="ppo" /></main>
      <Footer />
    </div>
  );
}
