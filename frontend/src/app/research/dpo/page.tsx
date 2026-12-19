import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { DPOPaper } from "./DPOPaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "Direct Preference Optimization — Interactive Paper — Confluence",
  description: "Read the DPO paper through exact preference-pair arithmetic: implicit rewards from log-ratios, beta, loss and implied win probability — no policy trained here.",
};

export default function DPOPaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><DPOPaper /><PaperGuide slug="dpo" /></main>
      <Footer />
    </div>
  );
}
