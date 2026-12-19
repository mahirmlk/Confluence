import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { DDPMPaper } from "./DDPMPaper";
import { PaperGuide } from "@/components/paper-trail/PaperGuide";

export const metadata = {
  title: "Denoising Diffusion Probabilistic Models — Interactive Paper — Confluence",
  description: "Read the DDPM paper through the forward noising process: linear beta schedule, alpha-bar decay, SNR and the closed-form reverse posterior — no learned sampler claimed.",
};

export default function DDPMPaperPage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><DDPMPaper /><PaperGuide slug="ddpm" /></main>
      <Footer />
    </div>
  );
}
