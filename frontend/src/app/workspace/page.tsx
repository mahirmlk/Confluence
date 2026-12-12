import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { WorkspaceBrowser } from "@/components/workspace/WorkspaceBrowser";

export const metadata = {
  title: "Workspace — Confluence",
  description: "Browse projects, experiments, immutable runs with lineage, baselines, comparisons, drafts and exports from your local browser workspace.",
};

export default function WorkspacePage() {
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><WorkspaceBrowser /></main>
      <Footer />
    </div>
  );
}
