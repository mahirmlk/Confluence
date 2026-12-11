import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { ExperimentDetail } from "@/components/workspace/ExperimentDetail";

export const metadata = {
  title: "Experiment — Confluence Workspace",
  description: "Experiment detail over your local workspace: notes, tags, baseline, member runs, branched experiments and manifest export.",
};

export default async function ExperimentDetailPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  let experimentId = "";
  try {
    experimentId = decodeURIComponent(id);
  } catch {
    experimentId = "";
  }
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main"><ExperimentDetail experimentId={experimentId} /></main>
      <Footer />
    </div>
  );
}
