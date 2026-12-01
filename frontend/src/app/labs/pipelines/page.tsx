import type { Metadata } from "next";
import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import PipelineLab from "./PipelineLab";

export const metadata: Metadata = {
  title: "Pipeline Engineering Lab | Confluence",
  description: "Build a measured scikit-learn preprocessing pipeline and inspect how fitting transformations before a split leaks holdout information.",
};

export default function PipelineLabPage() {
  return <div className="min-h-screen bg-background text-foreground"><Navbar /><main id="main"><PipelineLab /></main><Footer /></div>;
}
