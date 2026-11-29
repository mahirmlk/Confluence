import type { Metadata } from "next";
import { DatasetStudio } from "./studio";

export const metadata: Metadata = {
  title: "Dataset Studio | Confluence",
  description: "Inspect registered dataset provenance and profile bounded CSV files locally in your browser.",
};

export default function DatasetStudioPage() {
  return <DatasetStudio />;
}
