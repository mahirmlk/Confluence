import type { Metadata } from "next";
import { TransformerMicroscope } from "./TransformerMicroscope";

export const metadata: Metadata = {
  title: "Transformer Microscope | Confluence",
  description: "Inspect a real bounded causal-attention forward pass using a transparent deterministic teaching model.",
};

export default function TransformerPage() {
  return <TransformerMicroscope />;
}
