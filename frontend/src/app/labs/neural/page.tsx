import type { Metadata } from "next";
import { NeuralLab } from "./NeuralLab";

export const metadata: Metadata = {
  title: "Neural network lab | Confluence",
  description: "Train and inspect a small neural network locally in your browser.",
};

export default function NeuralLabPage() {
  return <NeuralLab />;
}
