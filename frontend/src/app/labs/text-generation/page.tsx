import type { Metadata } from "next";
import { TextGenerationLab } from "./TextGenerationLab";

export const metadata: Metadata = {
  title: "Token Sampling Lesson | Confluence",
  description: "Inspect greedy and seeded next-token sampling from a transparent untrained teaching fixture.",
};

export default function TextGenerationPage() {
  return <TextGenerationLab />;
}
