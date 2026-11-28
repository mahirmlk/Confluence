import type { Metadata } from "next";
import GenerativeDiffusionLab from "./GenerativeDiffusionLab";

export const metadata: Metadata = {
  title: "Diffusion Lab | Confluence",
  description: "Explore forward noising and exact analytic reverse transitions in a small Gaussian-mixture diffusion experiment.",
};

export default function GenerativeLabPage() {
  return <GenerativeDiffusionLab />;
}
