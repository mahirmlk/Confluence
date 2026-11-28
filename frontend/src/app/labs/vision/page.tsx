import type { Metadata } from "next";
import VisionLab from "./VisionLab";

export const metadata: Metadata = {
  title: "Computer Vision Lab | Confluence",
  description: "Inspect real convolution, pooling, threshold segmentation, and connected-component boxes on a bounded synthetic image.",
};

export default function VisionPage() {
  return <VisionLab />;
}
