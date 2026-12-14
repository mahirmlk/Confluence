import type { Metadata } from "next";
import { constructMetadata } from "@confluence/seo-core/config";

export const metadata: Metadata = constructMetadata({
  title: "Learn Logistic Regression",
  description: "Explore the logistic probability curve, decision thresholds, and a locally graded math challenge.",
  path: "/learn",
});

export default function LearnLayout({ children }: { children: React.ReactNode }) {
  return <>{children}</>;
}
