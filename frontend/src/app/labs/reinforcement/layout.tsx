import type { Metadata } from "next";
import { constructMetadata } from "@confluence/seo-core/config";

export const metadata: Metadata = constructMetadata({
  title: "Reinforcement Learning Lab",
  description: "Explore a seeded gridworld MDP, Bellman planning, Q-learning and SARSA with bounded local experiments.",
  path: "/labs/reinforcement",
});

export default function ReinforcementLayout({ children }: { children: React.ReactNode }) {
  return children;
}
