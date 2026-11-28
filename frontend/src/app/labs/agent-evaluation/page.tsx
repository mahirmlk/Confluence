import { AgentEvaluationLab } from "@/components/agents/AgentEvaluationLab";

export const metadata = {
  title: "Agent Evaluation Lab | Confluence",
  description: "Evaluate a bounded local workflow against versioned synthetic cases and observed trace contracts.",
};

export default function AgentEvaluationPage() {
  return <AgentEvaluationLab />;
}
