import { AgentWorkflowLab } from "@/components/agents/AgentWorkflowLab";

export const metadata = { title: "Agent Workflow Lab | Confluence", description: "Inspect a bounded deterministic local agent workflow and replay its recorded trace." };

export default function AgentsLabPage() {
  return <AgentWorkflowLab />;
}
