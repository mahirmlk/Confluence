import McpGuardrailsLab from "@/components/agents/McpGuardrailsLab";

export const metadata = { title: "MCP and Guardrails Lab | Confluence", description: "Explore a bounded local MCP-shaped demo server and inspect allow, deny, schema and approval decisions." };

export default function AgentGuardrailsPage() {
  return <McpGuardrailsLab />;
}
