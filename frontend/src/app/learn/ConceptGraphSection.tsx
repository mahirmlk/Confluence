"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import { LEARNING_PATHS } from "@confluence/learn-core/learning-paths";
import { deriveConceptGraph, layoutConceptGraph } from "@confluence/learn-core/concept-graph";

const KIND_COLORS: Record<string, string> = {
  lesson: "var(--data-green)",
  lab: "var(--data-blue)",
  paper: "var(--data-purple)",
  tool: "var(--data-amber)",
};

export function ConceptGraphSection() {
  const graph = useMemo(() => deriveConceptGraph(LEARNING_PATHS), []);
  const layout = useMemo(() => layoutConceptGraph(graph), [graph]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const selected = graph.nodes.find((node) => node.id === selectedId) ?? null;
  const prerequisitesOf = (nodeId: string) => graph.edges.filter((edge) => edge.to === nodeId).map((edge) => edge.from);
  const successorsOf = (nodeId: string) => graph.edges.filter((edge) => edge.from === nodeId).map((edge) => edge.to);
  const titleOf = (id: string) => graph.nodes.find((node) => node.id === id)?.title ?? id;
  const nodeRadius = (nodeId: string) => {
    const node = graph.nodes.find((entry) => entry.id === nodeId);
    return 13 + Math.max(0, (node?.pathIds.length ?? 1) - 1) * 4;
  };

  return (
    <section aria-labelledby="concept-graph-title" className="mt-12 space-y-4">
      <div>
        <p className="text-xs font-semibold uppercase tracking-[0.16em] text-muted-foreground">Concept graph · LEARN-01</p>
        <h2 id="concept-graph-title" className="mt-1 text-2xl font-semibold tracking-tight">How the paths connect</h2>
        <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
          Every guided-path step is a node; arrows follow each path&apos;s order (earlier → later). Destinations shared by several paths merge into one larger node — {graph.shared.length} of {graph.nodes.length} concepts are shared. Columns run left (first steps) to right (later steps). Select a node to see its prerequisites and next steps; the list below the diagram carries the same links for keyboard and screen-reader use.
        </p>
      </div>

      <figure className="rounded-xl border border-border bg-card p-4">
        <svg
          viewBox={`0 0 ${layout.width} ${layout.height}`}
          className="h-auto w-full"
          role="img"
          aria-labelledby="concept-graph-svg-title concept-graph-svg-description"
        >
          <title id="concept-graph-svg-title">Concept graph derived from the guided learning paths</title>
          <desc id="concept-graph-svg-description">
            {graph.nodes.length} concepts connected by {graph.edges.length} prerequisite arrows across {LEARNING_PATHS.length} guided paths. Shared concepts appear once and grow with each additional path that uses them.
          </desc>
          <defs>
            <marker id="concept-graph-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 0 L 10 5 L 0 10 z" fill="var(--muted-foreground)" />
            </marker>
          </defs>
          {graph.edges.map((edge) => {
            const from = layout.positions[edge.from];
            const to = layout.positions[edge.to];
            if (!from || !to) return null;
            const midX = (from.x + to.x) / 2;
            const highlighted = selectedId !== null && (edge.from === selectedId || edge.to === selectedId);
            return (
              <path
                key={`${edge.pathId}|${edge.from}->${edge.to}`}
                d={`M ${from.x} ${from.y} C ${midX} ${from.y}, ${midX} ${to.y}, ${to.x} ${to.y}`}
                fill="none"
                stroke={highlighted ? "var(--primary)" : "var(--border-strong)"}
                strokeWidth={highlighted ? 2.5 : 1.2}
                opacity={selectedId === null || highlighted ? 0.9 : 0.35}
                markerEnd="url(#concept-graph-arrow)"
              />
            );
          })}
          {graph.nodes.map((node) => {
            const position = layout.positions[node.id];
            const isSelected = selectedId === node.id;
            const radius = nodeRadius(node.id);
            return (
              <g key={node.id}>
                <a
                  href={node.href}
                  onClick={(event) => { event.preventDefault(); setSelectedId(isSelected ? null : node.id); }}
                  aria-label={`${node.title} (${node.kind}), used by ${node.pathIds.length} path${node.pathIds.length === 1 ? "" : "s"}`}
                >
                  <title>{`${node.title} — ${node.kind} · ${node.pathIds.join(", ")}`}</title>
                  <circle cx={position.x} cy={position.y} r={radius} fill={KIND_COLORS[node.kind] ?? "var(--data-blue)"} opacity={isSelected ? 1 : 0.82} stroke="var(--background)" strokeWidth="2" />
                  <text x={position.x} y={position.y + radius + 14} textAnchor="middle" fontSize="10" className="fill-foreground">
                    {node.title.length > 22 ? `${node.title.slice(0, 21)}…` : node.title}
                  </text>
                </a>
              </g>
            );
          })}
        </svg>
        <figcaption className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
          <span><span aria-hidden="true" className="mr-1.5 inline-block h-2 w-2 rounded-full bg-blue-500" />lab</span>
          <span><span aria-hidden="true" className="mr-1.5 inline-block h-2 w-2 rounded-full bg-green-500" />lesson</span>
          <span><span aria-hidden="true" className="mr-1.5 inline-block h-2 w-2 rounded-full bg-purple-500" />paper</span>
          <span><span aria-hidden="true" className="mr-1.5 inline-block h-2 w-2 rounded-full bg-amber-500" />tool</span>
          <span>Larger nodes are shared by more paths. Arrows point from prerequisite to next step.</span>
        </figcaption>
      </figure>

      {selected && (
        <div className="rounded-xl border border-border bg-card p-4" role="status">
          <h3 className="font-semibold">{selected.title}</h3>
          <p className="mt-1 text-sm text-muted-foreground">{selected.blurb}</p>
          <dl className="mt-3 grid gap-2 text-sm sm:grid-cols-3">
            <div><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Kind</dt><dd>{selected.kind}</dd></div>
            <div><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">In paths</dt><dd>{selected.pathIds.join(", ")}</dd></div>
            <div><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Open</dt><dd><Link href={selected.href} className="underline underline-offset-4 hover:text-foreground">Go to {selected.title}</Link></dd></div>
            <div><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Prerequisites</dt><dd>{prerequisitesOf(selected.id).length ? prerequisitesOf(selected.id).map(titleOf).join(", ") : "— (entry point)"}</dd></div>
            <div><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Next steps</dt><dd>{successorsOf(selected.id).length ? successorsOf(selected.id).map(titleOf).join(", ") : "— (path end)"}</dd></div>
          </dl>
        </div>
      )}

      <details className="rounded-xl border border-border bg-card p-4">
        <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">All concepts as a list (same graph, text form)</summary>
        <ul className="mt-3 space-y-1.5 text-sm">
          {graph.nodes.map((node) => (
            <li key={node.id}>
              <Link href={node.href} className="font-medium underline-offset-4 hover:underline">{node.title}</Link>
              <span className="text-muted-foreground"> · {node.kind} · in {node.pathIds.length} path{node.pathIds.length === 1 ? "" : "s"}</span>
              {prerequisitesOf(node.id).length > 0 && <span className="text-muted-foreground"> · after {prerequisitesOf(node.id).map(titleOf).join(", ")}</span>}
            </li>
          ))}
        </ul>
      </details>
    </section>
  );
}
