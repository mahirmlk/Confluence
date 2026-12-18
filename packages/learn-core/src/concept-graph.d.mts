export interface ConceptGraphNode {
  id: string;
  href: string;
  title: string;
  kind: string;
  blurb: string;
  depth: number;
  pathIds: string[];
  stepIds: string[];
}

export interface ConceptGraphEdge {
  from: string;
  to: string;
  pathId: string;
}

export interface ConceptGraph {
  nodes: ConceptGraphNode[];
  edges: ConceptGraphEdge[];
  shared: ConceptGraphNode[];
}

export interface ConceptGraphLayout {
  positions: Record<string, { x: number; y: number; layer: number; row: number }>;
  width: number;
  height: number;
  layers: number;
}

export declare function deriveConceptGraph(
  paths: readonly { id: string; steps: readonly { id: string; title: string; href: string; kind: string; blurb: string }[] }[],
): ConceptGraph;

export declare function layoutConceptGraph(
  graph: ConceptGraph,
  options?: { layerGap?: number; rowGap?: number; originX?: number; originY?: number },
): ConceptGraphLayout;
