/**
 * Concept graph (LEARN-01) derived from the guided learning paths: steps
 * that share a destination merge into one node, and consecutive steps in a
 * path become directed prerequisite edges. Pure derivation over the shipped
 * path definitions — no content is invented here.
 */

export function deriveConceptGraph(paths) {
  if (!Array.isArray(paths)) throw new TypeError("paths must be an array.");
  const nodesById = new Map();
  const edges = [];
  const edgeKeys = new Set();

  for (const path of paths) {
    if (!path || typeof path !== "object" || !Array.isArray(path.steps)) {
      throw new TypeError("Each learning path must be an object with a steps array.");
    }
    path.steps.forEach((step, index) => {
      const existing = nodesById.get(step.href);
      if (!existing) {
        nodesById.set(step.href, {
          id: step.href,
          href: step.href,
          title: step.title,
          kind: step.kind,
          blurb: step.blurb,
          depth: index,
          pathIds: [path.id],
          stepIds: [step.id],
        });
      } else {
        existing.depth = Math.min(existing.depth, index);
        if (!existing.pathIds.includes(path.id)) existing.pathIds.push(path.id);
        existing.stepIds.push(step.id);
      }
      if (index > 0) {
        const from = path.steps[index - 1].href;
        if (from !== step.href) {
          const key = `${path.id}|${from}->${step.href}`;
          if (!edgeKeys.has(key)) {
            edgeKeys.add(key);
            edges.push({ from, to: step.href, pathId: path.id });
          }
        }
      }
    });
  }

  const nodes = [...nodesById.values()].sort((a, b) => a.href.localeCompare(b.href));
  return {
    nodes,
    edges,
    shared: nodes.filter((node) => node.pathIds.length > 1),
  };
}

/**
 * Deterministic layered layout: x by earliest step depth across paths,
 * y by order within the layer. Returns absolute SVG coordinates.
 */
export function layoutConceptGraph(graph, options = {}) {
  const layerGap = options.layerGap ?? 150;
  const rowGap = options.rowGap ?? 64;
  const originX = options.originX ?? 70;
  const originY = options.originY ?? 44;
  const byLayer = new Map();
  for (const node of graph.nodes) {
    const layer = node.depth;
    if (!byLayer.has(layer)) byLayer.set(layer, []);
    byLayer.get(layer).push(node);
  }
  const positions = {};
  let maxRows = 0;
  for (const [layer, layerNodes] of [...byLayer.entries()].sort((a, b) => a[0] - b[0])) {
    const sorted = [...layerNodes].sort((a, b) => a.title.localeCompare(b.title));
    maxRows = Math.max(maxRows, sorted.length);
    sorted.forEach((node, row) => {
      positions[node.id] = {
        x: originX + layer * layerGap,
        y: originY + row * rowGap,
        layer,
        row,
      };
    });
  }
  const layers = byLayer.size;
  return {
    positions,
    width: originX * 2 + Math.max(0, layers - 1) * layerGap,
    height: originY * 2 + Math.max(0, maxRows - 1) * rowGap,
    layers,
  };
}
