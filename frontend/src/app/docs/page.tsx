import type { Metadata } from "next";
import Link from "next/link";
import { Footer } from "@/components/layout/Footer";
import { Navbar } from "@/components/layout/Navbar";
import { LAB_MODULES } from "@/lib/compute/lab-registry.cjs";

export const metadata: Metadata = {
  title: "Documentation — Confluence",
  description: "Start-here guide to Confluence: local-first ML lab, labs catalog, workspace, evaluation studio, legacy API reference and repository architecture docs.",
};

const START_LINKS = [
  { href: "/app", title: "ML lab", text: "Run classification, regression, clustering and dimensionality reduction locally in your browser (Pyodide worker), with saved runs, experiments and Model Autopsy." },
  { href: "/labs", title: "Labs catalog", text: "All interactive labs grouped by category — foundations, neural, language, retrieval, agents, vision, reinforcement and generative — each with its evidence and limits stated." },
  { href: "/learn", title: "Learn foundations", text: "Guided lessons with prediction prompts and graded challenges, starting from the logistic/sigmoid lesson." },
  { href: "/datasets", title: "Dataset Studio", text: "Browse built-in datasets and bring your own CSV; column mapping and recommendations run locally." },
  { href: "/workspace", title: "Workspace", text: "Projects, experiments, immutable runs with lineage, baselines, comparisons, drafts and JSON exports from your local browser store." },
  { href: "/evals", title: "Evaluation Studio", text: "Adapt saved Autopsy artifacts into versioned suites: coverage, macro metrics, failing cases and regression gates." },
  { href: "/research/attention", title: "Attention paper page", text: "Interactive walkthrough of the Attention paper linked to the transformer microscope lab." },
  { href: "/research/resnet", title: "ResNet paper page", text: "Interactive walkthrough of Deep Residual Learning: degradation, identity shortcuts, and residual gradient flow vs depth." },
  { href: "/research/lora", title: "LoRA paper page", text: "Interactive walkthrough of LoRA: frozen weights, rank-r updates, 2dr-vs-d² parameter budgets, scaling and merging." },
  { href: "/research/flash-attention", title: "FlashAttention paper page", text: "IO-aware exact attention: tiling, online softmax, and N² memory accounting vs sequence length." },
  { href: "/research/ddpm", title: "DDPM paper page", text: "Diffusion forward process: β schedule, ᾱ_t/SNR decay and the closed-form reverse posterior mean." },
  { href: "/research/dpo", title: "DPO paper page", text: "Preference optimization without a reward model: implicit rewards from policy/reference log-ratios, β, loss and win probability." },
  { href: "/research/moe", title: "Mixture of Experts paper page", text: "Switch routing: top-1 dispatch, capacity factor and the load-balancing loss E·ΣfᵢPᵢ." },
  { href: "/research/flow-matching", title: "Flow Matching paper page", text: "Conditional OT paths and velocity fields, distinguished from diffusion SDEs and normalizing flows." },
  { href: "/labs/copilot", title: "Grounded Copilot", text: "Provider-off deterministic explainer over your local workspace context; no hosted model is contacted." },
  { href: "/labs/retrieval/ingestion", title: "Your documents", text: "Ingest local documents for retrieval with an explicit deletion lifecycle; hybrid BM25 + hashing-dense search runs in-browser." },
  { href: "/resources", title: "Resources & roadmap", text: "Roadmap topics with readings, videos and links into matching Confluence labs and algorithms." },
] as const;

const API_ENDPOINTS = [
  ["POST", "/api/classification/predict", "Classification predictions"],
  ["POST", "/api/classification/metrics", "Classification metrics"],
  ["POST", "/api/classification/cross-validation", "Cross-validation scores"],
  ["POST", "/api/classification/coefficients", "Model coefficients"],
  ["POST", "/api/classification/learning-curve", "Learning curve"],
  ["POST", "/api/classification/sensitivity", "Sensitivity validation"],
  ["POST", "/api/classification/decision-path", "Decision paths"],
  ["GET", "/api/classification/datasets", "Classification datasets"],
  ["POST", "/api/evaluation/autopsy", "Held-out Model Autopsy evaluation"],
  ["POST", "/api/regression/predict", "Regression predictions"],
  ["POST", "/api/regression/metrics", "Regression metrics"],
  ["POST", "/api/regression/learning-curve", "Regression learning curve"],
  ["POST", "/api/regression/cross-validation", "Regression cross-validation"],
  ["GET", "/api/regression/datasets", "Regression datasets"],
  ["POST", "/api/clustering/predict", "Clustering assignments"],
  ["POST", "/api/clustering/elbow", "Elbow method scan"],
  ["GET", "/api/clustering/datasets", "Clustering datasets"],
  ["POST", "/api/dim-reduction/reduce", "Dimensionality reduction"],
  ["GET", "/api/dim-reduction/algorithms", "Reduction algorithms"],
  ["POST", "/api/datasets/upload", "CSV upload"],
  ["POST", "/api/datasets/map-columns", "Column mapping"],
  ["POST", "/api/datasets/custom", "Custom points"],
  ["POST", "/api/datasets/recommend", "Algorithm recommendations"],
] as const;

const REPO_DOCS = [
  ["docs/ARCHITECTURE.md", "System architecture, migration status and service boundaries"],
  ["docs/GUIDE.md", "User guide: exploring algorithms, datasets, tuning and metrics"],
  ["docs/API.md", "Legacy FastAPI endpoint reference (migration bridge)"],
  ["docs/deployment.md", "Deployment notes"],
  ["docs/ml-theory.md", "ML theory notes"],
  ["docs/update/IMPLEMENTATION_STATUS.md", "Live implementation ledger for the UPDATE.md program"],
  ["docs/update/REMAINING_WORK_AUDIT.md", "Per-requirement evidence and remaining-work audit"],
  ["CONTRIBUTING.md", "Contribution guide"],
  ["SECURITY.md", "Security policy and reporting"],
] as const;

export default function DocsPage() {
  const categories = [...new Set(LAB_MODULES.map((lab: { category: string }) => lab.category))];
  return (
    <div className="min-h-screen bg-background text-foreground">
      <Navbar />
      <main id="main" className="mx-auto w-full max-w-6xl px-5 pb-20 pt-24 sm:px-8">
        <header className="max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-muted-foreground">Confluence · Documentation</p>
          <h1 className="mt-3 font-display text-4xl font-semibold tracking-tight sm:text-5xl">How Confluence works, and where to start</h1>
          <p className="mt-4 max-w-2xl text-base leading-7 text-muted-foreground">
            Confluence is local-first: labs run in your browser (Web Workers, Pyodide, TensorFlow.js), your workspace lives in IndexedDB on this device, and saved runs export as portable JSON artifacts. This page indexes the in-app surfaces and the repository documentation; it does not claim a hosted model, a synced account, or browser-verified evidence beyond what each lab states.
          </p>
        </header>

        <section className="mt-10" aria-labelledby="docs-start">
          <h2 id="docs-start" className="font-display text-xl font-semibold">Start here</h2>
          <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {START_LINKS.map((link) => (
              <article key={link.href} className="rounded-xl border border-border bg-card p-5">
                <h3 className="font-display text-base font-semibold"><Link href={link.href} className="underline-offset-4 hover:underline">{link.title}</Link></h3>
                <p className="mt-2 text-sm leading-6 text-muted-foreground">{link.text}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="mt-12" aria-labelledby="docs-labs">
          <h2 id="docs-labs" className="font-display text-xl font-semibold">Labs index ({LAB_MODULES.length} entries)</h2>
          <p className="mt-2 text-sm text-muted-foreground">Generated from the same registry as the <Link href="/labs" className="underline underline-offset-4">labs catalog</Link>, so this list cannot drift from the shipped routes.</p>
          <div className="mt-4 space-y-6">
            {categories.map((category: string) => (
              <div key={category}>
                <h3 className="text-sm font-semibold uppercase tracking-wide text-muted-foreground">{category}</h3>
                <ul className="mt-2 flex flex-wrap gap-2">
                  {LAB_MODULES.filter((lab: { category: string }) => lab.category === category).map((lab: { id: string; href: string; title: string }) => (
                    <li key={lab.id}>
                      <Link href={lab.href} className="inline-block rounded-full border border-border bg-background px-3 py-1 text-sm hover:bg-secondary">{lab.title}</Link>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </section>

        <section className="mt-12" aria-labelledby="docs-concepts">
          <h2 id="docs-concepts" className="font-display text-xl font-semibold">Core concepts</h2>
          <dl className="mt-4 grid gap-4 md:grid-cols-2">
            <div className="rounded-xl border border-border bg-card p-5">
              <dt className="font-semibold">Local-first compute</dt>
              <dd className="mt-2 text-sm leading-6 text-muted-foreground">Classical ML runs in a Pyodide worker; neural labs run TensorFlow.js in dedicated workers. Inputs and runs stay in this browser unless you export them. The FastAPI backend is a legacy migration bridge (see API reference below), not the default path for labs.</dd>
            </div>
            <div className="rounded-xl border border-border bg-card p-5">
              <dt className="font-semibold">Guest workspace</dt>
              <dd className="mt-2 text-sm leading-6 text-muted-foreground">Projects, experiments, immutable run snapshots with lineage, baselines, annotations and drafts are stored locally (IndexedDB). Browse them at <Link href="/workspace" className="underline underline-offset-4">/workspace</Link>; experiment metadata (notes, tags, baseline) is mutable, run snapshots are not.</dd>
            </div>
            <div className="rounded-xl border border-border bg-card p-5">
              <dt className="font-semibold">Portable run artifacts</dt>
              <dd className="mt-2 text-sm leading-6 text-muted-foreground">Saved runs export as versioned JSON envelopes carrying config, provenance and payload, so evidence can be reviewed or replayed without a server. Lab artifacts saved at /app feed the Evaluation Studio at /evals.</dd>
            </div>
            <div className="rounded-xl border border-border bg-card p-5">
              <dt className="font-semibold">Honest evidence</dt>
              <dd className="mt-2 text-sm leading-6 text-muted-foreground">Unavailable metrics stay unavailable (with a reason) instead of becoming zero; incompatible comparisons are reported, not silently computed; unavailable coverage fails gates as insufficient-data. Each lab states its limits in-page.</dd>
            </div>
          </dl>
        </section>

        <section className="mt-12" aria-labelledby="docs-api">
          <h2 id="docs-api" className="font-display text-xl font-semibold">API reference (legacy FastAPI bridge)</h2>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
            The endpoints below are the legacy FastAPI surface documented in <code className="rounded bg-secondary px-1 py-0.5 font-mono text-xs">docs/API.md</code>. No authentication is required by that API (local/trusted deployments only; put a production deployment behind an authenticated reverse proxy). Errors return <code className="rounded bg-secondary px-1 py-0.5 font-mono text-xs">{"{ error, code }"}</code>. FastAPI retirement is gated on the P1 consolidation review and has not happened; browser-first labs do not depend on this API.
          </p>
          <div className="mt-4 overflow-x-auto rounded-lg border border-border">
            <table className="w-full min-w-[620px] text-left text-sm">
              <caption className="sr-only">Legacy FastAPI endpoints from docs/API.md</caption>
              <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Method</th><th className="px-3 py-2">Path</th><th className="px-3 py-2">Purpose</th></tr></thead>
              <tbody className="divide-y divide-border">
                {API_ENDPOINTS.map(([method, path, purpose]) => (
                  <tr key={`${method} ${path}`}>
                    <td className="px-3 py-2 font-mono">{method}</td>
                    <td className="px-3 py-2 font-mono">{path}</td>
                    <td className="px-3 py-2">{purpose}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="mt-12" aria-labelledby="docs-repo">
          <h2 id="docs-repo" className="font-display text-xl font-semibold">Repository documentation</h2>
          <p className="mt-2 text-sm text-muted-foreground">These files live in the repository next to the code (paths shown verbatim; open them from the project tree):</p>
          <ul className="mt-4 space-y-2">
            {REPO_DOCS.map(([path, description]) => (
              <li key={path} className="flex flex-wrap items-baseline gap-2 rounded-lg border border-border bg-background p-3 text-sm">
                <code className="font-mono text-xs">{path}</code>
                <span className="text-muted-foreground">— {description}</span>
              </li>
            ))}
          </ul>
        </section>
      </main>
      <Footer />
    </div>
  );
}
