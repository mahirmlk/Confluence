import type { NextConfig } from "next";
import path from "node:path";
import { fileURLToPath } from "node:url";

const apiBase = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const wsBase = apiBase.replace(/^http/, "ws");
// This app is one workspace in the monorepo. Turbopack and output tracing
// must include the repository packages used by the shared module registry.
const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const cspHeader = `
  default-src 'self';
  script-src 'self' 'unsafe-inline' 'unsafe-eval' https://www.googletagmanager.com https://www.google-analytics.com https://ssl.google-analytics.com;
  style-src 'self' 'unsafe-inline';
  img-src 'self' blob: data: https://*.googleusercontent.com;
  font-src 'self' https://fonts.gstatic.com;
  object-src 'none';
  base-uri 'self';
  form-action 'self';
  frame-ancestors 'none';
  worker-src 'self';
  connect-src 'self' https://www.google-analytics.com https://analytics.google.com https://stats.g.doubleclick.net ${apiBase} ${wsBase};
  upgrade-insecure-requests;
`
  .replace(/\n/g, "")
  .trim();

const workerCspHeader = `
  default-src 'none';
  script-src 'self' https://cdn.jsdelivr.net 'wasm-unsafe-eval';
  connect-src 'self' https://cdn.jsdelivr.net https://huggingface.co https://cdn-lfs.huggingface.co;
  object-src 'none';
  base-uri 'none';
  form-action 'none';
`
  .replace(/\n/g, "")
  .trim();

const nextConfig: NextConfig = {
  output: "standalone",
  outputFileTracingRoot: projectRoot,
  // pnpm Phase 2 (leaf batch): app + worker bundles import these
  // workspace packages directly from their TypeScript/ESM sources.
  transpilePackages: ["@confluence/math-core", "@confluence/retrieval-core", "@confluence/forecast-core", "@confluence/transformer-core", "@confluence/vision-core", "@confluence/generative-core", "@confluence/llm-core", "@confluence/education-core", "@confluence/learn-core", "@confluence/schemas", "@confluence/agent-core", "@confluence/embeddings-core", "@confluence/evaluation-core", "@confluence/datasets-core", "@confluence/rl-core", "@confluence/preferences-core", "@confluence/privacy-core", "@confluence/research-core", "@confluence/seo-core", "@confluence/taxonomy-core", "@confluence/tools-core", "@confluence/storage-core", "@confluence/ui-core", "@confluence/visualization", "@confluence/app-core", "@confluence/api-core", "@confluence/compute-core", "@confluence/module-registry"],
  turbopack: { root: projectRoot },
  headers: async () => [
    {
      source: "/(.*)",
      headers: [
        { key: "X-Frame-Options", value: "DENY" },
        { key: "X-Content-Type-Options", value: "nosniff" },
        { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
        { key: "X-XSS-Protection", value: "1; mode=block" },
        {
          key: "Permissions-Policy",
          value:
            "camera=(), microphone=(), geolocation=(), interest-cohort=()",
        },
        {
          key: "Strict-Transport-Security",
          value: "max-age=63072000; includeSubDomains; preload",
        },
        {
          key: "Link",
          value: '</llms.txt>; rel="describedby"; type="text/markdown"',
        },
      ],
    },
    {
      source: "/((?!workers/).*)",
      headers: [
        { key: "Content-Security-Policy", value: cspHeader },
      ],
    },
    {
      source: "/workers/:path*",
      headers: [
        { key: "Content-Security-Policy", value: workerCspHeader },
      ],
    },
    {
      source: "/.well-known/security.txt",
      headers: [
        { key: "Cache-Control", value: "public, max-age=86400" },
      ],
    },
  ],
};

export default nextConfig;
