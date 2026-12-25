<div align="center">

<img src="docs/images/readme/hero.png" alt="Confluence logo and hands-on machine learning lab" width="100%" />

# Confluence

**Explore machine learning through interactive labs, local experiments, and research reading files.**

[Open Confluence](https://confluence.website) · [Lab Bench](https://confluence.website/labs) · [Paper Trail](https://confluence.website/paper-trail) · [Workspace](https://confluence.website/workspace)

![Next.js](https://img.shields.io/badge/Next.js-15-black?logo=next.js)
![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?logo=typescript)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

## Overview

Confluence is a browser-based learning environment for exploring how models behave. Change inputs, inspect calculations and compare results in guided labs. Save experiments locally and revisit their settings and evidence in the workspace.

## Inside Confluence

<a href="https://github.com/mahirmlk/Confluence/raw/refs/heads/main/docs/media/confluence-launch.mp4">
  <img src="docs/media/confluence-launch.webp" alt="Confluence launch video showing a changing decision boundary in the Lab Bench and an attention demo in Paper Trail" width="100%" />
</a>

[Download the 15-second launch video](https://github.com/mahirmlk/Confluence/raw/refs/heads/main/docs/media/confluence-launch.mp4) · MP4 · 1080p · Silent

<details>
<summary>View the homepage screenshot</summary>

<img src="docs/images/readme/homepage.png" alt="Confluence homepage with links to the ML lab and the lab collection" width="100%" />

</details>

## Features

| Experience | What you can do |
| --- | --- |
| [Lab Bench](https://confluence.website/labs) | Browse 30 guided labs by topic, search for a concept, adjust controls and check your understanding. |
| [ML workspace](https://confluence.website/app) | Explore model behavior and decision boundaries in an interactive workbench. |
| [Paper Trail](https://confluence.website/paper-trail) | Browse 16 research reading files with equations, live teaching calculations and links to the papers. |
| [Workspace](https://confluence.website/workspace) | Organize local runs into projects, inspect lineage, compare baselines and export saved snapshots. |
| [Learning](https://confluence.website/learn) | Follow learning paths and practice concepts through lessons and challenges. |
| Private sync | Optionally sign in and sync saved run snapshots when the cloud API is configured. |

Labs cover foundations, classical ML, neural networks, generative AI, language models, vision, forecasting, reinforcement learning and agent systems. Individual labs describe their supported computation and limits. Research demonstrations use teaching calculations and may use fixed weights.

### The Lab Bench

<img src="docs/images/readme/lab-bench.png" alt="Lab Bench showing topic filters, search and a decision-boundary illustration" width="100%" />

### Paper Trail

<img src="docs/images/readme/paper-trail.png" alt="Paper Trail showing the paper index and the scaled attention reading file" width="100%" />

## Learning flow

<img src="docs/diagrams/learning-flow.svg" alt="Choose a lab, adjust controls, inspect results and read the paper" width="100%" />

A typical investigation starts with a question. Change one control, inspect the result against a baseline, then follow the related research when available.

[Edit the learning flow in Excalidraw](docs/diagrams/learning-flow.excalidraw)

## Architecture

<img src="docs/diagrams/platform.svg" alt="Next.js interface connects to browser workers, local saved runs and optional cloud sync" width="100%" />

The Next.js interface runs supported scientific computations in browser workers. Guest workspace data stays in the browser. Optional private sync uses the Cloudflare Worker API with D1 metadata and private R2 snapshots. Cloud sync is opt-in and does not recompute local results.

[Edit the platform diagram in Excalidraw](docs/diagrams/platform.excalidraw) · [Cloud API documentation](api/README.md)

## Getting started

### Prerequisites

- Node.js 20 or later
- pnpm 11.9.0, as specified in `package.json`

### Run locally

```bash
git clone <repo-url>
cd Confluence
pnpm install
pnpm --dir frontend dev
```

Open [http://localhost:3000](http://localhost:3000). The guest experience works without an account or cloud API configuration.

### Optional cloud API

See [api/README.md](api/README.md) for local Worker setup, D1 migrations, OAuth configuration and sync boundaries. Keep credentials in ignored local environment files.

### Checks

```bash
pnpm --dir frontend typecheck
pnpm --dir frontend lint
pnpm --dir frontend test:lab-bench
pnpm --dir frontend test:paper-trail-curriculum
```

## Project structure

| Path | Purpose |
| --- | --- |
| `frontend/` | Next.js application, labs, visualizations and workspace |
| `packages/` | Shared computation, schemas, learning content and UI modules |
| `api/` | Optional Cloudflare Worker API for identity and private sync |
| `backend/` | Legacy FastAPI and Redis services retained during migration |
| `docs/` | Documentation, screenshots and editable diagrams |
| `scripts/` | Repository utilities |

## Documentation

- [Legacy algorithm and dataset catalog](docs/legacy-catalog.md)
- [Lab content audit](LAB_CONTENT_REPORT.md)
- [Paper Trail content audit](PAPER_TRAIL_CONTENT_REPORT.md)
- [Contributing](CONTRIBUTING.md)
- [Security](SECURITY.md)

## License

Distributed under the [MIT License](LICENSE).
