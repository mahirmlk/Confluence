# P4 agent reliability evaluation slice

## Scope

This branch adds `/labs/agent-evaluation`, a fixed, local evaluation of the actual deterministic workflow implemented by the P4 trace slice. It is a partial AGENT-04/EVAL-01 vertical slice, not a general agent benchmark.

The versioned suite `agent-workflow-fixed-v1` contains four authored queries over the same three synthetic local records:

| Case | Expected result |
| --- | --- |
| `trace-observations` | Exact evidence ID `local-01` |
| `permission-boundary` | Exact evidence ID `local-02` |
| `bounded-execution` | Exact evidence ID `local-03` |
| `no-catalog-match` | No evidence (`null`) |

Each case runs `runAgentWorkflow` through the dedicated worker. The suite captures the actual observed evidence ID, tool-call IDs, trace names/statuses, step count, parent-derived trace depth, and one local duration. No model, remote provider, network, token budget, or cost is involved.

## Metric definitions

- **Coverage:** cases that produced scoreable workflow results divided by all four fixed cases. Skips and failures without a result reduce coverage and remain individually visible.
- **Task exact-match rate:** scoreable cases whose workflow succeeded and whose evidence ID exactly matched the authored expected ID. The negative case passes only when no evidence is returned.
- **Trace conformance:** scoreable cases whose observed four span names, schema versions, and successful span statuses match the suite contract.
- **Tool selection:** scoreable cases whose observed tool-call ID sequence matches the one allowlisted local lookup call.
- **Steps/depth:** observed span count and maximum parent-linked depth for each case; these are execution structure, not a quality score.
- **Duration:** one measured local duration per case and run. It is shown for transparency and is explicitly not a repeatable benchmark or cross-device comparison.

Missing scores are not converted to zero. Metrics are null when no case produced a scoreable result; skipped, failed, and cancelled outcomes are separately visible.

## Local regression gate

`evaluateAgentRegressionGate` compares a baseline and candidate from the same suite version. A caller supplies a minimum coverage required on both runs and one to six unique metric rules. Each rule names whether higher or lower is better and the largest allowed regression in the metric's own units. The result includes both coverages, suite compatibility, each raw delta and direction-adjusted regression, allowance, and metric status. Overall status is `pass`, `fail`, `insufficient-data`, or `incompatible-suite`. A missing/non-finite score or coverage below the configured floor is insufficient data; it is never treated as zero or as a pass. The function returns a JSON-serializable result for a future report/CI adapter, but this slice does not persist rules, export a report, or set a process exit status.

## Limits and next work

The suite does not yet inject timeouts, malformed/missing tools, inconsistent data, rate limits, or retries. It does not test authorization denials, side effects, fallback, multi-agent overhead, model token usage, or hosted cost. Regression rules are caller-provided and are not persisted or wired into an export/CI command. The suite does not claim broad task quality from four authored examples. Those cases need explicit expected outcomes, bounded fault injection, and broader regression evidence before AGENT-04 can be considered complete.

## Validation

From `frontend/`:

```text
node --experimental-strip-types --test src/lib/agents/evaluation.test.mjs src/lib/agents/workflow.test.mjs
exit 0 — 18 passed, 0 failed (Node v24)
```

The tests run the fixed suite against the actual workflow, check the negative case, verify exact-match failure behavior, preserve skipped coverage, enforce the suite-time cap, and cover regression pass/fail/insufficient/incompatible outcomes and input validation. The focused tests emit Node's existing typeless-package warning while stripping TypeScript. Frontend-wide typecheck/build and browser rendering were not run because this isolated worktree has no installed dependencies.
