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

## Limits and next work

The suite does not yet inject timeouts, malformed/missing tools, inconsistent data, rate limits, or retries. It does not test authorization denials, side effects, fallback, multi-agent overhead, model token usage, or hosted cost. It does not claim broad task quality from four authored examples. Those cases need explicit expected outcomes, bounded fault injection, and regression evidence before AGENT-04 can be considered complete.

## Validation

From `frontend/`:

```text
node --experimental-strip-types --test src/lib/agents/evaluation.test.mjs
exit 0 — 6 passed, 0 failed (Node v24.13.0)
```

The tests run the fixed suite against the actual workflow, check the negative case, verify exact-match failure behavior, preserve skipped coverage, and enforce the suite-time cap. The focused test emits Node's existing typeless-package warning while stripping TypeScript. Frontend typecheck/build and browser rendering were not run because this isolated worktree has no installed dependencies.
