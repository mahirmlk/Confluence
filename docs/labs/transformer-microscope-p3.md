# P3 transformer microscope vertical slice

## Scope and requirement progress

This branch adds `/labs/transformer`, a local one-block teaching microscope for a tiny causal language model computation. It covers a narrow part of LLM-02 and numerical acceptance criteria in UPDATE.md §6.4. It does not inspect or claim internals from any pretrained model.

| Requirement | Progress | Evidence | Remaining work |
| --- | --- | --- | --- |
| LLM-02: forward-pass stages | In progress | Each displayed table is computed by `runTinyTransformer`: token IDs/positions, embedding plus sinusoid, Q/K/V projections, two causal attention heads, scaled masked scores and softmax, per-head weighted values, concatenation/output projection, residuals, LayerNorm, ReLU MLP, final logits and softmax. | Editable weights, selectable layers, richer architecture variations, reference-model hook adapters and browser review. |
| LLM-01: tokenizer/position context | In progress | Small deterministic vocabulary returns IDs and UTF-16 offsets for the supported word tokens; unknown words map to `[UNK]`; `.` is split when attached to a final token. Sinusoidal vectors are computed from the documented formula. | BPE merge history, Unicode byte tokenizer comparison, learned/RoPE position lessons, embeddings and similarity search. |
| Numerical validation | In progress | Six tests check exact token spans, bounded shapes, causal mask, row normalization, future-token noninterference, reproducibility, finite outputs, and next-token probability normalization. | Broader analytic matrix fixtures, cross-runtime reference fixtures and accessibility/browser test. |

## Architecture and provenance

- The fixture uses an 8-entry input vocabulary (`[BOS]`, `[UNK]`, and six displayed words), model width 4, two heads of width 2, one block and a six-token output vocabulary.
- Embedding, projection, MLP and unembedding matrices are fixed hand-authored constants in `frontend/src/lib/transformer/tiny-transformer.ts`; none came from a pretrained model or a training run. Provenance is shown on the page as “Confluence Tiny Transformer teaching fixture v1; hand-authored deterministic weights; not pretrained and not trained.”
- Position vector dimensions use `sin(p / 10000^(i/d))` for even `i` and `cos(p / 10000^((i−1)/d))` for odd `i`. QK scores divide by `sqrt(2)` and future positions are masked before softmax.
- The block is post-attention normalization, then post-MLP normalization. LayerNorm uses population variance and epsilon `1e-5`. The MLP is a bias-free 4→4→4 ReLU block. Final logits are the last-position output multiplied by the fixed 4×6 unembedding matrix.
- Inputs are bounded to 120 characters and seven text tokens plus BOS. Work is synchronous local JavaScript; there is no model download, server call, persistence or network requirement.
- Attention weights are presented as numerical routing weights. The page explicitly avoids treating them as explanations of model intent.

## Validation evidence

From `frontend/`:

```text
node --experimental-strip-types --test tests/transformer/tiny-transformer.test.mjs
exit 0 — 6 passed, 0 failed (Node v24.13.0)
git diff --check
exit 0
```

The test runner reports Node's `MODULE_TYPELESS_PACKAGE_JSON` warning because it loads the `.ts` scientific module directly from the existing CommonJS-style package. No package-wide module mode change was made. Frontend typecheck, Next production build, and browser rendering were not run because this isolated worktree has no `node_modules` directory.

## Remaining scope

This slice does not implement text generation/sampling, trained weights, pretrained-model hooks, context-window/cache measurements, GQA/MQA, MoE, quantization, editable layer/head matrices, or LLM-05 interventions. Its small fixed matrices are a transparent deterministic example, not a proxy for a production model's internals or performance.
