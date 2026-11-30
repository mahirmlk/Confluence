# P3 inference-efficiency lab slice

## Requirement progress

This branch implements a bounded browser-local calculator for a simplified decoder-only transformer architecture.

| Requirement | Progress | Evidence | Remaining work |
| --- | --- | --- | --- |
| LLM-04: cache shape and memory | Partial | Exact K/V element count and `[2, layers, batch, kvHeads, reservedTokens, headDim]` shape; MHA/GQA/MQA comparison; raw FP32/FP16/BF16/INT8/packed-INT4 model-weight and KV byte estimates. | No model/artifact download, checksum, cache management, browser storage, device memory probe or model-specific runtime shape. |
| LLM-04: prefill/decode and cache comparisons | Partial | Exact BigInt analytic operation counts for prompt prefill, cached one-token decode steps, and uncached full-prefix recomputation at the same settings. | No tokenizer, actual generation, latency waterfall, tokens/sec or benchmark; these stay explicitly unavailable. |
| LLM-04: quantization and efficiency | Partial | Raw storage arithmetic at selected bit widths; precision assumptions and omitted quantization metadata are shown. | No supported model quantization or quality/performance comparison. Lower bytes do not imply equivalent output quality. |
| FlashAttention concept | Partial | Triangular count of causal query/key tiles at a selected tile width and analytic naive score-tensor element count. | No kernel, I/O measurement, speed claim, or GPU/backend implementation. |
| Cost/resource honesty | Partial | Shape caps and formulas use local arithmetic; no model is fetched, no provider is called, and no hardware timing is reported. | Browser responsiveness, accessibility and real device resource behavior need browser validation. |

## Architecture and exact assumptions

- No model or runtime is loaded. The UI calculates on a bounded configuration and labels measurements that require a real model/device as unavailable.
- Model parameter count assumes a decoder-only stack with `d` hidden size, `L` layers, query heads `H`, key/value heads `Hkv`, head width `d/H`, FFN width `dff = multiplier × d`, bias-free projection matrices, and one tied input/output token embedding table. For each block the counted weight matrices contain `2d² + 2d(Hkv × d/H) + 2d × dff` parameters. Embedding parameters `vocabulary × d` are counted once. Norm, bias, position, optimizer and auxiliary parameters are excluded.
- K/V cache shape is `[2, L, B, Hkv, Sreserve, d/H]`. The first dimension represents K and V. `Sreserve = promptTokens + generatedTokens` reserves the requested output length conservatively, though producing the final requested token generally does not require inserting that token into cache yet.
- Cache and weight bytes are raw payload only. FP32/FP16/BF16/INT8 use 32/16/16/8 bits per value. INT4 assumes two values per byte with nibble packing. Quantization scales, zero-points, block metadata, alignment, allocator fragmentation, and backend-specific representations are excluded. The attention-score storage column hypothetically applies the same bit width; it does not claim accumulators or actual kernels use that dtype.
- FLOPs count multiply-add as two. Per-token projections and feed-forward work are `4d² + 4d·dKV + 4d·dFFN`; full-prefix attention is approximated as `4dS²` FLOPs per layer/batch item; cached one-query attention is `4dS`. Softmax, normalization, embeddings, vocabulary logits, sampling, and runtime overhead are excluded.
- Prefill runs for the prompt and predicts the first output token. Cached decode then feeds each later output token against prior K/V. Uncached decode recomputes each full prefix. Both paths use the same prompt and number of requested output tokens.
- Causal tile count is `n(n+1)/2`, where `n = ceil(maxComputedSequence / tileWidth)`. This schematic block-pair count is not an I/O count or speed estimate. The naive score tensor assumes `batch × queryHeads × sequence²` elements for one layer at the longest computed prefix; real implementations can fuse/tile it or allocate additional buffers.

## Bounds and validation

- Hidden width: 32–4,096; layers: 1–96; query heads: 1–64; batch: 1–16; prompt: 1–8,192; generated tokens: 1–512; total reserved context: at most 8,192; vocabulary: 16–200,000; FFN multiplier: 2–8; tile width: 8–256.
- Hidden size must divide evenly by query heads; query heads must divide evenly by KV heads. GQA uses a valid grouped ratio. MQA uses one KV head.
- Exact small fixtures assert cache shapes/bytes, parameter count, prefill/cached/uncached FLOPs, quantized raw sizes and invalid bounds. Large fixture verifies FLOP arithmetic exceeds JavaScript safe integer range without loss because the core uses `BigInt`.

## Validation evidence

From `frontend/`:

```text
node --test tests/llm/inference-efficiency.test.mjs
exit 0 — 7 passed, 0 failed (Node v24.13.0)
```

The pure JavaScript core has a `.d.mts` type declaration so both Node's test runner and the Next TypeScript app use the same calculation implementation. The isolated worktree has no `node_modules`; typecheck, Next production build, browser rendering, and accessibility review have not been verified.
