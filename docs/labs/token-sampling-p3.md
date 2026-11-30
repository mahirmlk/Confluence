# P3 next-token sampling slice

## Scope and provenance

This branch adds `/labs/text-generation`, a local sampling-mechanics lesson using the actual fixed-weight forward pass from [`tiny-transformer.ts`](../../frontend/src/lib/transformer/tiny-transformer.ts). It reports the forward pass's logits and output vocabulary at each step, then applies the selected decoder.

The underlying transformer uses hand-authored deterministic weights and has not been trained or pretrained. This is not a capable language model and the generated text has no quality claim. No network, provider, model download, user-data persistence, or hidden reasoning is involved.

## Decoding definitions

- The model returns a logit `z_i` per vocabulary token. Greedy decoding chooses `argmax_i softmax(z)_i`; the equivalent argmax over logits is used.
- Temperature sampling computes `softmax(z_i / T)` for `T ∈ [0.1, 2]`.
- Top-k retains the `k` largest logits (`k ∈ [1, 6]`), sets all other logits to negative infinity, and applies softmax to renormalize the surviving probabilities.
- A fixed seeded local PRNG selects a token from the resulting categorical distribution. Identical prompt, settings, and seed replay the same choices.
- The table shows exact logits and the post-filter choice probabilities used by that step. In greedy mode it shows the model's original softmax probabilities.

These conventions match the general distinctions between greedy generation, temperature, and top-k described in the [Hugging Face text-generation documentation](https://huggingface.co/docs/transformers/main_classes/text_generation). That documentation describes a general library; this lesson does not use the library or its models.

## Bounds and stopping behavior

- Prompt length: at most 120 characters; the reused tokenizer allows at most seven text tokens plus BOS.
- Output budget: 1–6 tokens, capped by the fixed eight-position context. The UI reports when the context stops a run before the requested budget.
- Vocabulary: the six output tokens from the parent microscope. `[UNK]` is an input-only token; there is no EOS token, so the run stops by requested-token or context limit.
- Temperature, top-k, and seed are validated in the core. Greedy decoding does not use temperature or top-k.
- The forward pass is a tiny synchronous local computation. No worker is used, so there is no cancellation UI; work is bounded to at most six forward passes over eight positions.

## Validation

From `frontend/`:

```text
node --experimental-strip-types --test tests/transformer/sampling.test.mjs
exit 0 — 5 passed, 0 failed (Node v24.13.0)
```

Tests verify greedy argmax against the model's actual output, logits/distribution provenance, seeded replay, top-k masking/normalization, temperature concentration, context-budget signaling, and input limits. The direct Node command emits the existing `MODULE_TYPELESS_PACKAGE_JSON` warning because it loads the `.ts` transformer fixture with Node type stripping.

Full Next typecheck/build, browser execution, and accessibility review remain unverified in this isolated worktree because `node_modules` is absent.

## Remaining LLM-03 work

This is a transparent sampling lesson over an untrained toy fixture, not useful natural-language generation. It does not implement model downloads, pretrained local inference, stop-token configuration, streaming, long contexts, batching, cancellation of large inference jobs, or quality evaluation.
