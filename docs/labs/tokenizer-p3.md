# Tokenizer and position lab — LLM-01

**Route:** `/labs/tokenizer`  
**Content version:** `p3-llm01-01`  
**Review date:** 2026-11-29  
**Execution:** deterministic local browser computation  
**Data provenance:** Confluence-authored teaching corpus; no pretrained vocabulary, model weights, provider, or external dataset.

## Context and intuition

Language models consume token IDs rather than words. A tokenizer groups bytes or characters into vocabulary entries. The grouping affects sequence length and byte-to-token boundaries; a token ID identifies an entry, not a word meaning. UTF-8 encodes a Unicode character using one or more bytes, while browser selections use UTF-16 code-unit offsets. The experiment displays both so a split multibyte character is visible instead of silently misrepresented.

Byte-pair encoding (BPE) begins from individual bytes. At each step it counts adjacent token pairs in the training corpus, picks the most frequent pair, and replaces each non-overlapping occurrence. Ties resolve by ascending pair IDs. The UI stores the actual before/after sequence and top pair counts for every merge; playback and manual stepping view that sequence.

## Computation

For a current sequence `x₁…xₙ`, the merge candidate count is

`c(a,b) = Σᵢ 1[xᵢ = a and xᵢ₊₁ = b]`.

The next pair is `argmax(c(a,b), -a, -b)`, which implements the documented ascending-ID tie rule. Learned IDs start at 256 because IDs 0–255 represent the UTF-8 bytes. Token records preserve byte offsets and UTF-16 source offsets. For Unicode code points split across byte tokens, the source highlighter shows the code point once, marks overlapping token coverage, and exposes each token's raw bytes in the table.

The context panel computes radius-two sparse token co-occurrence counts on the displayed fixture. Cosine, dot product, vector norms and Euclidean distance are computed from those observed counts. They are corpus statistics, not trained semantic embeddings.

The position panel calculates the sinusoidal components `sin(p / 10000^(2i/d))` and `cos(p / 10000^(2i/d))`. Its rotary example applies `R(θᵢ)` to each pair of a fixed authored 8D query vector, where `θᵢ = p × 10000^(-2i/d)`. This validates the rotation formula in a small inspectable example; it is not an observed model activation.

## Controls and evidence

- Edit the bounded corpus, input string, and merge count (0–32); three presets cover repeated bytes, ordinary text and Unicode.
- Step, scrub, play, pause, or reset the measured BPE merge history. Playback stops when the tab is hidden; reduced-motion preference replaces automatic playback with manual stepping.
- Select a token to inspect its vocabulary bytes and its nearest observed context-count vectors.
- Change the position index to inspect exact sinusoidal and rotary values.
- Predict whether the current input uses fewer tokens than UTF-8 bytes; the challenge is graded against the current computed run.
- Export the current input tokenization, merge model, offsets, position values, provenance and limitations as JSON.

## Limits

The tokenizer is an authored teaching implementation with a tiny corpus and bounded merge count. It does not reproduce GPT-2, any Hugging Face vocabulary, sentence-piece segmentation, special-token policy, pretokenization rules, or a production tokenizer. The lab does not compare pretrained tokenizers, train token embeddings, provide semantic neighbors, or inspect a language-model activation. It makes no claim about model quality or compression beyond the displayed input and corpus.

## References

- Sennrich, Haddow & Birch (2016), [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/).
- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Su et al. (2021), [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864).
- [MDN `TextEncoder`](https://developer.mozilla.org/en-US/docs/Web/API/TextEncoder) documents browser UTF-8 encoding.
