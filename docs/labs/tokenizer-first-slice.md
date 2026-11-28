# Tokenizer and position lab — first P3 slice

**Route:** `/labs/tokenizer`  
**Requirement IDs:** LLM-01 (partial), with foundations for LLM-02 and LLM-03  
**State:** local deterministic teaching computation; no model weights or network services.

## Implemented

- A byte-level BPE teaching algorithm starts from all 256 UTF-8 byte IDs, counts adjacent token pairs on a bundled corpus, picks the most frequent pair, breaks ties by numeric pair order, and assigns consecutive IDs beginning at 256. The merge slider retrains with a bounded number of actual corpus merges.
- User text is encoded by those learned merges. The view shows token IDs, UTF-8 bytes, source spans in UTF-16 code units, and source characters covered by tokens. Byte tokens may split one Unicode code point; when that happens the same source span is shared and the UI explains it.
- Input is bounded at 512 UTF-8 bytes. Training is limited to 32 merges over a bundled corpus below 2,048 bytes.
- The embedding view builds actual radius-two co-occurrence count vectors from the bundled corpus and computes exact cosine similarity. It is identified as a sparse lexical teaching representation, not a pretrained semantic embedding.
- The position view computes the standard sinusoidal additive vector and applies an explicit pairwise rotary transform to an editable eight-value query vector. There is no model weight table or attention trace.
- The bundled corpus is original teaching copy defined in `frontend/src/lib/llm/tokenizer-core.mjs`; no external dataset or model license is involved.

## Validation

Focused command: `node --test tests/llm/tokenizer-core.test.mjs` (run from `frontend/`). Tests cover deterministic merge ranking/counts, UTF-8 round-trip bytes, UTF-16 source spans including a multibyte symbol, actual merge application, the byte cap, observed co-occurrence counts/cosine, sinusoidal formulas, and RoPE pair-norm preservation.

## Not yet implemented

No parity comparison against a pinned pretrained tokenizer, special-token vocabulary, added-token normalization rules, learned positional embedding checkpoint, semantic sentence encoder, 2D/3D projection, truncation/padding policy, token streaming, generation, Transformer microscope, KV-cache efficiency run, or model download path. These claims are intentionally absent. Full Next.js typecheck/build and browser review are pending because this isolated worktree has no installed frontend dependencies.
