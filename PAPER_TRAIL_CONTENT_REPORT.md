# Paper Trail content and interface audit

## Scope

The homepage Paper Trail links to eight research reading files. I audited their existing prose, controls, mathematical helpers, challenges, source links and stated limits. Each file already had a live teaching calculation. The new study layer preserves those controls and adds foundations, a rendered equation with defined symbols, an expandable derivation, a subject-specific research note, a numerical example, three controlled investigations, visualization guidance, algorithm steps, Python, complexity, limitations, exercises with hints and solutions, and links to the original paper and related labs.

The homepage index now shows the field and year for each paper. Its selected file states the research question, the local experiment, the expression to inspect and the boundary of the demonstration. The reading pages share the homepage's dark-ink, warm-paper, bookmark and annotated-file visual language through `frontend/src/app/research/paper-reading.css` and `frontend/src/components/paper-trail/paper-guide.css`. Existing interactions and research-core calculations remain in place.

## Paper-by-paper audit

| File | Existing live controls and calculation | Added study focus | Verified source |
| --- | --- | --- | --- |
| Attention Is All You Need | Prompt presets and text entry, two heads, query-row selection, masked score and weight grids, computed challenge | Query/key/value dimensions, stable softmax, masking order, two-key numerical mixture, cost and interpretation limits | [Vaswani et al.](https://arxiv.org/abs/1706.03762) |
| Deep Residual Learning | Block depth, scalar branch Jacobian, plain versus residual multipliers, log-scale chart | Identity-path derivative, three-block worked example, shape compatibility, gradient growth and failure case | [He et al.](https://arxiv.org/abs/1512.03385) |
| LoRA | Projection width, rank and merge scale; parameter counters, planted factorization and residual | Factor dimensions, trainable-count proof, exact merged/unmerged output, rank limits and memory trade-offs | [Hu et al.](https://arxiv.org/abs/2106.09685) |
| FlashAttention | Sequence length, head dimension, SRAM budget and element bytes; memory and IO model, online-softmax merge | Row-wise merge derivation, concrete 1024-token byte count, exactness versus measured runtime | [Dao et al.](https://arxiv.org/abs/2205.14135) |
| Denoising Diffusion | Timestep, clean value and selected noise draw; retained signal, SNR, forward sample and analytic posterior | Marginal-forward derivation, signal/noise numerical example, posterior information boundary | [Ho et al.](https://arxiv.org/abs/2006.11239) |
| Direct Preference Optimization | Four log probabilities and β; advantages, implied rewards, pairwise loss and challenge | Log-ratio derivation, default-pair arithmetic, β at fixed log ratios versus training interpretation | [Rafailov et al.](https://arxiv.org/abs/2305.18290) |
| Switch Transformers | Four router logits and capacity factor; top-1 probabilities, batch balance and capacity | Softmax, dispatch fractions, capacity arithmetic, equal-logit hard-tie edge case | [Fedus et al.](https://arxiv.org/abs/2101.03961) |
| Flow Matching | Path time and midpoint step count; seeded particles, conditional velocity and endpoint error | Straight-path derivative, exact constant-field integration, conditional versus learned field | [Lipman et al.](https://arxiv.org/abs/2210.02747) |

## Corrections and verification

- Corrected both DDPM source links from `2005.11401` to the paper's actual arXiv ID, `2006.11239`. The former ID belongs to a different paper.
- Clarified the DPO page's β explanation: at fixed log-probability sliders a larger β sharpens the displayed margin; interpreting β during model fitting requires the reference-regularized objective.
- Clarified that equal MoE logits give equal softmax probabilities but may still route unevenly under a deterministic top-1 tie rule. The balancing scalar alone cannot certify balanced dispatch.
- Checked the eight primary paper records directly against arXiv. The new curriculum test renders all eight equations with KaTeX, parses all eight Python examples, checks content and source coverage, and independently checks numerical landmarks for every paper. The existing research tests cover each computational helper and route wiring. Targeted TypeScript and ESLint checks passed.
- Applied the humanizer pass to new prose and the eight page introductions: direct explanations, fewer stock claims, explicit limits and no invented measurements. Existing technical terms, formulas, citations and runnable examples were retained.

## Remaining limits

- The eight pages now have roughly 1,500–1,800 rendered words each when the main article, control labels and code are counted. The shortest is FlashAttention at about 1,508 words; text-only lesson length is lower. Further depth could come from full paper ablations and measured hardware or training case studies, which the local demos do not generate.
- The local demos do not train or benchmark the original models. Numerical outputs in the study are worked examples or formula evaluations, not experimental claims from those papers.
- The interface was checked through source, type, lint and route tests. A live browser review confirmed the homepage paper index and card selection, the Attention reading page's paper-and-ink layout, and a narrow-screen Paper Trail and FlashAttention page. The narrow-screen preview exposed an oversized blank area in the selected paper card; its stack now takes the card's content height. The rendered main-text length of all eight pages was checked in the same local preview.
