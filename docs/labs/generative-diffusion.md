# P5 generative lab: analytic diffusion slice

## Scope and progress

This branch adds a bounded one-dimensional Gaussian-mixture diffusion teaching experiment for GEN-01 and the probability/distribution portion of MATH-01. It is a deterministic local analytic simulation, not a trained neural diffusion model, an image generator, or an approximation of production image quality.

The page is available at `/labs/generative` and in the command palette. A dedicated browser worker runs the bounded experiment. The visible histograms, schedules, trajectories, and moments come from returned values. The schedule, seed, sample count, and analytic-vs-finite-sample distinction are shown. Users can reset, apply a contrasting signal-preserving preset, answer a computed challenge, and export the complete run as JSON.

## Declared source distribution

The synthetic target is a three-component scalar Gaussian mixture:

- weights: 0.25, 0.50, 0.25
- component means: -3, 0, +3
- within-component standard deviation: 0.45

The run seeds an explicit pseudorandom stream. Standard-normal draws use Box–Muller. No external data, model weights, network service, or paid runtime is used.

## Forward process

For T steps, beta_t is linearly interpolated from 0.02 to the selected final beta (0.08 to 0.30), alpha_t = 1 - beta_t, and alpha-bar_t = product(alpha_i, i=1..t).

Each Markov transition is computed as:

    x_t = sqrt(alpha_t) * x_(t-1) + sqrt(beta_t) * epsilon_t
    epsilon_t ~ Normal(0, 1)

The equivalent marginal is:

    x_t | x_0 ~ Normal(sqrt(alpha-bar_t) * x_0, 1 - alpha-bar_t)

For component k with source mean mu_k and variance sigma_0^2, the analytic marginal moments are:

    m_(k,t) = sqrt(alpha-bar_t) * mu_k
    v_(k,t) = alpha-bar_t * sigma_0^2 + 1 - alpha-bar_t

The aggregate theoretical mean and variance are computed from the mixture weights and component moments. The UI places these analytical values beside the empirical mean and population variance of the seeded finite samples.

## Exact toy reverse conditional

Because the source mixture is known, the component posterior is computed with Bayes' rule:

    p(k | x_t) proportional to w_k * Normal(
      x_t; sqrt(alpha_t) * m_(k,t-1),
      alpha_t * v_(k,t-1) + beta_t
    )

For a selected component k, scalar Gaussian conditioning gives:

    c = sqrt(alpha_t) * v_(k,t-1)
    s = alpha_t * v_(k,t-1) + beta_t
    mu_post = m_(k,t-1) + (c / s) * (x_t - sqrt(alpha_t) * m_(k,t-1))
    v_post = v_(k,t-1) - c^2 / s
           = v_(k,t-1) * beta_t / s

The reverse step samples k from p(k | x_t), then samples x_(t-1) from Normal(mu_post, v_post). The terminal value is sampled from the exact analytic p(x_T), including its remaining mixture structure. Therefore this toy reverse chain has the correct mixture posterior conditionals; it does not start from the standard-normal prior used by many learned diffusion systems. No score network is trained or evaluated.

## Bounds and controls

- 8–100 diffusion steps.
- 64–512 samples per distribution.
- Final beta from 0.08 through 0.30; beta start is fixed at 0.02.
- Integer seed from 0 through 2,147,483,647.
- Runs are computed in a module Web Worker; cancellation terminates that worker.
- The UI marks completed results stale when controls no longer match the run configuration.
- Playback is user-started, speed-adjustable, and disabled when reduced motion is requested; previous/next and scrubbing remain available as a nonanimated alternative.
- The “retain more signal” preset is a 12-step, β-end 0.08 schedule; the default is 64 steps and β-end 0.20. Both stay within the core's bounded limits and change controls without replacing the previous run.
- The challenge compares the user's prediction against the computed ᾱT value of the completed current run; changed controls require a rerun before scoring.
- Exported JSON contains the run configuration, target mixture, all computed sample/trajectory outputs, local request ID, client-observed completion time, execution-mode label, and export timestamp. It contains synthetic data only.
- Histogram range is [-5, 5]; out-of-range values are grouped into edge bins and this is disclosed.

## Validation

From `frontend/`, run:

    npm run test:diffusion
    npm run test:diffusion-ui
    node --test tests/search-palette-contract.test.cjs

The seven scientific tests check schedule endpoints/products, hand-derived mixture moments, Monte Carlo forward moments against the analytic marginal, normalized/symmetric component responsibilities, Gaussian posterior conditional moments, reverse-chain mixture proportions/moments, deterministic output, and caps. Three UI-contract tests verify bounded contrasting presets, prediction scoring against computed ᾱT, and honest reproducible run-export metadata. The command-palette contract test checks that the route exists and is discoverable. `npm run typecheck -- --pretty false` passes. `npm run build` exits 0 and prerenders `/labs/generative`; the isolated Windows worktree uses a junction to share `node_modules`, so Next reports an `EPERM` standalone trace-symlink warning after compilation. The integrated root build should be rerun with its ordinary dependency directory.

Primary references:

- Sohl-Dickstein et al. (2015), [Deep Unsupervised Learning using Nonequilibrium Thermodynamics](https://arxiv.org/abs/1503.03585).
- Ho, Jain, and Abbeel (2020), [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239). This lab does not train the learned reverse model described in that work.

Bundle inspection, browser execution, screen-reader review, and cross-browser cancellation remain required; the native Node numerical suite does not establish those browser behaviors.

## Remaining GEN-01 work

This slice covers only the analytic 1D diffusion path. It does not implement neural score training, 2D distributions, autoencoder/VAE/GAN/flow modules, conditioning, image models, sampler comparisons, image/model licensing, or generation evaluation. The terminal prior difference is intentional and must remain visible if the experiment is expanded.
