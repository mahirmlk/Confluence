import { MAX_PROMPT_CHARS, MAX_SEQUENCE_LENGTH, MODEL_PROVENANCE, outputVocabulary, runTinyTransformer } from "../../transformer-core/src/tiny-transformer.ts";
import { prepareSamplingDistribution, sampleFromDistribution } from "./sampling-controls.mjs";

export const SAMPLING_LIMITS = Object.freeze({ maxNewTokens: 6, maxTopK: 6, minTemperature: 0.1, maxTemperature: 2, minTopP: 0.05, maxRepetitionPenalty: 4 });
export const SAMPLING_PROVENANCE = `${MODEL_PROVENANCE} Sampling applies to the computed output logits only.`;

function validateOptions(options) {
  if (!options || typeof options !== "object") throw new TypeError("Sampling options are required.");
  if (options.mode !== "greedy" && options.mode !== "sample") throw new RangeError("Choose greedy or seeded sampling.");
  if (!Number.isInteger(options.seed) || options.seed < 0 || options.seed > 2_147_483_647) {
    throw new RangeError("Seed must be an integer from 0 through 2,147,483,647.");
  }
  if (!Number.isInteger(options.maxNewTokens) || options.maxNewTokens < 1 || options.maxNewTokens > SAMPLING_LIMITS.maxNewTokens) {
    throw new RangeError(`Generated-token budget must be from 1 to ${SAMPLING_LIMITS.maxNewTokens}.`);
  }
  if (options.mode === "sample") {
    const topP = options.topP ?? 1;
    const repetitionPenalty = options.repetitionPenalty ?? 1;
    if (typeof options.temperature !== "number" || !Number.isFinite(options.temperature)
      || options.temperature < SAMPLING_LIMITS.minTemperature || options.temperature > SAMPLING_LIMITS.maxTemperature) {
      throw new RangeError(`Temperature must be ${SAMPLING_LIMITS.minTemperature}–${SAMPLING_LIMITS.maxTemperature}.`);
    }
    if (options.topK !== null && (!Number.isInteger(options.topK) || options.topK < 1 || options.topK > SAMPLING_LIMITS.maxTopK)) {
      throw new RangeError(`top-k must be an integer from 1 to ${SAMPLING_LIMITS.maxTopK}.`);
    }
    if (typeof topP !== "number" || !Number.isFinite(topP)
      || topP < SAMPLING_LIMITS.minTopP || topP > 1) {
      throw new RangeError(`top-p must be ${SAMPLING_LIMITS.minTopP}–1.`);
    }
    if (typeof repetitionPenalty !== "number" || !Number.isFinite(repetitionPenalty)
      || repetitionPenalty < 1 || repetitionPenalty > SAMPLING_LIMITS.maxRepetitionPenalty) {
      throw new RangeError(`Repetition penalty must be 1–${SAMPLING_LIMITS.maxRepetitionPenalty}.`);
    }
  }
}

function makeRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4_294_967_296;
  };
}

function argmax(values) {
  let best = 0;
  for (let index = 1; index < values.length; index += 1) {
    if (values[index] > values[best]) best = index;
  }
  return best;
}

function appendToken(context, token) {
  if (token === ".") return `${context.trimEnd()}.`;
  return context ? `${context} ${token}` : token;
}

/** Decode only from the tiny fixture's actual last-position logits. No model is trained or called. */
export function runSamplingExperiment(rawPrompt, options) {
  validateOptions(options);
  if (typeof rawPrompt !== "string") throw new TypeError("Prompt must be text.");
  const initialPrompt = rawPrompt.trim();
  if (!initialPrompt) throw new RangeError("Enter a prompt before generating tokens.");
  if (initialPrompt.length > MAX_PROMPT_CHARS) throw new RangeError(`Prompt is limited to ${MAX_PROMPT_CHARS} characters.`);

  const firstForward = runTinyTransformer(initialPrompt);
  const availableTokens = Math.max(0, MAX_SEQUENCE_LENGTH - firstForward.tokens.length);
  const tokenBudget = Math.min(options.maxNewTokens, availableTokens);
  const truncatedByContext = tokenBudget < options.maxNewTokens;
  const vocabulary = outputVocabulary();
  const topP = options.topP ?? 1;
  const repetitionPenalty = options.repetitionPenalty ?? 1;
  const random = makeRandom(options.seed);
  const steps = [];
  let context = firstForward.prompt;
  let generatedText = "";

  for (let step = 0; step < tokenBudget; step += 1) {
    // The previous step may have added punctuation as an additional input token.
    const forward = step === 0 ? firstForward : runTinyTransformer(context);
    const history = forward.tokens.map(({ text }) => vocabulary.indexOf(text)).filter((tokenId) => tokenId >= 0);
    const distribution = options.mode === "sample"
      ? prepareSamplingDistribution({
        logits: forward.logits,
        previousTokenIds: history,
        repetitionPenalty,
        temperature: options.temperature,
        topK: options.topK,
        topP,
      })
      : null;
    const probabilities = distribution
      ? Array(vocabulary.length).fill(0).map((_, tokenId) => {
        const retainedIndex = distribution.retainedTokenIds.indexOf(tokenId);
        return retainedIndex < 0 ? 0 : distribution.probabilities[retainedIndex];
      })
      : [...forward.probabilities];
    const selected = distribution
      ? sampleFromDistribution(distribution.retainedTokenIds, distribution.probabilities, random())
      : null;
    const tokenId = selected?.tokenId ?? argmax(probabilities);
    const token = vocabulary[tokenId];
    steps.push({
      step: step + 1,
      context,
      contextTokens: forward.tokens.map(({ text, id }) => ({ text, id })),
      logits: [...forward.logits],
      modelProbabilities: [...forward.probabilities],
      distributionBeforeFiltering: distribution
        ? distribution.distributionBeforeFiltering
        : [...forward.probabilities],
      candidates: distribution
        ? distribution.candidates
        : vocabulary.map((_, candidateId) => ({
          tokenId: candidateId,
          probabilityAfterTopK: forward.probabilities[candidateId],
          probabilityAfterFiltering: forward.probabilities[candidateId],
          retained: true,
        })),
      probabilities: [...probabilities],
      selectedTokenId: tokenId,
      selectedToken: token,
      selectedProbability: selected?.probability ?? probabilities[tokenId],
    });
    generatedText = appendToken(generatedText, token);
    context = appendToken(context, token);
  }

  return {
    prompt: firstForward.prompt,
    generatedText,
    finalContext: context,
    mode: options.mode,
    temperature: options.mode === "sample" ? options.temperature : null,
    topK: options.mode === "sample" ? options.topK : null,
    topP: options.mode === "sample" ? topP : null,
    repetitionPenalty: options.mode === "sample" ? repetitionPenalty : null,
    seed: options.seed,
    requestedTokens: options.maxNewTokens,
    generatedTokens: steps.length,
    truncatedByContext,
    stopReason: truncatedByContext ? "context-limit" : "requested-token-limit",
    vocabulary: [...vocabulary],
    provenance: SAMPLING_PROVENANCE,
    steps,
  };
}

/** Create a portable artifact from a measured run without adding wall-clock or fabricated fields. */
export function createSamplingArtifact(result) {
  if (!result || typeof result !== "object" || !Array.isArray(result.steps) || !Array.isArray(result.vocabulary)) {
    throw new TypeError("A completed sampling result is required for export.");
  }
  return {
    schemaVersion: 1,
    kind: "confluence.tiny-transformer-sampling",
    execution: "deterministic-local-computation",
    model: {
      provenance: result.provenance,
      limitation: "Fixed hand-authored teaching weights; not trained or pretrained; no language-quality claim.",
    },
    configuration: {
      prompt: result.prompt,
      mode: result.mode,
      seed: result.seed,
      temperature: result.temperature,
      topK: result.topK,
      topP: result.topP,
      repetitionPenalty: result.repetitionPenalty,
      requestedTokens: result.requestedTokens,
    },
    result: {
      generatedText: result.generatedText,
      finalContext: result.finalContext,
      generatedTokens: result.generatedTokens,
      truncatedByContext: result.truncatedByContext,
      stopReason: result.stopReason,
      vocabulary: [...result.vocabulary],
      steps: result.steps.map((step) => ({
        ...step,
        contextTokens: step.contextTokens.map((token) => ({ ...token })),
        logits: [...step.logits],
        modelProbabilities: [...step.modelProbabilities],
        distributionBeforeFiltering: [...step.distributionBeforeFiltering],
        candidates: step.candidates.map((candidate) => ({ ...candidate })),
        probabilities: [...step.probabilities],
      })),
    },
  };
}
