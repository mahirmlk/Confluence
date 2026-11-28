import { MAX_PROMPT_CHARS, MAX_SEQUENCE_LENGTH, MODEL_PROVENANCE, outputVocabulary, runTinyTransformer } from "./tiny-transformer.ts";

export const SAMPLING_LIMITS = Object.freeze({ maxNewTokens: 6, maxTopK: 6, minTemperature: 0.1, maxTemperature: 2 });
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
    if (typeof options.temperature !== "number" || !Number.isFinite(options.temperature)
      || options.temperature < SAMPLING_LIMITS.minTemperature || options.temperature > SAMPLING_LIMITS.maxTemperature) {
      throw new RangeError(`Temperature must be ${SAMPLING_LIMITS.minTemperature}–${SAMPLING_LIMITS.maxTemperature}.`);
    }
    if (!Number.isInteger(options.topK) || options.topK < 1 || options.topK > SAMPLING_LIMITS.maxTopK) {
      throw new RangeError(`top-k must be an integer from 1 to ${SAMPLING_LIMITS.maxTopK}.`);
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

function softmax(logits) {
  const maximum = Math.max(...logits);
  const exponents = logits.map((value) => Number.isFinite(value) ? Math.exp(value - maximum) : 0);
  const total = exponents.reduce((sum, value) => sum + value, 0);
  if (!Number.isFinite(total) || total <= 0) throw new Error("The output distribution could not be normalized.");
  return exponents.map((value) => value / total);
}

function argmax(values) {
  let best = 0;
  for (let index = 1; index < values.length; index += 1) {
    if (values[index] > values[best]) best = index;
  }
  return best;
}

function temperatureTopKDistribution(logits, temperature, topK) {
  const selected = logits.map((value, tokenId) => ({ tokenId, value }))
    .sort((left, right) => right.value - left.value || left.tokenId - right.tokenId)
    .slice(0, topK);
  const adjusted = Array(logits.length).fill(Number.NEGATIVE_INFINITY);
  for (const item of selected) adjusted[item.tokenId] = item.value / temperature;
  return softmax(adjusted);
}

function sampleIndex(probabilities, random) {
  const draw = random();
  let cumulative = 0;
  for (let index = 0; index < probabilities.length; index += 1) {
    cumulative += probabilities[index];
    if (draw < cumulative) return index;
  }
  return probabilities.length - 1;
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
  const random = makeRandom(options.seed);
  const steps = [];
  let context = firstForward.prompt;
  let generatedText = "";

  for (let step = 0; step < tokenBudget; step += 1) {
    // The previous step may have added punctuation as an additional input token.
    const forward = step === 0 ? firstForward : runTinyTransformer(context);
    const probabilities = options.mode === "greedy"
      ? forward.probabilities
      : temperatureTopKDistribution(forward.logits, options.temperature, options.topK);
    const tokenId = options.mode === "greedy" ? argmax(probabilities) : sampleIndex(probabilities, random);
    const token = vocabulary[tokenId];
    steps.push({
      step: step + 1,
      context,
      contextTokens: forward.tokens.map(({ text, id }) => ({ text, id })),
      logits: [...forward.logits],
      probabilities: [...probabilities],
      selectedTokenId: tokenId,
      selectedToken: token,
      selectedProbability: probabilities[tokenId],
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
