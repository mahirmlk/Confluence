export const MAX_PROMPT_CHARS = 120;
export const MAX_SEQUENCE_LENGTH = 8;
export const MODEL_PROVENANCE = "Confluence Tiny Transformer teaching fixture v1; hand-authored deterministic weights; not pretrained and not trained.";

const TOKENS = ["the", "cat", "sat", "on", "mat", "."] as const;
const TOKEN_IDS: Record<string, number> = { "[BOS]": 0, "[UNK]": 1, the: 2, cat: 3, sat: 4, on: 5, mat: 6, ".": 7 };
const EMBEDDINGS: Record<number, number[]> = {
  0: [0.12, 0.08, -0.04, 0.1],
  1: [0.02, -0.03, 0.05, 0.01],
  2: [0.4, 0.1, -0.2, 0.3],
  3: [-0.1, 0.5, 0.2, -0.2],
  4: [0.3, -0.2, 0.4, 0.1],
  5: [-0.3, 0.2, 0.1, 0.5],
  6: [0.1, 0.4, -0.3, 0.2],
  7: [0.2, -0.1, 0.3, -0.4],
};
const W_Q = [[0.8, 0.1, 0, 0.2], [0, 0.7, 0.2, 0], [0.1, 0, 0.9, 0.1], [0.2, 0, 0.1, 0.8]];
const W_K = [[0.7, 0, 0.1, 0.1], [0.1, 0.8, 0, 0], [0, 0.2, 0.7, 0.1], [0.1, 0, 0.2, 0.8]];
const W_V = [[0.9, 0, 0, 0.1], [0, 0.8, 0.1, 0], [0, 0.1, 0.9, 0], [0.1, 0, 0, 0.8]];
const W_O = [[0.8, 0.1, 0, 0], [0, 0.8, 0.1, 0], [0.1, 0, 0.8, 0.1], [0, 0.1, 0, 0.8]];
const W_1 = [[0.5, -0.2, 0.1, 0], [0.1, 0.4, 0, -0.2], [-0.2, 0.1, 0.5, 0], [0, -0.1, 0.2, 0.4]];
const W_2 = [[0.4, 0, 0.1, 0], [0, 0.4, 0, 0.1], [0.1, 0, 0.4, 0], [0, 0.1, 0, 0.4]];
const W_UNEMBED = [[0.3, -0.2, 0.1, 0.4, -0.1, 0.2], [0, 0.3, -0.2, 0.1, 0.2, -0.1], [0.1, 0, 0.3, -0.2, 0.1, 0.2], [-0.1, 0.2, 0, 0.3, -0.2, 0.1]];
const HEADS = 2;
const MODEL_DIM = 4;
const HEAD_DIM = MODEL_DIM / HEADS;
const EPSILON = 1e-5;

export interface Token { text: string; id: number; start: number; end: number; }
export interface AttentionHead { scores: Array<Array<number | null>>; weights: number[][]; weightedValues: number[][]; }
export interface TinyTransformerResult {
  prompt: string;
  tokens: Token[];
  input: number[][];
  queries: number[][];
  keys: number[][];
  values: number[][];
  heads: AttentionHead[];
  concatenatedValues: number[][];
  attentionOutput: number[][];
  afterAttention: number[][];
  mlpPreActivation: number[][];
  mlpActivation: number[][];
  mlpInputWeights: number[][];
  output: number[][];
  logits: number[];
  probabilities: number[];
}

function dot(left: number[], right: number[]): number {
  return left.reduce((sum, value, index) => sum + value * right[index], 0);
}

function multiply(matrix: number[][], weights: number[][]): number[][] {
  return matrix.map((row) => weights[0].map((_, column) => row.reduce((sum, value, index) => sum + value * weights[index][column], 0)));
}

function layerNorm(row: number[]): number[] {
  const mean = row.reduce((sum, value) => sum + value, 0) / row.length;
  const variance = row.reduce((sum, value) => sum + (value - mean) ** 2, 0) / row.length;
  return row.map((value) => (value - mean) / Math.sqrt(variance + EPSILON));
}

function softmax(values: number[]): number[] {
  const max = Math.max(...values);
  const exponentials = values.map((value) => Math.exp(value - max));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map((value) => value / total);
}

function tokenize(prompt: string): Token[] {
  const matches = [...prompt.matchAll(/\S+/g)];
  const words = matches.map((match) => ({ text: match[0].toLowerCase(), start: match.index!, end: match.index! + match[0].length }));
  const tokens = words.flatMap((word) => {
    if (word.text.endsWith(".") && word.text.length > 1) {
      const base = word.text.slice(0, -1);
      const baseEnd = word.end - 1;
      return [
        { text: base, id: TOKEN_IDS[base] ?? TOKEN_IDS["[UNK]"], start: word.start, end: baseEnd },
        { text: ".", id: TOKEN_IDS["."], start: baseEnd, end: word.end },
      ];
    }
    return [{ ...word, id: TOKEN_IDS[word.text] ?? TOKEN_IDS["[UNK]"] }];
  });
  return [{ text: "[BOS]", id: TOKEN_IDS["[BOS]"], start: 0, end: 0 }, ...tokens];
}

function sinusoidalPosition(position: number): number[] {
  return Array.from({ length: MODEL_DIM }, (_, dimension) => {
    const pairIndex = Math.floor(dimension / 2);
    const angle = position / Math.pow(10_000, (2 * pairIndex) / MODEL_DIM);
    return dimension % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
  });
}

function makeAttentionHead(queries: number[][], keys: number[][], values: number[][], head: number): { detail: AttentionHead; context: number[][] } {
  const start = head * HEAD_DIM;
  const end = start + HEAD_DIM;
  const scores = queries.map((query, queryIndex) => keys.map((key, keyIndex) => (
    keyIndex > queryIndex ? null : dot(query.slice(start, end), key.slice(start, end)) / Math.sqrt(HEAD_DIM)
  )));
  const weights = scores.map((row) => softmax(row.map((score) => score ?? Number.NEGATIVE_INFINITY)));
  const context = weights.map((weightRow) => Array.from({ length: HEAD_DIM }, (_, dimension) => (
    weightRow.reduce((sum, weight, keyIndex) => sum + weight * values[keyIndex][start + dimension], 0)
  )));
  return { detail: { scores, weights, weightedValues: context }, context };
}

export function runTinyTransformer(rawPrompt: unknown): TinyTransformerResult {
  return runTinyTransformerWithMlpInputWeights(rawPrompt, W_1);
}

export function getTinyTransformerMlpInputWeights(): number[][] {
  return W_1.map((row) => [...row]);
}

export function runTinyTransformerWithMlpInputWeights(rawPrompt: unknown, mlpInputWeights: number[][]): TinyTransformerResult {
  if (typeof rawPrompt !== "string") throw new TypeError("Prompt must be text.");
  const prompt = rawPrompt.trim();
  if (!prompt) throw new RangeError("Enter a prompt with at least one token.");
  if (prompt.length > MAX_PROMPT_CHARS) throw new RangeError(`Prompt is limited to ${MAX_PROMPT_CHARS} characters.`);
  const tokens = tokenize(prompt);
  if (tokens.length > MAX_SEQUENCE_LENGTH) throw new RangeError(`Prompt is limited to ${MAX_SEQUENCE_LENGTH - 1} text tokens plus BOS.`);
  if (!Array.isArray(mlpInputWeights) || mlpInputWeights.length !== MODEL_DIM
    || mlpInputWeights.some((row) => !Array.isArray(row) || row.length !== MODEL_DIM || row.some((value) => !Number.isFinite(value)))) {
    throw new TypeError("MLP input weights must be a finite 4×4 matrix.");
  }

  const input = tokens.map((token, position) => EMBEDDINGS[token.id].map((value, dimension) => value + sinusoidalPosition(position)[dimension]));
  const queries = multiply(input, W_Q);
  const keys = multiply(input, W_K);
  const values = multiply(input, W_V);
  const headResults = Array.from({ length: HEADS }, (_, head) => makeAttentionHead(queries, keys, values, head));
  const concatenatedValues = tokens.map((_, position) => headResults.flatMap((result) => result.context[position]));
  const attentionOutput = multiply(concatenatedValues, W_O);
  const afterAttention = attentionOutput.map((row, position) => layerNorm(row.map((value, dimension) => value + input[position][dimension])));
  const mlpPreActivation = multiply(afterAttention, mlpInputWeights);
  const mlpActivation = mlpPreActivation.map((row) => row.map((value) => Math.max(0, value)));
  const mlpOutput = multiply(mlpActivation, W_2);
  const output = mlpOutput.map((row, position) => layerNorm(row.map((value, dimension) => value + afterAttention[position][dimension])));
  const logits = output[output.length - 1].reduce((result, value, row) => {
    for (let column = 0; column < TOKENS.length; column += 1) result[column] += value * W_UNEMBED[row][column];
    return result;
  }, Array(TOKENS.length).fill(0) as number[]);
  const probabilities = softmax(logits);
  return { prompt, tokens, input, queries, keys, values, heads: headResults.map((result) => result.detail), concatenatedValues, attentionOutput, afterAttention, mlpPreActivation, mlpActivation, mlpInputWeights: mlpInputWeights.map((row) => [...row]), output, logits, probabilities };
}

export function outputVocabulary(): readonly string[] { return TOKENS; }
