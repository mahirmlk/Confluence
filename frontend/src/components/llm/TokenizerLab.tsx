"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { MAX_INPUT_BYTES, MAX_MERGES, TOKENIZER_CORPUS } from "@confluence/llm-core/tokenizer-core";
import type { BpeMerge, BpeModel, BpeTraceToken, TokenRecord } from "@confluence/llm-core/tokenizer-core";
import { JavaScriptRunCoordinator } from "@confluence/compute-core/javascript-run-coordinator";
import type { ExperimentEvent } from "@confluence/schemas/worker-contract";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import { TOKENIZER_EXPERIMENT_VERSION } from "@confluence/llm-core/tokenizer-experiment";

const BASE_VECTOR = [0.8, -0.2, 0.1, 0.9, -0.4, 0.6, 0.5, -0.7];
const INITIAL_TRACE_PREVIEW = 96;
const FRAME_CHUNK_TEXT_LIMIT = 4_096;
const FRAME_MAX_CHUNKS = 4;
const COLORS = ["bg-sky-300/70 dark:bg-sky-700/70", "bg-violet-300/70 dark:bg-violet-700/70", "bg-amber-300/70 dark:bg-amber-700/70", "bg-emerald-300/70 dark:bg-emerald-700/70", "bg-rose-300/70 dark:bg-rose-700/70"];
type TokenizerRequest = { corpus: string; input: string; mergeCount: number; position: number; selectedTokenId: number | null };
type CompactStep = { rank: number; topPairs: Array<{ left: number; right: number; count: number }>; beforeCompact: string[]; afterCompact: string[] };
type TokenizerResult = {
  model: { merges: BpeMerge[]; corpusBytes: number; stepCount: number };
  tokens: TokenRecord[];
  initialTokens: TokenRecord[];
  initialTokenCount: number;
  steps: CompactStep[];
  selectedTokenId: number | null;
  hasSelectedContext: boolean;
  contextNeighbors: Array<{ id: number; cosine: number; dot: number; euclidean: number; leftNorm: number; rightNorm: number }>;
  position: { sinusoidal: number[]; baseVector: number[]; rotary: number[] };
  inputBytes: number;
  inputHasFewerTokensThanBytes: boolean;
};
type TokenizerStatus = "idle" | "running" | "complete" | "error" | "canceled";
const PRESETS = [
  { name: "Corpus phrase", corpus: TOKENIZER_CORPUS, input: "Tokens are pieces of words.", merges: 16 },
  { name: "Repeated bytes", corpus: "banana bandana banana", input: "banana", merges: 8 },
  { name: "Unicode bytes", corpus: "café 🌐 café 🌐", input: "café 🌐", merges: 8 },
];

function hex(bytes: number[]) {
  return bytes.map((byte) => byte.toString(16).padStart(2, "0")).join(" ");
}

function tokenLabel(id: number, model: BpeModel) {
  const bytes = model.vocabBytes.get(id) ?? [];
  const decoded = new TextDecoder("utf-8", { fatal: false }).decode(Uint8Array.from(bytes));
  const safeText = decoded.replace(/\s/gu, (character) => character === " " ? "␠" : character === "\n" ? "↵" : "⇥");
  return safeText.length ? safeText : "(empty)";
}

function sourceCodePoints(text: string) {
  const result: Array<{ character: string; start: number; end: number }> = [];
  let offset = 0;
  for (const character of text) {
    result.push({ character, start: offset, end: offset + character.length });
    offset += character.length;
  }
  return result;
}

function tokenSourceView(text: string, tokens: TokenRecord[]) {
  return sourceCodePoints(text).map(({ character, start, end }) => {
    const covered = tokens.filter((token) => token.start < end && token.end > start);
    const ids = [...new Set(covered.map((token) => token.id))];
    const styles = ids.length ? COLORS[(ids[0] ?? 0) % COLORS.length] : "";
    const title = covered.length
      ? `UTF-16 [${start}, ${end}); byte tokens ${covered.map((token) => token.id).join(", ")}`
      : `UTF-16 [${start}, ${end}); not tokenized`;
    const byteInfo = covered.map((token) => `ID ${token.id}: ${hex(token.bytes)}`).join("; ");
    return <span key={`${start}-${end}`} title={`${title}${byteInfo ? ` · ${byteInfo}` : ""}`} className={`rounded-sm px-0.5 ${styles} ${ids.length > 1 ? "border-b-2 border-dotted border-foreground/60" : ""}`}>{character}</span>;
  });
}

function decodeCompactFrame(compact: unknown): Uint8Array | null {
  if (!Array.isArray(compact) || compact.length > FRAME_MAX_CHUNKS
    || !compact.every((chunk) => typeof chunk === "string" && chunk.length > 0 && chunk.length <= FRAME_CHUNK_TEXT_LIMIT && /^[A-Za-z0-9+/]+={0,2}$/u.test(chunk))) return null;
  try {
    const decoded = compact.map((chunk) => atob(chunk as string));
    const length = decoded.reduce((sum, chunk) => sum + chunk.length, 0);
    if (length > MAX_INPUT_BYTES * 4 * 6 || length % 6 !== 0) return null;
    const bytes = new Uint8Array(length);
    let offset = 0;
    for (const chunk of decoded) {
      for (let index = 0; index < chunk.length; index += 1) bytes[offset++] = chunk.charCodeAt(index);
    }
    return bytes;
  } catch { return null; }
}

function expandFrame(compact: string[]): BpeTraceToken[] {
  const tokens: BpeTraceToken[] = [];
  const bytes = decodeCompactFrame(compact);
  if (!bytes) return tokens;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let index = 0; index + 5 < bytes.length; index += 6) {
    tokens.push({ id: view.getUint16(index), start: view.getUint16(index + 2), end: view.getUint16(index + 4), bytes: [] });
  }
  return tokens;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) && Object.getPrototypeOf(value) === Object.prototype;
}

function hasExactKeys(value: Record<string, unknown>, expected: string[]): boolean {
  return Object.keys(value).length === expected.length && expected.every((key) => Object.hasOwn(value, key));
}

function isIntegerInRange(value: unknown, min: number, max: number): value is number {
  return Number.isInteger(value) && (value as number) >= min && (value as number) <= max;
}

function isByteArray(value: unknown): value is number[] {
  return Array.isArray(value) && value.every((byte) => isIntegerInRange(byte, 0, 255));
}

function isFiniteInRange(value: unknown, min: number, max: number): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= min && value <= max;
}

function validateTokenSequence(value: unknown, text: string, maximum: number, complete: boolean, vocabulary: Map<number, number[]>): value is TokenRecord[] {
  if (!Array.isArray(value) || value.length > maximum) return false;
  const sourceBytes = new TextEncoder().encode(text);
  const points: Array<{ byteStart: number; byteEnd: number; start: number; end: number }> = [];
  let byteOffset = 0;
  let utf16Offset = 0;
  for (const character of text) {
    const nextByteOffset = byteOffset + new TextEncoder().encode(character).length;
    points.push({ byteStart: byteOffset, byteEnd: nextByteOffset, start: utf16Offset, end: utf16Offset + character.length });
    byteOffset = nextByteOffset;
    utf16Offset += character.length;
  }

  let coveredBytes = 0;
  let priorStart = 0;
  for (const entry of value) {
    if (!isRecord(entry) || !hasExactKeys(entry, ["id", "bytes", "byteStart", "byteEnd", "start", "end", "byteText", "isWholeUtf8"])) return false;
    const id = entry.id;
    const bytes = entry.bytes;
    const byteStart = entry.byteStart;
    const byteEnd = entry.byteEnd;
    const start = entry.start;
    const end = entry.end;
    if (!isIntegerInRange(id, 0, 287) || !isByteArray(bytes) || bytes.length === 0 || bytes.length > MAX_INPUT_BYTES * 4
      || !isIntegerInRange(byteStart, 0, sourceBytes.length) || byteStart !== coveredBytes
      || !isIntegerInRange(byteEnd, byteStart + 1, sourceBytes.length)
      || byteEnd - byteStart !== bytes.length
      || !isIntegerInRange(start, 0, text.length) || !isIntegerInRange(end, start, text.length)
      || start < priorStart || typeof entry.byteText !== "string" || entry.byteText.length > MAX_INPUT_BYTES * 4
      || typeof entry.isWholeUtf8 !== "boolean") return false;
    const expectedBytes = id < 256 ? [id] : vocabulary.get(id);
    if (!expectedBytes || expectedBytes.length !== bytes.length || !expectedBytes.every((byte, index) => byte === bytes[index])) return false;
    const sourceSlice = Array.from(sourceBytes.slice(byteStart, byteEnd));
    if (!sourceSlice.every((byte, index) => byte === bytes[index])) return false;
    const overlappingPoints = points.filter((point) => point.byteStart < byteEnd && point.byteEnd > byteStart);
    if (!overlappingPoints.length || start !== overlappingPoints[0].start || end !== overlappingPoints[overlappingPoints.length - 1].end) return false;
    let decoded = "";
    let wholeUtf8 = true;
    try { decoded = new TextDecoder("utf-8", { fatal: true }).decode(Uint8Array.from(bytes)); }
    catch { decoded = new TextDecoder("utf-8", { fatal: false }).decode(Uint8Array.from(bytes)); wholeUtf8 = false; }
    if (entry.byteText !== decoded || entry.isWholeUtf8 !== wholeUtf8) return false;
    coveredBytes = byteEnd;
    priorStart = start;
  }
  return complete ? coveredBytes === sourceBytes.length : (value.length === 0 || value[0].byteStart === 0) && coveredBytes <= sourceBytes.length;
}

function validateCompactFrame(value: unknown, corpus: string, vocabulary: Map<number, number[]>): value is string[] {
  const compactBytes = decodeCompactFrame(value);
  if (!compactBytes) return false;
  const sourceBytes = new TextEncoder().encode(corpus);
  const points: Array<{ byteStart: number; byteEnd: number; start: number; end: number }> = [];
  let characterByteOffset = 0;
  let utf16Offset = 0;
  const encoder = new TextEncoder();
  for (const character of corpus) {
    const nextByteOffset = characterByteOffset + encoder.encode(character).length;
    points.push({ byteStart: characterByteOffset, byteEnd: nextByteOffset, start: utf16Offset, end: utf16Offset + character.length });
    characterByteOffset = nextByteOffset;
    utf16Offset += character.length;
  }
  let byteOffset = 0;
  const frame = new DataView(compactBytes.buffer, compactBytes.byteOffset, compactBytes.byteLength);
  for (let index = 0; index < compactBytes.length; index += 6) {
    const id = frame.getUint16(index);
    const start = frame.getUint16(index + 2);
    const end = frame.getUint16(index + 4);
    if (!isIntegerInRange(id, 0, 287)) return false;
    const tokenBytes = vocabulary.get(id);
    if (!tokenBytes || !isIntegerInRange(start, 0, corpus.length) || !isIntegerInRange(end, start, corpus.length)) return false;
    const nextByteOffset = byteOffset + tokenBytes.length;
    if (nextByteOffset > sourceBytes.length
      || !tokenBytes.every((byte, byteIndex) => sourceBytes[byteOffset + byteIndex] === byte)) return false;
    const overlappingPoints = points.filter((point) => point.byteStart < nextByteOffset && point.byteEnd > byteOffset);
    if (!overlappingPoints.length || start !== overlappingPoints[0].start || end !== overlappingPoints[overlappingPoints.length - 1].end) return false;
    byteOffset = nextByteOffset;
  }
  if (compactBytes.length === 0) return corpus.length === 0;
  return byteOffset === sourceBytes.length;
}

function validateTokenizerResult(value: unknown, request: TokenizerRequest): value is TokenizerResult {
  if (!isRecord(value) || !hasExactKeys(value, ["model", "tokens", "initialTokens", "initialTokenCount", "steps", "selectedTokenId", "hasSelectedContext", "contextNeighbors", "position", "inputBytes", "inputHasFewerTokensThanBytes"])) return false;
  if (!isRecord(value.model) || !hasExactKeys(value.model, ["merges", "corpusBytes", "stepCount"])
    || !Array.isArray(value.model.merges) || value.model.merges.length > request.mergeCount
    || !isIntegerInRange(value.model.corpusBytes, 0, MAX_INPUT_BYTES * 4)
    || value.model.corpusBytes !== new TextEncoder().encode(request.corpus).length
    || !isIntegerInRange(value.model.stepCount, 0, request.mergeCount)
    || value.model.stepCount !== value.model.merges.length) return false;

  const vocabulary = new Map<number, number[]>(Array.from({ length: 256 }, (_, id) => [id, [id]] as [number, number[]]));
  for (const [index, mergeValue] of value.model.merges.entries()) {
    if (!isRecord(mergeValue) || !hasExactKeys(mergeValue, ["id", "left", "right", "bytes", "count"])) return false;
    const mergeId = mergeValue.id;
    const mergeLeft = mergeValue.left;
    const mergeRight = mergeValue.right;
    const mergeBytes = mergeValue.bytes;
    const mergeCount = mergeValue.count;
    if (!isIntegerInRange(mergeId, 256, 287) || mergeId !== 256 + index || !isIntegerInRange(mergeLeft, 0, mergeId - 1)
      || !isIntegerInRange(mergeRight, 0, mergeId - 1)
      || !isByteArray(mergeBytes) || !mergeBytes.length || mergeBytes.length > MAX_INPUT_BYTES * 4
      || !isIntegerInRange(mergeCount, 2, value.model.corpusBytes)) return false;
    const left = vocabulary.get(mergeLeft);
    const right = vocabulary.get(mergeRight);
    if (!left || !right || mergeBytes.length !== left.length + right.length
      || ![...left, ...right].every((byte, offset) => byte === mergeBytes[offset])) return false;
    vocabulary.set(mergeId, mergeBytes);
  }

  const inputBytes = new TextEncoder().encode(request.input).length;
  const corpusBytes = new TextEncoder().encode(request.corpus).length;
  if (!isIntegerInRange(value.inputBytes, 0, MAX_INPUT_BYTES) || value.inputBytes !== inputBytes
    || !isIntegerInRange(value.initialTokenCount, 0, MAX_INPUT_BYTES * 4) || value.initialTokenCount !== corpusBytes
    || !Array.isArray(value.steps) || value.steps.length !== value.model.stepCount
    || typeof value.inputHasFewerTokensThanBytes !== "boolean"
    || typeof value.hasSelectedContext !== "boolean") return false;
  if (!validateTokenSequence(value.tokens, request.input, MAX_INPUT_BYTES, true, vocabulary)
    || !validateTokenSequence(value.initialTokens, request.corpus, INITIAL_TRACE_PREVIEW, false, vocabulary)
    || value.initialTokens.length !== Math.min(value.initialTokenCount, INITIAL_TRACE_PREVIEW)) return false;
  if (value.inputHasFewerTokensThanBytes !== (value.tokens.length < inputBytes)) return false;

  const tokenIds = new Set(value.tokens.map((token) => token.id));
  const expectedSelected = request.selectedTokenId !== null && tokenIds.has(request.selectedTokenId)
    ? request.selectedTokenId : value.tokens[0]?.id ?? null;
  if (value.selectedTokenId !== expectedSelected
    || (value.selectedTokenId !== null && !tokenIds.has(value.selectedTokenId))
    || (value.hasSelectedContext && value.selectedTokenId === null)
    || !Array.isArray(value.contextNeighbors) || value.contextNeighbors.length > 5) return false;
  const neighborIds = new Set<number>();
  for (const neighbor of value.contextNeighbors) {
    if (!isRecord(neighbor) || !hasExactKeys(neighbor, ["id", "cosine", "dot", "euclidean", "leftNorm", "rightNorm"])
      || !isIntegerInRange(neighbor.id, 0, 287) || neighbor.id === value.selectedTokenId || neighborIds.has(neighbor.id)
      || (neighbor.id >= 256 && !vocabulary.has(neighbor.id))
      || !isFiniteInRange(neighbor.cosine, -1, 1) || !isFiniteInRange(neighbor.dot, 0, Number.MAX_VALUE)
      || !isFiniteInRange(neighbor.euclidean, 0, Number.MAX_VALUE) || !isFiniteInRange(neighbor.leftNorm, 0, Number.MAX_VALUE)
      || !isFiniteInRange(neighbor.rightNorm, 0, Number.MAX_VALUE)) return false;
    neighborIds.add(neighbor.id);
  }

  if (!isRecord(value.position) || !hasExactKeys(value.position, ["sinusoidal", "baseVector", "rotary"])
    || !Array.isArray(value.position.sinusoidal) || value.position.sinusoidal.length !== 8
    || !value.position.sinusoidal.every((entry) => isFiniteInRange(entry, -1, 1))
    || !Array.isArray(value.position.baseVector) || value.position.baseVector.length !== BASE_VECTOR.length
    || !value.position.baseVector.every((entry, index) => entry === BASE_VECTOR[index])
    || !Array.isArray(value.position.rotary) || value.position.rotary.length !== 8
    || !value.position.rotary.every((entry) => isFiniteInRange(entry, -1_000_000, 1_000_000))) return false;

  for (const [index, step] of value.steps.entries()) {
    if (!isRecord(step) || !hasExactKeys(step, ["rank", "topPairs", "beforeCompact", "afterCompact"])
      || step.rank !== index + 1
      || !Array.isArray(step.topPairs) || step.topPairs.length > 5
      || !validateCompactFrame(step.beforeCompact, request.corpus, vocabulary)
      || !validateCompactFrame(step.afterCompact, request.corpus, vocabulary)) return false;
    for (const pair of step.topPairs) {
      if (!isRecord(pair) || !hasExactKeys(pair, ["left", "right", "count"])
        || !isIntegerInRange(pair.left, 0, 287) || !isIntegerInRange(pair.right, 0, 287)
        || !vocabulary.has(pair.left) || !vocabulary.has(pair.right)
        || !isIntegerInRange(pair.count, 1, value.model.corpusBytes)) return false;
    }
  }
  return true;
}

function downloadArtifact(value: unknown) {
  const blob = new Blob([JSON.stringify(value, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "confluence-tokenizer-experiment.json";
  anchor.click();
  URL.revokeObjectURL(url);
}

export function TokenizerLab() {
  const [corpus, setCorpus] = useState(TOKENIZER_CORPUS);
  const [input, setInput] = useState("Tokens are pieces of words.");
  const [mergeCount, setMergeCount] = useState(16);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [position, setPosition] = useState(3);
  const [traceIndex, setTraceIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [prediction, setPrediction] = useState<boolean | null>(null);
  const [prefersReducedMotion, setPrefersReducedMotion] = useState(false);
  const [snapshot, setSnapshot] = useState<{
    requestKey: string;
    runId: string;
    completedAt: string;
    provenance: { algorithm: string; engine: string; worker_elapsed_ms?: number };
    result: TokenizerResult;
  } | null>(null);
  const [status, setStatus] = useState<TokenizerStatus>("idle");
  const [progress, setProgress] = useState("Preparing the bounded tokenizer worker…");
  const [error, setError] = useState("");
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  const activeRunRef = useRef<string | null>(null);
  const pendingRunTimerRef = useRef<number | null>(null);
  const runGenerationRef = useRef(0);
  const request = useMemo<TokenizerRequest>(() => ({ corpus, input, mergeCount, position, selectedTokenId: selectedId }), [corpus, input, mergeCount, position, selectedId]);
  const requestKey = useMemo(() => JSON.stringify(request), [request]);
  const result = snapshot?.requestKey === requestKey ? snapshot.result : null;
  const model = useMemo<BpeModel | null>(() => result ? {
    merges: result.model.merges,
    steps: [],
    vocabBytes: new Map([...Array.from({ length: 256 }, (_, id) => [id, [id]] as [number, number[]]), ...result.model.merges.map((merge) => [merge.id, merge.bytes] as [number, number[]])]),
    corpusBytes: result.model.corpusBytes,
  } : null, [result]);
  const tokens = result?.tokens ?? [];
  const traceLength = result?.model.stepCount ?? 0;
  const selectedStep = result?.steps[traceIndex - 1] ?? null;
  const displayedStep = selectedStep && result ? {
    rank: selectedStep.rank,
    merge: result.model.merges[traceIndex - 1]!,
    topPairs: selectedStep.topPairs,
    before: expandFrame(selectedStep.beforeCompact),
    after: expandFrame(selectedStep.afterCompact),
  } : null;
  const initialByteTokens = result?.initialTokens ?? [];
  const selectableIds = [...new Set(tokens.map((token) => token.id))];
  const effectiveSelectedId = result?.selectedTokenId ?? null;
  const neighbors = result?.contextNeighbors ?? [];
  const byteLength = result?.inputBytes ?? new TextEncoder().encode(input).length;
  const shorterThanBytes = result?.inputHasFewerTokensThanBytes ?? false;
  const sineValues = result?.position.sinusoidal ?? [];
  const rotaryValues = result?.position.rotary ?? [];
  const displayedBaseVector = result?.position.baseVector ?? BASE_VECTOR;
  const sineMax = Math.max(1, ...sineValues.map(Math.abs));

  const startRun = useCallback(() => {
    if (pendingRunTimerRef.current !== null) {
      window.clearTimeout(pendingRunTimerRef.current);
      pendingRunTimerRef.current = null;
    }
    const generation = ++runGenerationRef.current;
    if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
      "tokenizer-position": () => new Worker(new URL("./tokenizer.worker.ts", import.meta.url), { type: "module", name: "confluence-tokenizer-position" }),
    });
    const coordinator = coordinatorRef.current;
    const previousRun = activeRunRef.current;
    if (previousRun) void coordinator.cancel(previousRun);
    setStatus("running");
    setError("");
    setProgress("Starting the local tokenizer worker…");
    const run = coordinator.start<TokenizerResult>("tokenizer-position", request, (event: ExperimentEvent) => {
      if (generation !== runGenerationRef.current) return;
      if (event.type === "queued" || event.type === "progress") setProgress(event.message);
      else if (event.type === "started") setProgress("Computing byte merges, source spans, context counts, and position values locally…");
    });
    activeRunRef.current = run.runId;
    void run.promise.then(({ result: computed, provenance, completedAt }) => {
      if (generation !== runGenerationRef.current) return;
      if (!validateTokenizerResult(computed, request)) throw new Error("The tokenizer worker returned a result outside the validated output contract.");
      setSnapshot({ requestKey, runId: run.runId, completedAt, provenance, result: computed });
      setStatus("complete");
      setProgress("Local tokenizer experiment completed.");
    }).catch((cause: unknown) => {
      if (generation !== runGenerationRef.current) return;
      if (cause instanceof DOMException && cause.name === "AbortError") {
        setStatus("canceled");
        setProgress("Tokenizer calculation canceled.");
      } else {
        setStatus("error");
        setProgress("The local tokenizer worker could not complete this request.");
        setError(cause instanceof Error ? cause.message : "The bounded tokenizer could not run.");
      }
    }).finally(() => {
      if (activeRunRef.current === run.runId) activeRunRef.current = null;
    });
  }, [request, requestKey]);

  const cancelRun = useCallback(() => {
    const runId = activeRunRef.current;
    if (!runId) return;
    runGenerationRef.current++;
    activeRunRef.current = null;
    void coordinatorRef.current?.cancel(runId);
    setStatus("canceled");
    setProgress("Tokenizer calculation canceled.");
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      if (pendingRunTimerRef.current === timer) pendingRunTimerRef.current = null;
      startRun();
    }, 180);
    pendingRunTimerRef.current = timer;
    const pendingRunTimerRefAtCleanup = pendingRunTimerRef;
    const activeRunRefAtCleanup = activeRunRef;
    const runGenerationRefAtCleanup = runGenerationRef;
    const coordinatorRefAtCleanup = coordinatorRef;
    return () => {
      window.clearTimeout(timer);
      if (pendingRunTimerRefAtCleanup.current === timer) pendingRunTimerRefAtCleanup.current = null;
      const runId = activeRunRefAtCleanup.current;
      if (runId) {
        runGenerationRefAtCleanup.current++;
        activeRunRefAtCleanup.current = null;
        void coordinatorRefAtCleanup.current?.cancel(runId);
      }
    };
  }, [startRun]);

  useEffect(() => {
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setPrefersReducedMotion(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    if (!playing || prefersReducedMotion || traceLength === 0) return;
    const timer = window.setInterval(() => {
      setTraceIndex((current) => Math.min(traceLength, current + 1));
    }, 900);
    return () => window.clearInterval(timer);
  }, [playing, prefersReducedMotion, traceLength]);

  useEffect(() => {
    if (result && playing && traceIndex >= traceLength) setPlaying(false);
  }, [result, playing, traceIndex, traceLength]);

  useEffect(() => {
    if (!result) return;
    setTraceIndex((current) => Math.min(current, traceLength));
  }, [result, traceLength]);

  useEffect(() => {
    if (!playing) return;
    const pauseWhenHidden = () => {
      if (document.visibilityState === "hidden") setPlaying(false);
    };
    document.addEventListener("visibilitychange", pauseWhenHidden);
    return () => document.removeEventListener("visibilitychange", pauseWhenHidden);
  }, [playing]);

  const setPreset = (name: string) => {
    const preset = PRESETS.find((item) => item.name === name);
    if (!preset) return;
    setCorpus(preset.corpus);
    setInput(preset.input);
    setMergeCount(preset.merges);
    setTraceIndex(0);
    setPlaying(false);
    setSelectedId(null);
    setPrediction(null);
  };

  const reset = () => {
    setCorpus(TOKENIZER_CORPUS);
    setInput("Tokens are pieces of words.");
    setMergeCount(16);
    setTraceIndex(0);
    setPlaying(false);
    setSelectedId(null);
    setPosition(3);
    setPrediction(null);
  };

  const exportRun = () => {
    if (!model) return;
    downloadArtifact({
      contentVersion: TOKENIZER_EXPERIMENT_VERSION,
      mode: "deterministic local simulation",
      tokenizer: "Confluence authored byte-level BPE teaching implementation",
      corpus: { text: corpus, provenance: "Authored local teaching fixture; no pretrained vocabulary, external dataset, or model weights." },
      input,
      mergeCount,
      corpusBytes: model.corpusBytes,
      merges: model.merges,
      tokens: tokens.map(({ id, bytes, byteStart, byteEnd, start, end, byteText, isWholeUtf8 }) => ({ id, bytes, byteStart, byteEnd, utf16Start: start, utf16End: end, byteText, isWholeUtf8 })),
      position: { position, sinusoidal: sineValues, illustrativeRotaryInput: BASE_VECTOR, rotaryOutput: rotaryValues },
      run: snapshot ? { id: snapshot.runId, completedAt: snapshot.completedAt, provenance: snapshot.provenance } : null,
      limitations: ["Toy BPE merges are learned only from the displayed corpus and are not a pretrained tokenizer.", "Context vectors are tiny-corpus radius-two count vectors, not trained semantic embeddings.", "The rotary input is a hand-set query vector for formula demonstration, not a model activation."],
    });
  };

  return (
    <div className="mx-auto w-full max-w-[1240px] px-5 pb-24 pt-28 md:px-8 md:pt-32">
      <header className="max-w-4xl">
        <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-border bg-card px-3 py-1.5 text-[11px] font-medium text-muted-foreground">
          <span className="h-1.5 w-1.5 rounded-full bg-sky-500" aria-hidden="true" />
          DETERMINISTIC SIMULATION · LOCAL · NO MODEL DOWNLOAD
        </div>
        <p className="mb-3 text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Language models / tokenizer and position</p>
        <h1 className="font-display text-4xl font-semibold tracking-[-0.055em] text-foreground md:text-6xl">Text becomes a sequence of evidence.</h1>
        <p className="mt-6 max-w-3xl text-base leading-7 text-muted-foreground md:text-lg md:leading-8">Learn byte-pair merges from a small corpus, inspect the real token IDs and byte spans, then compare corpus co-occurrence counts and positional transforms. Each panel uses the same bounded, deterministic browser computation.</p>
      </header>

      <section className="mt-8 rounded-xl border border-amber-700/30 bg-amber-500/10 p-4 text-sm leading-6 text-foreground" aria-label="Tokenizer limitations">
        <strong>This is a teaching tokenizer, not a pretrained model tokenizer.</strong> The authored corpus learns a tiny merge table from scratch. Its context vectors are local co-occurrence counts, not semantic embeddings. The position panel uses a hand-set query vector to demonstrate the published rotation formula; it is not a measured model activation.
      </section>

      <section aria-labelledby="tokenizer-experiment" className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div><p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Experiment 01 · byte-level BPE</p><h2 id="tokenizer-experiment" className="mt-1 text-xl font-semibold text-foreground">Learn merges, then inspect tokenization</h2></div>
          <div className="flex flex-wrap gap-2">
            {PRESETS.map((preset) => <button key={preset.name} type="button" onClick={() => setPreset(preset.name)} className="rounded-md border border-border px-3 py-2 text-xs text-foreground hover:bg-muted">{preset.name}</button>)}
            <button type="button" onClick={reset} className="rounded-md border border-border px-3 py-2 text-xs text-foreground hover:bg-muted">Reset</button>
          </div>
        </div>
        <p className="mt-3 max-w-3xl text-sm leading-6 text-muted-foreground">Byte-pair encoding starts with UTF-8 bytes and repeatedly replaces the most frequent adjacent pair. Ties break by ascending pair IDs. More merges can reduce token count when the learned byte sequences occur in the input.</p>
        <div className="mt-4 flex flex-wrap items-center gap-3" aria-label="Local tokenizer run controls">
          <button type="button" onClick={startRun} disabled={status === "running"} className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">Run locally</button>
          <button type="button" onClick={cancelRun} disabled={status !== "running"} className="rounded-md border border-border px-4 py-2 text-sm disabled:opacity-50">Cancel run</button>
          <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress}</p>
          {error && <p className="w-full text-sm text-destructive" role="alert">{error}</p>}
          {!result && snapshot && <p className="w-full text-xs text-muted-foreground" role="status">Inputs changed; the previous result is hidden until the new worker run completes.</p>}
          {snapshot && result && <p className="w-full text-[11px] text-muted-foreground">Run {snapshot.runId} · {snapshot.provenance.engine} · worker elapsed {snapshot.provenance.worker_elapsed_ms ?? "not reported"} ms · completed {snapshot.completedAt}</p>}
        </div>

        <div className="mt-5 grid gap-4 lg:grid-cols-2">
          <div>
            <label htmlFor="bpe-corpus" className="block text-sm font-medium text-foreground">Training corpus · UTF-8 bytes {new TextEncoder().encode(corpus).length}/2,048</label>
            <textarea id="bpe-corpus" value={corpus} onChange={(event) => { setCorpus(event.target.value); setTraceIndex(0); setPlaying(false); setPrediction(null); }} maxLength={2048} rows={6} className="mt-2 w-full rounded-lg border border-border bg-background p-3 font-mono text-xs leading-5 text-foreground" aria-describedby="corpus-provenance" />
            <p id="corpus-provenance" className="mt-2 text-xs leading-5 text-muted-foreground">Provenance: Confluence-authored teaching fixture (content {TOKENIZER_EXPERIMENT_VERSION}); no external corpus, model vocabulary, or weights. Limit: 2,048 UTF-8 bytes.</p>
          </div>
          <div>
            <label htmlFor="tokenizer-input" className="block text-sm font-medium text-foreground">Text to encode · UTF-8 bytes {byteLength}/{MAX_INPUT_BYTES}</label>
            <textarea id="tokenizer-input" value={input} onChange={(event) => { setInput(event.target.value); setPlaying(false); setPrediction(null); }} maxLength={MAX_INPUT_BYTES} rows={3} className="mt-2 w-full rounded-lg border border-border bg-background p-3 font-mono text-sm leading-6 text-foreground" aria-describedby="input-hint" />
            <p id="input-hint" className="mt-2 text-xs leading-5 text-muted-foreground">The browser highlights each source code point once. If several byte tokens cover one Unicode character, its highlight indicates all overlapping token IDs; inspect the token table for each byte.</p>
            <div className="mt-4 flex items-center gap-4">
              <label htmlFor="merge-count" className="text-sm font-medium text-foreground">Learned merges: {mergeCount}</label>
              <input id="merge-count" type="range" min="0" max={MAX_MERGES} value={mergeCount} onChange={(event) => { setMergeCount(Number(event.target.value)); setTraceIndex(0); setPlaying(false); setPrediction(null); }} className="min-w-0 flex-1" />
              <span className="font-mono text-xs text-muted-foreground">0–{MAX_MERGES}</span>
            </div>
          </div>
        </div>

        {model && <>
          <div className="mt-6 rounded-xl border border-border bg-background p-4">
            <div className="flex flex-wrap items-center justify-between gap-3"><div><h3 className="font-medium text-foreground">Source text with computed token coverage</h3><p className="mt-1 text-xs text-muted-foreground">Hover a source code point for UTF-16 offsets and overlapping token IDs.</p></div><div className="font-mono text-xs text-muted-foreground">{tokens.length} tokens · {byteLength} UTF-8 bytes</div></div>
            <p className="mt-4 break-words font-mono text-sm leading-8 text-foreground" aria-label="Input text highlighted by computed token coverage">{tokenSourceView(input, tokens)}</p>
            <div className="mt-3 flex flex-wrap items-center gap-3 text-[11px] text-muted-foreground"><span>Color = first byte-token group covering a source code point</span><span className="border-b-2 border-dotted border-foreground/60">multiple byte tokens overlap</span></div>
          </div>

          <div className="mt-4 grid gap-4 md:grid-cols-3">
            <div className="rounded-xl border border-border bg-background p-4"><div className="text-[11px] uppercase tracking-wider text-muted-foreground">Vocabulary</div><div className="mt-2 font-mono text-2xl text-foreground">{256 + model.merges.length}</div><p className="mt-1 text-xs text-muted-foreground">256 byte IDs + {model.merges.length} learned merge IDs. No special tokens in this fixture.</p></div>
            <div className="rounded-xl border border-border bg-background p-4"><div className="text-[11px] uppercase tracking-wider text-muted-foreground">Mean bytes / token</div><div className="mt-2 font-mono text-2xl text-foreground">{tokens.length ? (byteLength / tokens.length).toFixed(2) : "—"}</div><p className="mt-1 text-xs text-muted-foreground">Computed from current input. This is not a general compression or model-quality score.</p></div>
            <div className="rounded-xl border border-border bg-background p-4"><div className="text-[11px] uppercase tracking-wider text-muted-foreground">Input bound</div><div className="mt-2 font-mono text-2xl text-foreground">{Math.max(0, MAX_INPUT_BYTES - byteLength)}</div><p className="mt-1 text-xs text-muted-foreground">UTF-8 bytes remaining before the 512-byte tokenizer limit.</p></div>
          </div>

          <div className="mt-5 overflow-x-auto rounded-xl border border-border">
            <table className="w-full min-w-[760px] border-collapse text-left text-xs">
              <caption className="sr-only">Actual byte-level tokens, IDs, vocabulary strings, byte spans and UTF-16 source spans</caption>
              <thead className="bg-muted/50 text-muted-foreground"><tr><th className="p-3">#</th><th className="p-3">Token ID</th><th className="p-3">Decoded bytes / vocabulary entry</th><th className="p-3">UTF-8 bytes</th><th className="p-3">Byte span</th><th className="p-3">UTF-16 source span</th><th className="p-3">UTF-8 status</th></tr></thead>
              <tbody>{tokens.map((token, index) => <tr key={`${index}-${token.id}-${token.start}`} className="border-t border-border align-top"><td className="p-3 font-mono text-muted-foreground">{index + 1}</td><td className="p-3"><button type="button" onClick={() => setSelectedId(token.id)} className="rounded border border-border px-2 py-1 font-mono text-foreground" aria-pressed={effectiveSelectedId === token.id}>ID {token.id}</button></td><td className="p-3 font-mono text-foreground">{JSON.stringify(tokenLabel(token.id, model))}</td><td className="p-3 font-mono text-muted-foreground">{hex(token.bytes)}</td><td className="p-3 font-mono text-muted-foreground">[{token.byteStart}, {token.byteEnd})</td><td className="p-3 font-mono text-muted-foreground">[{token.start}, {token.end})</td><td className="p-3 text-muted-foreground">{token.isWholeUtf8 ? "complete code point bytes" : "partial UTF-8 sequence"}</td></tr>)}</tbody>
            </table>
          </div>
          <div className="mt-4 flex flex-wrap items-center justify-end gap-3">
            {snapshot && result && status === "complete" && <div className="w-full text-xs leading-5 text-muted-foreground sm:text-right">Saving stores this corpus, input text, and complete computed trace only in this browser&apos;s local workspace. Nothing is uploaded.</div>}
            {snapshot && result && status === "complete" && <SaveGuestLabArtifactButton title="Tokenizer and position" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: snapshot.runId,
              module_id: "tokenizer-position",
              execution_mode: "live-local",
              created_at: snapshot.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: snapshot.provenance,
              config_field: "config",
              payload: { config: { ...request, contentVersion: TOKENIZER_EXPERIMENT_VERSION }, result: result as unknown as Record<string, unknown> },
            })} />}
            <button type="button" disabled={!tokens.length} onClick={exportRun} className="rounded-md border border-border px-3 py-2 text-xs text-foreground disabled:opacity-50">Export this run as JSON</button>
          </div>
        </>}
      </section>

      {model && <section aria-labelledby="merge-timeline" className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7">
        <div className="flex flex-wrap items-start justify-between gap-4"><div><p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Experiment 02 · BPE mechanics</p><h2 id="merge-timeline" className="mt-1 text-xl font-semibold text-foreground">Step through actual merge evidence</h2></div><div className="flex flex-wrap gap-2"><button type="button" onClick={() => { setPlaying(false); setTraceIndex((current) => Math.max(0, current - 1)); }} disabled={traceIndex === 0} className="rounded-md border border-border px-3 py-2 text-xs disabled:opacity-40">Previous</button><button type="button" onClick={() => { if (prefersReducedMotion) { setTraceIndex((current) => Math.min(traceLength, current + 1)); return; } setPlaying((current) => !current); }} disabled={traceLength === 0} className="rounded-md border border-border px-3 py-2 text-xs disabled:opacity-40">{prefersReducedMotion ? "Next merge" : playing ? "Pause" : "Play"}</button><button type="button" onClick={() => { setPlaying(false); setTraceIndex((current) => Math.min(traceLength, current + 1)); }} disabled={traceIndex >= traceLength} className="rounded-md border border-border px-3 py-2 text-xs disabled:opacity-40">Next</button></div></div>
        {prefersReducedMotion && <p className="mt-3 text-xs text-muted-foreground">Reduced motion is enabled; use Next merge to advance the computed sequence.</p>}
        <label htmlFor="merge-step" className="mt-5 block text-sm font-medium text-foreground">Merge step {traceIndex}/{traceLength}</label>
        <input id="merge-step" type="range" min="0" max={traceLength} value={Math.min(traceIndex, traceLength)} onChange={(event) => { setPlaying(false); setTraceIndex(Number(event.target.value)); }} className="mt-2 w-full" />
        {displayedStep ? <div className="mt-4 grid gap-4 lg:grid-cols-[minmax(0,1fr)_18rem]"><div className="rounded-xl border border-border bg-background p-4"><p className="text-xs text-muted-foreground">Step {displayedStep.rank} merges pair ({displayedStep.merge.left}, {displayedStep.merge.right}) into token ID {displayedStep.merge.id}; observed {displayedStep.merge.count} times in the current corpus.</p><div className="mt-4 grid gap-4 sm:grid-cols-2"><div><h3 className="text-xs font-medium text-muted-foreground">Before</h3><p className="mt-2 break-all font-mono text-xs leading-7">{displayedStep.before.map((token, index) => <span key={`${token.start}-${token.end}-${index}`} className="mr-1 inline-flex rounded border border-border px-1.5 py-0.5">{tokenLabel(token.id, model)}<sup className="ml-1 text-[9px] text-muted-foreground">{token.id}</sup></span>)}</p></div><div><h3 className="text-xs font-medium text-muted-foreground">After</h3><p className="mt-2 break-all font-mono text-xs leading-7">{displayedStep.after.map((token, index) => <span key={`${token.start}-${token.end}-${index}`} className="mr-1 inline-flex rounded border border-sky-500/60 bg-sky-500/10 px-1.5 py-0.5">{tokenLabel(token.id, model)}<sup className="ml-1 text-[9px] text-muted-foreground">{token.id}</sup></span>)}</p></div></div></div><div className="rounded-xl border border-border bg-background p-4"><h3 className="text-xs font-medium text-muted-foreground">Most frequent adjacent pairs before merge</h3><ol className="mt-2 space-y-2">{displayedStep.topPairs.map((pair, index) => <li key={`${pair.left}-${pair.right}`} className="flex justify-between gap-2 font-mono text-xs"><span>{index + 1}. ({pair.left}, {pair.right})</span><span>{pair.count}</span></li>)}</ol><p className="mt-3 text-[11px] leading-5 text-muted-foreground">Ties use ascending pair IDs, making the sequence deterministic.</p></div></div> : <div className="mt-4 rounded-lg border border-border bg-background p-4"><p className="text-sm text-muted-foreground">Initial state: {result?.initialTokenCount ?? 0} original byte tokens. The current merge limit produced {traceLength} learned steps.</p><p className="mt-3 break-all font-mono text-xs leading-7">{initialByteTokens.slice(0, INITIAL_TRACE_PREVIEW).map((token, index) => <span key={`${token.byteStart}-${index}`} className="mr-1 inline-flex rounded border border-border px-1.5 py-0.5">{tokenLabel(token.id, model)}<sup className="ml-1 text-[9px] text-muted-foreground">{token.id}</sup></span>)}{(result?.initialTokenCount ?? 0) > INITIAL_TRACE_PREVIEW && <span className="text-muted-foreground">… {(result?.initialTokenCount ?? 0) - INITIAL_TRACE_PREVIEW} more byte tokens</span>}</p></div>}
        <p className="mt-3 text-xs leading-5 text-muted-foreground">The timeline replays the selected model&apos;s stored pair counts and before/after byte-token sequence. It is a transparent toy algorithm run, not a pretrained tokenizer&apos;s private merge history.</p>
      </section>}

      {model && <section aria-labelledby="context-vectors" className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7">
        <div><p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Experiment 03 · co-occurrence vectors</p><h2 id="context-vectors" className="mt-1 text-xl font-semibold text-foreground">Inspect local context statistics</h2><p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">Vectors count token IDs within two positions of each occurrence in the displayed corpus. They are sparse frequency vectors, not trainable embeddings or semantic representations.</p></div>
        <div className="mt-4 grid gap-4 lg:grid-cols-[minmax(12rem,0.55fr)_minmax(0,1fr)]">
          <div className="rounded-xl border border-border bg-background p-4"><label htmlFor="context-token" className="block text-sm font-medium text-foreground">Selected input token</label><select id="context-token" value={effectiveSelectedId ?? ""} onChange={(event) => setSelectedId(Number(event.target.value))} className="mt-2 w-full rounded-md border border-border bg-background px-3 py-2 text-sm text-foreground">{selectableIds.map((id) => <option key={id} value={id}>ID {id} · {JSON.stringify(tokenLabel(id, model))}</option>)}</select><p className="mt-2 text-xs text-muted-foreground">Click a token ID in the table to select it here.</p></div>
          {result?.hasSelectedContext ? <div className="rounded-xl border border-border bg-background p-4"><h3 className="text-sm font-medium text-foreground">Nearest observed context vectors</h3>{neighbors.length ? <div className="mt-3 space-y-2">{neighbors.map((neighbor) => <div key={neighbor.id} className="flex flex-wrap items-center justify-between gap-2 border-t border-border pt-2 text-xs"><span className="font-mono text-foreground">ID {neighbor.id} · {JSON.stringify(tokenLabel(neighbor.id, model))}</span><span className="font-mono text-muted-foreground">cos {neighbor.cosine.toFixed(3)} · dot {neighbor.dot.toFixed(2)} · L2 {neighbor.euclidean.toFixed(2)} · norms {neighbor.leftNorm.toFixed(2)}/{neighbor.rightNorm.toFixed(2)}</span></div>)}</div> : <p className="mt-3 text-xs text-muted-foreground">This token has no other observed context vector to compare.</p>}</div> : <div className="rounded-xl border border-border bg-background p-4 text-sm text-muted-foreground">This selected token has no observed context vector in the current corpus.</div>}
        </div>
        <details className="mt-4 rounded-lg border border-border bg-background p-4"><summary className="cursor-pointer text-sm font-medium text-foreground">What the similarity numbers mean</summary><p className="mt-2 text-xs leading-5 text-muted-foreground">Cosine compares direction, dot product combines direction and magnitude, and Euclidean distance measures absolute count differences. All are computed from a tiny corpus and can change when the corpus or merge count changes; none establishes semantic similarity.</p></details>
      </section>}

      <section aria-labelledby="position-panel" className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7">
        <div><p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Experiment 04 · position information</p><h2 id="position-panel" className="mt-1 text-xl font-semibold text-foreground">Change position, inspect the transform</h2><p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">Position encodings add order information. Compare the exact sinusoidal formula and a rotary pair transform on a fixed, hand-set 8D query vector.</p></div>
        <div className="mt-4 grid gap-5 lg:grid-cols-[minmax(14rem,0.55fr)_minmax(0,1fr)]">
          <div className="rounded-xl border border-border bg-background p-4"><label htmlFor="position-value" className="block text-sm font-medium text-foreground">Position index: {position}</label><input id="position-value" type="range" min="0" max="24" value={position} onChange={(event) => setPosition(Number(event.target.value))} className="mt-3 w-full" /><p className="mt-3 text-xs leading-5 text-muted-foreground">Sinusoidal encoding pairs use sin(position / 10000^(2i/d)) and cos(position / 10000^(2i/d)).</p><p className="mt-2 text-xs leading-5 text-muted-foreground">The RoPE row rotates each 2D pair of the fixed vector by position × 10000^(-2i/d).</p></div>
          <div className="overflow-x-auto rounded-xl border border-border bg-background"><table className="w-full min-w-[650px] text-left text-xs"><caption className="sr-only">Computed sinusoidal position values and rotary transformed vector entries</caption><thead className="bg-muted/50 text-muted-foreground"><tr><th className="p-3">Dimension</th><th className="p-3">Sinusoidal value</th><th className="p-3">Input pair</th><th className="p-3">RoPE output</th><th className="p-3">Sine bar</th></tr></thead><tbody>{sineValues.map((value, index) => <tr key={index} className="border-t border-border"><td className="p-3 font-mono">{index}</td><td className="p-3 font-mono">{value.toFixed(6)}</td><td className="p-3 font-mono">{displayedBaseVector[index].toFixed(2)}</td><td className="p-3 font-mono">{rotaryValues[index].toFixed(6)}</td><td className="p-3"><div className="h-3 w-full rounded bg-muted"><div className="h-3 rounded bg-sky-500" style={{ width: `${Math.abs(value / sineMax) * 100}%`, opacity: value >= 0 ? 0.8 : 0.4 }} title={`sinusoidal component ${value.toFixed(6)}; sign shown by opacity`} /></div></td></tr>)}</tbody></table></div>
        </div>
        <p className="mt-3 text-xs text-muted-foreground">Input vector provenance: explicitly authored teaching values, not an embedding or model activation. The transform math is live; the example does not claim a model-specific position implementation.</p>
      </section>

      <section aria-labelledby="prediction-challenge" className="mt-8 rounded-xl border border-border bg-card p-5 md:p-7">
        <p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Try it · computed challenge</p><h2 id="prediction-challenge" className="mt-1 text-xl font-semibold text-foreground">Will the current input use fewer tokens than UTF-8 bytes?</h2><p className="mt-2 text-sm text-muted-foreground">Predict first, then compare against the tokenizer result above ({tokens.length} tokens for {byteLength} bytes).</p>
        <div className="mt-4 flex flex-wrap gap-2"><button type="button" onClick={() => setPrediction(true)} disabled={!model || !input} aria-pressed={prediction === true} className="rounded-md border border-border px-4 py-2 text-sm disabled:opacity-40">Yes, fewer tokens</button><button type="button" onClick={() => setPrediction(false)} disabled={!model || !input} aria-pressed={prediction === false} className="rounded-md border border-border px-4 py-2 text-sm disabled:opacity-40">No, at least as many</button>{prediction !== null && <p className="self-center text-sm text-foreground" role="status">{prediction === shorterThanBytes ? "Correct prediction." : "Not this time."} The computed result is {shorterThanBytes ? "fewer" : "at least as many"} tokens than bytes.</p>}</div>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-background p-5 text-xs leading-6 text-muted-foreground">
        <h2 className="text-sm font-medium text-foreground">Method, provenance and sources</h2>
        <p className="mt-2">Content version {TOKENIZER_EXPERIMENT_VERSION} · reviewed 2026-11-29 · tokenizer runtime: dedicated local JavaScript worker · no network/model download · max input 512 UTF-8 bytes · max learned merges {MAX_MERGES} · fixed corpus at most 2,048 UTF-8 bytes.</p>
        <ul className="mt-2 list-disc space-y-1 pl-5"><li>Sennrich, Haddow &amp; Birch (2016), <a className="underline" href="https://aclanthology.org/P16-1162/" target="_blank" rel="noreferrer">Neural Machine Translation of Rare Words with Subword Units</a>.</li><li>Vaswani et al. (2017), <a className="underline" href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noreferrer">Attention Is All You Need</a>, sinusoidal position functions.</li><li>Su et al. (2021), <a className="underline" href="https://arxiv.org/abs/2104.09864" target="_blank" rel="noreferrer">RoFormer: Enhanced Transformer with Rotary Position Embedding</a>.</li><li><a className="underline" href="https://developer.mozilla.org/en-US/docs/Web/API/TextEncoder" target="_blank" rel="noreferrer">MDN TextEncoder</a> documents the browser UTF-8 encoder used for byte evidence.</li></ul>
      </section>
    </div>
  );
}
