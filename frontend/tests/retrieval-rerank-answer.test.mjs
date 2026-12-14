import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { buildChunkIndex, searchBM25 } from "@confluence/retrieval-core/core";
import { corpus, guidedQueries } from "@confluence/retrieval-core/corpus";
import {
  composeExtractiveAnswer,
  evaluateReranking,
  rerankCandidates,
} from "@confluence/retrieval-core/rerank-answer";

const chunks = buildChunkIndex(corpus);
const documentsById = new Map(corpus.map((d) => [d.id, d]));

test("reranker preserves BM25 rows with complete feature breakdowns and stable ranks", () => {
  const guided = guidedQueries[0];
  const bm25 = searchBM25(chunks, guided.query, { topK: 6 });
  const reranked = rerankCandidates(bm25.results, guided.query, { topK: 6 });
  assert.equal(reranked.method.name, "deterministic-lexical-reranker-v1");
  assert.match(reranked.method.description, /not a neural cross-encoder/iu);
  assert.equal(reranked.rows.length, bm25.results.length);
  const scores = reranked.rows.map((r) => r.rerankScore);
  assert.deepEqual(scores, [...scores].sort((a, b) => b - a));
  assert.deepEqual(reranked.rows.map((r) => r.rankAfter), reranked.rows.map((_, i) => i + 1));
  for (const row of reranked.rows) {
    assert.ok(row.coverage >= 0 && row.coverage <= 1);
    assert.ok(row.proximity >= 0 && row.proximity <= 1);
    assert.equal(typeof row.phraseMatch, "boolean");
    assert.ok(row.rankBefore >= 1);
  }
  // Top candidate for the overlap query is the chunking document.
  assert.equal(reranked.rows[0].chunk.documentId, "chunking");
});

test("extractive answers cite verbatim spans at exact document offsets", () => {
  for (const guided of guidedQueries) {
    const bm25 = searchBM25(chunks, guided.query, { topK: 6 });
    const reranked = rerankCandidates(bm25.results, guided.query, { topK: 6 });
    const answer = composeExtractiveAnswer(reranked.rows, guided.query);
    assert.equal(answer.status, "answered-extractive", guided.id);
    assert.ok(answer.citations.length >= 1);
    for (const citation of answer.citations) {
      const document = documentsById.get(citation.documentId);
      assert.ok(document, `citation document ${citation.documentId} exists`);
      const slice = document.content.slice(citation.start, citation.end);
      assert.equal(slice, citation.sentence, `citation [${citation.index}] must be verbatim at its offsets`);
      assert.ok(answer.answer.includes(`[${citation.index}]`));
    }
  }
});

test("composer refuses weak evidence instead of inventing an answer", () => {
  const query = "quantum chromodynamics lattice gauge theory";
  const bm25 = searchBM25(chunks, query, { topK: 4 });
  const reranked = rerankCandidates(bm25.results, query, { topK: 4 });
  const answer = composeExtractiveAnswer(reranked.rows, query);
  assert.equal(answer.status, "insufficient-evidence");
  assert.equal(answer.answer, null);
  assert.deepEqual(answer.citations, []);
  assert.match(answer.reason, /refusing|covers only/u);
});

test("reranking metrics use the labeled fixture ground truth honestly", () => {
  const guided = guidedQueries.find((q) => q.id === "split-evidence");
  const bm25 = searchBM25(chunks, guided.query, { topK: 6 });
  const reranked = rerankCandidates(bm25.results, guided.query, { topK: 6 });
  const evaluation = evaluateReranking(bm25.results, reranked.rows, guided.relevantDocumentIds, 3);
  assert.equal(evaluation.before.relevantTotal, 3);
  assert.ok(evaluation.before.recallAtK >= 0 && evaluation.after.recallAtK >= 0);
  // Deterministic: reranking twice yields identical ranks.
  const again = rerankCandidates(bm25.results, guided.query, { topK: 6 });
  assert.deepEqual(again.rows.map((r) => r.chunk.id), reranked.rows.map((r) => r.chunk.id));
});

test("invalid rerank/answer inputs reject", () => {
  assert.throws(() => rerankCandidates("nope", "query"), /candidate array/);
  assert.throws(() => rerankCandidates([], "query", { topK: 0 }), /top-k/);
  assert.throws(() => composeExtractiveAnswer([], "query", { maxSentences: 99 }), /Sentence limit/);
  assert.throws(() => composeExtractiveAnswer([], "query", { minCoverage: 2 }), /Minimum coverage/);
});

test("retrieval lab mounts the rerank/answer section with honest method copy", () => {
  const section = fs.readFileSync(new URL("../src/components/retrieval/RerankAnswerSection.tsx", import.meta.url), "utf8");
  const lab = fs.readFileSync(new URL("../src/components/retrieval/RetrievalLab.tsx", import.meta.url), "utf8");
  assert.match(lab, /RerankAnswerSection/u);
  assert.match(section, /rerankCandidates/u);
  assert.match(section, /composeExtractiveAnswer/u);
  assert.match(section, /No neural cross-encoder and no generative model/u);
  assert.doesNotMatch(section, /fetch\(/u);
});
