"use client";
// Lab bench sections: algorithms from scratch + theory & maths.
// Both sections are always visible in the catalog (no hidden tabs);
// selecting a card opens its guided walkthrough below the section header.
import { useState } from "react";
import { algorithmGuides, type AlgorithmGuide } from "./algorithms";
import { theoryEntries, type TheoryEntry } from "./theory";

function AlgorithmDetail({ guide }: { guide: AlgorithmGuide }) {
  return (
    <div className="benchTrackDetail">
      <p>
        <span className="benchMono">{guide.family}</span>
      </p>
      <p>
        <b>Goal:</b> {guide.goal}
      </p>
      <p>
        <b>Work with:</b> {guide.data}
      </p>
      <h3>Implementation steps — follow in order</h3>
      <ol className="benchSteps">
        {guide.steps.map((step, i) => (
          <li key={step.title} className="benchStep">
            <span className="benchStepNum" aria-hidden="true">
              {i + 1}
            </span>
            <div>
              <h4>{step.title}</h4>
              <p>{step.explain}</p>
              {step.code && (
                <>
                  <p className="benchCodeLabel">Write this</p>
                  <pre className="benchTrackPre">
                    <code>{step.code}</code>
                  </pre>
                </>
              )}
              {step.check && (
                <p className="benchAside">
                  <b>Checkpoint:</b> {step.check}
                </p>
              )}
            </div>
          </li>
        ))}
      </ol>
      <p>
        <b>Cost:</b> {guide.complexity}
      </p>
      <h3>Failure modes — what to watch for</h3>
      <ul>
        {guide.failureModes.map((f) => (
          <li key={f}>{f}</li>
        ))}
      </ul>
      <p className="benchAside">{guide.tryNext}</p>
    </div>
  );
}

function TheoryDetail({ entry }: { entry: TheoryEntry }) {
  const [revealed, setRevealed] = useState(false);
  return (
    <div className="benchTrackDetail">
      <p>
        <span className="benchMono">The situation</span>
      </p>
      <p>{entry.setting}</p>
      <p>
        <b>{entry.question}</b>
      </p>
      <h3>Derivation, step by step</h3>
      <ol>
        {entry.derivation.map((line, i) => (
          <li key={line}>
            <b>{i + 1}.</b> {line}
          </li>
        ))}
      </ol>
      <h3>Worked example with numbers</h3>
      <p>{entry.workedExample}</p>
      <h3>Where it breaks</h3>
      <ul>
        {entry.edgeCases.map((edge) => (
          <li key={edge}>{edge}</li>
        ))}
      </ul>
      <h3>Check yourself</h3>
      <p>{entry.checkQuestion}</p>
      <button className="benchLink" onClick={() => setRevealed(!revealed)}>
        {revealed ? "Hide answer" : "Show answer"}
      </button>
      {revealed && <p role="status">{entry.checkAnswer}</p>}
      <p className="benchAside">{entry.connectsTo}</p>
    </div>
  );
}

export function BenchTracks() {
  const [selectedAlgo, setSelectedAlgo] = useState<string | null>(null);
  const [selectedTheory, setSelectedTheory] = useState<string | null>(null);
  const guide = algorithmGuides.find((g) => g.id === selectedAlgo);
  const entry = theoryEntries.find((t) => t.id === selectedTheory);
  return (
    <>
      <section className="benchShelf benchTracks" aria-label="Algorithms from scratch">
        <div className="benchMono">Build it yourself · step by step</div>
        <h2>
          Algorithms from <em>scratch.</em>
        </h2>
        <p>
          Each algorithm below is a numbered build: the idea, the exact update rule to write, and a
          checkpoint telling you what correct code should do. Pick one and follow the steps in order —
          every core implementation behind these guides is exercised by the bench test suite.
        </p>
        {!guide && (
          <div className="benchTrackGrid">
            {algorithmGuides.map((g, i) => (
              <button
                key={g.id}
                className="benchTrackCardBig"
                onClick={() => {
                  setSelectedAlgo(g.id);
                  setSelectedTheory(null);
                }}
              >
                <span className="benchMono">
                  {i + 1} · {g.family}
                </span>
                <b>{g.title}</b>
                <span>{g.goal}</span>
                <span className="benchSub">
                  {g.steps.length} implementation steps · failure modes included
                </span>
                <span className="benchLink">Start building →</span>
              </button>
            ))}
          </div>
        )}
        {guide && (
          <>
            <button className="benchLink" onClick={() => setSelectedAlgo(null)}>
              ← All algorithms
            </button>
            <h3>{guide.title}</h3>
            <AlgorithmDetail guide={guide} />
          </>
        )}
      </section>

      <section className="benchShelf benchTracks" aria-label="Theory and maths">
        <div className="benchMono">Derive it from a situation</div>
        <h2>
          Theory &amp; <em>maths.</em>
        </h2>
        <p>
          No generic definitions: every reading starts in a concrete place — a screening clinic, a
          bakery queue, two tank sensors — then derives the formula, works the numbers, and names
          exactly where the reasoning breaks.
        </p>
        {!entry && (
          <div className="benchTrackGrid">
            {theoryEntries.map((t, i) => (
              <button
                key={t.id}
                className="benchTrackCardBig"
                onClick={() => {
                  setSelectedTheory(t.id);
                  setSelectedAlgo(null);
                }}
              >
                <span className="benchMono">{i + 1} · Theory &amp; maths</span>
                <b>{t.title}</b>
                <span>{t.question}</span>
                <span className="benchSub">
                  {t.derivation.length} derivation steps · worked example · check question
                </span>
                <span className="benchLink">Read and derive →</span>
              </button>
            ))}
          </div>
        )}
        {entry && (
          <>
            <button className="benchLink" onClick={() => setSelectedTheory(null)}>
              ← All readings
            </button>
            <h3>{entry.title}</h3>
            <TheoryDetail entry={entry} />
          </>
        )}
      </section>
    </>
  );
}
