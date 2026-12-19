"use client";

import { useEffect, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { checks } from "@/components/bench/checks";
import { experiments } from "@/components/bench/experiments";
import { lessons } from "@/components/bench/lessons";
import { guides } from "./guides";
import { deepDives } from "./deep-dives";
import { supplementalLessons } from "./supplemental-lessons";
import "./curriculum.css";

type Props = { id: string; controlValue?: number; baselineValue?: number };
const format = (value: number) => Number.isFinite(value) ? String(+value.toFixed(4)) : "Undefined";

export function LabCurriculum({ id, controlValue, baselineValue }: Props) {
  const lesson = lessons.find((entry) => entry.id === id) ?? supplementalLessons[id];
  const guide = guides[id];
  const deepDive = deepDives[id];
  const experiment = experiments[id];
  const [localValue, setLocalValue] = useState(experiment?.start ?? 0);
  const [baseline, setBaseline] = useState(experiment?.start ?? 0);
  useEffect(() => {
    setLocalValue(experiment?.start ?? 0);
    setBaseline(experiment?.start ?? 0);
  }, [experiment]);
  if (!guide || !lesson) return null;
  const value = controlValue ?? localValue;
  const base = baselineValue ?? baseline;
  const current = experiment?.change(value);
  const reference = experiment?.change(base);
  const math = katex.renderToString(guide.math.tex, { displayMode: true, throwOnError: false, strict: "warn" });
  const [differentCase, expected, explanation] = checks[id] ?? [];
  const sections = [
    ["purpose", "Purpose"], ["foundations", "Foundations"], ["theory", "Mechanism"], ["inquiry", "Research notebook"],
    ["mathematics", "Mathematics"], ["example", "Worked example"],
    ["experiments", "Experiments"], ["implementation", "Implementation"],
    ["assessment", "Assessment"], ["reading", "Further reading"],
  ];
  return (
    <article id={`curriculum-${id}`} className="curriculum" aria-labelledby={`curriculum-title-${id}`}>
      <header className="curriculum-head">
        <p className="curriculum-kicker">Field guide / {lesson.group}</p>
        <h2 id={`curriculum-title-${id}`}>{lesson.title}: theory and practice</h2>
        <p>{lesson.question} Work through the derivation, test the prediction, and reproduce the calculation in code.</p>
        <nav aria-label={`${lesson.title} guide sections`}>
          {sections.map(([anchor, label]) => <a key={anchor} href={`#${id}-${anchor}`}>{label}</a>)}
        </nav>
      </header>

      <section id={`${id}-purpose`} className="curriculum-section">
        <span className="curriculum-index">01</span><div><h3>Introduction and motivation</h3><p>{lesson.context}</p><p>{guide.aim}</p></div>
      </section>
      <section id={`${id}-foundations`} className="curriculum-section">
        <span className="curriculum-index">02</span><div><h3>Prerequisites and foundations</h3><ul>{guide.prerequisites.map((item) => <li key={item}>{item}</li>)}</ul></div>
      </section>
      <section id={`${id}-theory`} className="curriculum-section">
        <span className="curriculum-index">03</span><div><h3>How the mechanism works</h3><p>{lesson.method}</p>{guide.mechanism.map((item) => <p key={item}>{item}</p>)}</div>
      </section>
      {deepDive && <section id={`${id}-inquiry`} className="curriculum-section curriculum-inquiry">
        <span className="curriculum-index">↳</span><div><h3>Research notebook</h3>
          <p>Use these notes to connect the controlled experiment to the mathematical claim and its practical boundary.</p>
          <details><summary>Inspect the experiment</summary><p>{deepDive.investigation}</p></details>
          <details><summary>Reason through the result</summary><p>{deepDive.reasoning}</p></details>
          <details><summary>Extend and challenge the model</summary><p>{deepDive.extension}</p></details>
        </div>
      </section>}
      <section id={`${id}-mathematics`} className="curriculum-section">
        <span className="curriculum-index">04</span><div><h3>Mathematical model</h3><div className="curriculum-equation" aria-label={guide.math.tex} dangerouslySetInnerHTML={{ __html: math }} /><p className="curriculum-symbols">{guide.math.symbols}</p><details><summary>Derive the equation step by step</summary><p>{guide.math.derivation}</p></details></div>
      </section>
      <section id={`${id}-example`} className="curriculum-section">
        <span className="curriculum-index">05</span><div><h3>Worked numerical example</h3><p>{lesson.example}</p><p>{guide.worked}</p><p className="curriculum-note">Interpretation: {guide.visual}</p></div>
      </section>
      <section id={`${id}-experiments`} className="curriculum-section">
        <span className="curriculum-index">06</span><div>
          <h3>Interactive experiments and interpretation</h3>
          <p>{lesson.tryIt}</p>
          <ol className="curriculum-trials">{guide.trials.map((trial) => <li key={trial}>{trial}</li>)}</ol>
          {experiment && current && reference && <div className="curriculum-live" aria-live="polite">
            <div><span className="curriculum-live-label">Control in the equation</span><strong>{experiment.control}: {format(value)}{experiment.unit}</strong></div>
            {controlValue === undefined && <div className="curriculum-live-control"><input type="range" aria-label={`${experiment.control} for the field guide`} min={experiment.min} max={experiment.max} step={experiment.step} value={localValue} onChange={(event) => setLocalValue(Number(event.target.value))} /><button type="button" onClick={() => setBaseline(localValue)}>Pin baseline</button></div>}
            <dl>{[experiment.result, experiment.other].map((label, index) => <div key={label}><dt>{label}</dt><dd>{format(current[index])} <small>baseline {format(reference[index])}</small></dd></div>)}</dl>
            <p className="curriculum-live-caption">These numbers use the same calculation as the Lab Bench. Change one setting at a time; the full workbench may include additional data and model controls.</p>
          </div>}
          <p>{lesson.transfer}</p>
        </div>
      </section>
      <section id={`${id}-implementation`} className="curriculum-section">
        <span className="curriculum-index">07</span><div><h3>Implementation and computational cost</h3><ol>{guide.algorithm.map((step) => <li key={step}>{step}</li>)}</ol><pre><code>{guide.python}</code></pre><p>{guide.cost}</p></div>
      </section>
      <section className="curriculum-section">
        <span className="curriculum-index">08</span><div><h3>Limits and common mistakes</h3><p>{lesson.pitfall}</p><ul>{guide.limitations.map((item) => <li key={item}>{item}</li>)}</ul></div>
      </section>
      <section id={`${id}-assessment`} className="curriculum-section">
        <span className="curriculum-index">09</span><div><h3>Exercises and assessment</h3>
          <div className="curriculum-question"><strong>Prediction challenge</strong><p>{lesson.challenge}</p><details><summary>Hint and solution</summary><p>{lesson.answer}</p></details></div>
          {differentCase && <div className="curriculum-question"><strong>Numerical transfer</strong><p>{differentCase}</p><details><summary>Hint and solution</summary><p>{expected}. {explanation}</p></details></div>}
          {guide.questions.map((question) => <div className="curriculum-question" key={question.prompt}><strong>{question.prompt}</strong><details><summary>Hint</summary><p>{question.hint}</p><details><summary>Detailed solution</summary><p>{question.solution}</p></details></details></div>)}
          <div className="curriculum-question"><strong>Practical assignment</strong><p>{guide.trials[1]} Record your baseline, one controlled change, and a short explanation of the result.</p></div>
        </div>
      </section>
      <section id={`${id}-reading`} className="curriculum-section">
        <span className="curriculum-index">10</span><div><h3>Summary and further reading</h3><p>{guide.takeaway}</p><p className="curriculum-equation-caption">Core equation: {lesson.equation}</p><p>Continue with {guide.connections.map((next, index) => <span key={next}>{index ? ", " : ""}<a href={`/labs/study/${next}`}>{lessons.find((item) => item.id === next)?.title ?? next}</a></span>)}.</p><ul>{guide.reading.map((source) => <li key={source.href}><a href={source.href} target="_blank" rel="noreferrer">{source.label} ↗</a></li>)}</ul></div>
      </section>
    </article>
  );
}
