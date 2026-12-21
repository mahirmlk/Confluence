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
import { WORKBOOK } from "./lab-workbook";
import "./curriculum.css";

type Props = { id: string; controlValue?: number; baselineValue?: number };
const format = (value: number) => Number.isFinite(value) ? String(+value.toFixed(4)) : "Undefined";

export function LabCurriculum({ id, controlValue, baselineValue }: Props) {
  const lesson = lessons.find((entry) => entry.id === id) ?? supplementalLessons[id];
  const guide = guides[id];
  const workbook = WORKBOOK[id];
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
  const targetValues = experiment?.change(experiment.target);
  const math = katex.renderToString(guide.math.tex, { displayMode: true, throwOnError: false, strict: "warn" });
  const [differentCase, expected, explanation] = checks[id] ?? [];
  const sections = [
    ["purpose", "Why it matters"], ["foundations", "Before you start"], ["theory", "How it works"], ["inquiry", "Notebook"],
    ["mathematics", "The equation"], ["example", "Worked example"],
    ["experiments", "Try it"], ["implementation", "Code"],
    ["assessment", "Practice"], ["reading", "Next steps"],
  ];
  return (
    <article id={`curriculum-${id}`} className="curriculum" aria-labelledby={`curriculum-title-${id}`}>
      <header className="curriculum-head">
        <p className="curriculum-kicker">{lesson.group}</p>
        <h2 id={`curriculum-title-${id}`}>{lesson.title}</h2>
        <p>{lesson.question}</p>
        <nav aria-label={`${lesson.title} guide sections`}>
          {sections.filter(([anchor]) => anchor !== "inquiry" || deepDive).map(([anchor, label]) => <a key={anchor} href={`#${id}-${anchor}`}>{label}</a>)}
        </nav>
      </header>

      <section id={`${id}-purpose`} className="curriculum-section">
        <div><h3>Why it matters</h3><p>{lesson.context}</p><p>{guide.aim}</p></div>
      </section>
      <section id={`${id}-foundations`} className="curriculum-section">
        <div><h3>Before you start</h3><ul>{guide.prerequisites.map((item) => <li key={item}>{item}</li>)}</ul></div>
      </section>
      <section id={`${id}-theory`} className="curriculum-section">
        <div><h3>How it works</h3><p>{lesson.method}</p>{guide.mechanism.map((item) => <p key={item}>{item}</p>)}</div>
      </section>
      {deepDive && <section id={`${id}-inquiry`} className="curriculum-section curriculum-inquiry">
        <div><h3>Notebook</h3>
          <details open><summary>Inspect the experiment</summary><p>{deepDive.investigation}</p></details>
          <details><summary>Reason through the result</summary><p>{deepDive.reasoning}</p></details>
          <details><summary>Extend and challenge the model</summary><p>{deepDive.extension}</p></details>
        </div>
      </section>}
      <section id={`${id}-mathematics`} className="curriculum-section">
        <div><h3>The equation</h3><div className="curriculum-equation" aria-label={guide.math.tex} dangerouslySetInnerHTML={{ __html: math }} /><p className="curriculum-symbols">{guide.math.symbols}</p><details><summary>Derivation, step by step</summary><p>{guide.math.derivation}</p></details></div>
      </section>
      <section id={`${id}-example`} className="curriculum-section">
        <div><h3>Worked example</h3><p>{lesson.example}</p><p>{guide.worked}</p><p className="curriculum-note">What to notice: {guide.visual}</p></div>
      </section>
      <section id={`${id}-experiments`} className="curriculum-section">
        <div>
          <h3>Try it</h3>
          <p>{lesson.tryIt}</p>
          <ol className="curriculum-trials">{guide.trials.map((trial) => <li key={trial}>{trial}</li>)}</ol>
          {experiment && current && reference && targetValues && <div className="curriculum-live" aria-live="polite">
            <div><span className="curriculum-live-label">Control in the equation</span><strong>{experiment.control}: {format(value)}{experiment.unit}</strong></div>
            {controlValue === undefined && <div className="curriculum-live-control"><input type="range" aria-label={`${experiment.control} for the field guide`} min={experiment.min} max={experiment.max} step={experiment.step} value={localValue} onChange={(event) => setLocalValue(Number(event.target.value))} /><button type="button" onClick={() => setBaseline(localValue)}>Pin baseline</button></div>}
            <dl>{[experiment.result, experiment.other].map((label, index) => <div key={label}><dt>{label}</dt><dd>{format(current[index])} <small>baseline {format(reference[index])}</small></dd></div>)}</dl>
            <p className="curriculum-live-caption">
              Target setting to find: {experiment.control} = {format(experiment.target)}{experiment.unit}, where {experiment.result.toLowerCase()} = {format(targetValues[0])} and {experiment.other.toLowerCase()} = {format(targetValues[1])}. Same calculation as the Lab Bench dial above.
            </p>
          </div>}
          <p>{lesson.transfer}</p>
        </div>
      </section>
      <section id={`${id}-implementation`} className="curriculum-section">
        <div><h3>Code</h3><p>{guide.cost}</p><ol>{guide.algorithm.map((step) => <li key={step}>{step}</li>)}</ol><details><summary>Short version</summary><pre><code>{guide.python}</code></pre></details>
          {workbook && <div id={`${id}-scratch`}>
            <h4>Build it from scratch: {workbook.scratchTitle}</h4>
            <p>{workbook.scratchIntro} Run it as shown. It prints: <code>{workbook.scratchExpected}</code></p>
            <ol>{workbook.scratchSteps.map((step) => <li key={step}>{step}</li>)}</ol>
            <pre><code>{workbook.scratchPython}</code></pre>
          </div>}
        </div>
      </section>
      <section className="curriculum-section">
        <div><h3>Watch out</h3><p>{lesson.pitfall}</p><ul>{guide.limitations.map((item) => <li key={item}>{item}</li>)}</ul></div>
      </section>
      <section id={`${id}-assessment`} className="curriculum-section">
        <div><h3>Practice</h3>
          <div className="curriculum-question"><strong>{lesson.challenge}</strong><details><summary>Hint and solution</summary><p>{lesson.answer}</p></details></div>
          {differentCase && <div className="curriculum-question"><strong>{differentCase}</strong><details><summary>Hint and solution</summary><p>{expected}. {explanation}</p></details></div>}
          {guide.questions.map((question) => <div className="curriculum-question" key={question.prompt}><strong>{question.prompt}</strong><details><summary>Hint</summary><p>{question.hint}</p><details><summary>Detailed solution</summary><p>{question.solution}</p></details></details></div>)}
          <div className="curriculum-question"><strong>Practical assignment</strong><p>{guide.trials[1]} Record your baseline, one controlled change, and a short explanation of the result.</p></div>
          {workbook?.problems.map((problem) => <div className="curriculum-question" key={problem.prompt}><strong>{problem.prompt}</strong><details><summary>Hint</summary><p>{problem.hint}</p><details><summary>Detailed solution</summary><p>{problem.solution}</p></details></details></div>)}
          {workbook?.questions.map((question) => <div className="curriculum-question" key={question.prompt}><strong>{question.prompt}</strong><details><summary>Hint</summary><p>{question.hint}</p><details><summary>Detailed solution</summary><p>{question.solution}</p></details></details></div>)}
        </div>
      </section>
      <section id={`${id}-reading`} className="curriculum-section">
        <div><h3>Next steps</h3><p>{guide.takeaway}</p><p className="curriculum-equation-caption">Core equation: {lesson.equation}</p><p>Continue with {guide.connections.map((next, index) => <span key={next}>{index ? ", " : ""}<a href={`/labs/study/${next}`}>{lessons.find((item) => item.id === next)?.title ?? next}</a></span>)}.</p><ul>{guide.reading.map((source) => <li key={source.href}><a href={source.href} target="_blank" rel="noreferrer">{source.label} ↗</a></li>)}</ul></div>
      </section>
    </article>
  );
}
