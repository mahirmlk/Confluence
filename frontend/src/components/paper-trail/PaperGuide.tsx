import Link from "next/link";
import katex from "katex";
import "katex/dist/katex.min.css";
import { PAPERS, type PaperSlug } from "./papers";
import { STUDIES } from "./studies";
import { RESEARCH_NOTES } from "./research-notes";
import "./paper-guide.css";

export function PaperGuide({ slug }: { slug: PaperSlug }) {
  const paper = PAPERS.find((item) => item.slug === slug);
  const study = STUDIES[slug];
  const note = RESEARCH_NOTES[slug];
  if (!paper || !study) return null;
  const equation = katex.renderToString(study.equation, { displayMode: true, throwOnError: true });
  return (
    <article className="paperGuide" aria-labelledby={`${slug}-guide-title`}>
      <header className="paperGuideHead">
        <Link href="/#paper-trail" className="paperGuideBack">← Paper trail</Link>
        <p className="paperGuideKicker">FIELD NOTES / {paper.authors.toUpperCase()} / {paper.year}</p>
        <h2 id={`${slug}-guide-title`}>Work through the idea</h2>
        <p>{study.motivation}</p>
        <nav aria-label={`${paper.title} study sections`}>
          <a href={`#${slug}-foundations`}>Before you begin</a>
          <a href={`#${slug}-derivation`}>Derivation</a>
          <a href={`#${slug}-example`}>Worked example</a>
          <a href={`#${slug}-protocol`}>Experiments</a>
          <a href={`#${slug}-implementation`}>Implementation</a>
          <a href={`#${slug}-exercises`}>Exercises</a>
        </nav>
      </header>

      <section id={`${slug}-foundations`} className="paperGuideSection">
        <span className="paperGuideIndex">01</span><div><h3>Before you begin</h3><ul>{study.foundations.map((item) => <li key={item}>{item}</li>)}</ul></div>
      </section>
      <section id={`${slug}-derivation`} className="paperGuideSection">
        <span className="paperGuideIndex">02</span><div><h3>Derive the mechanism</h3>
          <div className="paperGuideEquation" aria-label={study.equation} dangerouslySetInnerHTML={{ __html: equation }} />
          <p className="paperGuideSymbols">{study.symbols}</p>
          <details><summary>Follow the derivation</summary><p>{study.derivation}</p></details>
          <div className="paperGuideResearchNote"><h4>{note.title}</h4>{note.paragraphs.map((paragraph) => <p key={paragraph}>{paragraph}</p>)}</div>
        </div>
      </section>
      <section id={`${slug}-example`} className="paperGuideSection">
        <span className="paperGuideIndex">03</span><div><h3>Work a small example</h3><p>{study.worked}</p><p className="paperGuideVisual">Reading the visual: {study.visual}</p></div>
      </section>
      <section id={`${slug}-protocol`} className="paperGuideSection">
        <span className="paperGuideIndex">04</span><div><h3>Run three investigations</h3><p>Use the <a href="#demo-heading">interactive demonstration above</a>. Record a prediction before each change.</p>
          <ol>{study.protocols.map((item) => <li key={item}>{item}</li>)}</ol>
        </div>
      </section>
      <section id={`${slug}-implementation`} className="paperGuideSection">
        <span className="paperGuideIndex">05</span><div><h3>Implement the calculation</h3><ol>{study.algorithm.map((step) => <li key={step}>{step}</li>)}</ol>
          <details><summary>Python / NumPy example</summary><pre><code>{study.python}</code></pre></details>
          <p>{study.complexity}</p>
        </div>
      </section>
      <section className="paperGuideSection">
        <span className="paperGuideIndex">06</span><div><h3>Where the example stops</h3><ul>{study.cautions.map((item) => <li key={item}>{item}</li>)}</ul></div>
      </section>
      <section id={`${slug}-exercises`} className="paperGuideSection">
        <span className="paperGuideIndex">07</span><div><h3>Check your understanding</h3>
          {study.exercises.map((exercise) => <div className="paperGuideExercise" key={exercise.question}>
            <p>{exercise.question}</p>
            <details><summary>Hint</summary><p>{exercise.hint}</p><details><summary>Solution</summary><p>{exercise.solution}</p></details></details>
          </div>)}
          <div className="paperGuideExercise"><p>Practical assignment: run the baseline and one controlled change from investigation 04. Save the two outputs and explain the difference using the equation above.</p></div>
        </div>
      </section>
      <footer className="paperGuideFooter">
        <p>{study.summary}</p>
        <div><span>Keep reading</span><a href={paper.source} target="_blank" rel="noreferrer">Original paper ↗</a>{study.related.map((item) => <Link key={item.href} href={item.href}>{item.label} ↗</Link>)}</div>
      </footer>
    </article>
  );
}
