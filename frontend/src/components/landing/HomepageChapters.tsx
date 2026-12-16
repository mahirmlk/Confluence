"use client";

import { useState, type FormEvent } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ModelAtlas } from "./ModelAtlas";
import styles from "./HomepageChapters.module.css";

const cases = [
  { title: "Confidently wrong", question: "The score was high. Why was the label wrong?", choices: ["Check confidence calibration", "Train for more epochs"], answer: 0, finding: "A confident prediction can still be mistaken. Inspect calibration and the nearby training examples before trusting the score.", href: "/labs/ml/logistic-regression" },
  { title: "Accuracy hides the miss", question: "The headline metric looks good. What is it missing?", choices: ["Check the class balance", "Increase the model size"], answer: 0, finding: "Accuracy can hide failures on a smaller class. Look at the confusion matrix and per-class recall.", href: "/app" },
  { title: "A leak in the split", question: "The test score seems too good. What should you inspect?", choices: ["Regularization strength", "Feature timing and split"], answer: 1, finding: "A feature recorded after the outcome or a split that mixes related rows can let future information into training.", href: "/labs/pipelines" },
  { title: "The tree memorized", question: "Training improves while held-out performance falls. What changed?", choices: ["Tree depth", "The label names"], answer: 0, finding: "A deeper tree can fit small quirks in the training set. Compare held-out results as depth changes.", href: "/labs/ml/classical" },
  { title: "One point pulls the line", question: "The fitted line shifts after one unusual sample. Why?", choices: ["Feature scaling", "Outlier influence"], answer: 1, finding: "A distant point can carry disproportionate weight in a least-squares fit. Inspect the residual and try a robust method.", href: "/app" },
  { title: "The wrong document", question: "A retrieval system answers from the wrong source. Where do you start?", choices: ["Change generation temperature", "Inspect the retrieved matches"], answer: 1, finding: "Check the chunks and their similarity scores first. The answer can only be grounded in what retrieval supplies.", href: "/labs/retrieval" },
] as const;

function ErrorFiles() {
  const [active, setActive] = useState(0);
  const [guess, setGuess] = useState<number | null>(null);
  const [revealed, setRevealed] = useState(false);
  const current = cases[active];
  const selectCase = (index: number) => { setActive(index); setGuess(null); setRevealed(false); };
  return (
    <section id="error-files" className={`${styles.section} ${styles.errors}`} aria-labelledby="error-heading">
      <div className={styles.shell}>
        <div className={styles.sectionHeader}>
          <div><p className={styles.kicker}>THE ERROR FILES</p><h2 id="error-heading">Confidently <em>wrong.</em></h2></div>
          <p>Pick a failure, make a call, then check the evidence. Each file opens into a lab where you can test the idea.</p>
        </div>
        <div className={styles.errorLayout}>
          <div className={styles.caseIndex} aria-label="Investigation files">
            {cases.map((item, index) => <button key={item.title} type="button" className={index === active ? styles.selectedCase : ""} onClick={() => selectCase(index)}>{item.title}<span aria-hidden="true">↗</span></button>)}
          </div>
          <div className={styles.caseFolder}>
            <span className={styles.caseTape} aria-hidden="true" />
            <div className={styles.casePaper}>
              <p className={styles.paperLabel}>INVESTIGATION / {current.title.toUpperCase()}</p>
              <div className={styles.caseMark} aria-hidden="true">?</div>
              <h3>{current.question}</h3>
              <p className={styles.casePrompt}>What would you inspect first?</p>
              <div className={styles.guessChoices}>
                {current.choices.map((choice, index) => <button key={choice} type="button" aria-pressed={guess === index} onClick={() => { setGuess(index); setRevealed(false); }}>{choice}</button>)}
              </div>
              <button className={styles.revealButton} type="button" disabled={guess === null} onClick={() => setRevealed(true)}>Show the evidence <span aria-hidden="true">↗</span></button>
              {revealed && <div className={styles.finding} role="status"><strong>{guess === current.answer ? "Good call." : "Try another lead."}</strong> {current.finding}</div>}
              <Link className={styles.caseLabLink} href={current.href}>Test it in a lab <span aria-hidden="true">↗</span></Link>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

const datasets = [
  { name: "Iris", source: "Flower measurements", features: "Sepal and petal dimensions", target: "Species", pattern: "petals" },
  { name: "Penguins", source: "Penguin measurements", features: "Body measurements", target: "Species", pattern: "penguins" },
  { name: "Titanic", source: "Passenger records", features: "Passenger and journey fields", target: "Survival", pattern: "titanic" },
] as const;
const archiveViews = [
  { label: "Raw", text: "Start with the source fields and their original labels. Notice what is present and what is missing." },
  { label: "Prepared", text: "Inspect how missing values, categories, and scales are handled before fitting a model." },
  { label: "Model ready", text: "Check which features and target actually enter the experiment." },
] as const;

function DataArchive() {
  const [selected, setSelected] = useState(0);
  const [view, setView] = useState(0);
  const dataset = datasets[selected];
  return (
    <section id="data-archive" className={`${styles.section} ${styles.archive}`} aria-labelledby="archive-heading">
      <div className={`${styles.shell} ${styles.archiveLayout}`}>
        <div className={styles.archiveCabinet}>
          <p className={styles.cabinetLabel}>DATASET CATALOGUE</p>
          <div className={styles.archiveTabs} role="tablist" aria-label="Datasets">
            {datasets.map((item, index) => <button key={item.name} type="button" role="tab" aria-selected={selected === index} onClick={() => { setSelected(index); setView(0); }}>{item.name}</button>)}
          </div>
          <div className={styles.indexCard} role="tabpanel">
            <span className={styles.cardStamp}>BUILT-IN DATASET</span>
            <span className={styles.cardLine} aria-hidden="true" />
            <h3>{dataset.name}</h3>
            <dl><div><dt>Source</dt><dd>{dataset.source}</dd></div><div><dt>Features</dt><dd>{dataset.features}</dd></div><div><dt>Target</dt><dd>{dataset.target}</dd></div></dl>
            <div className={styles.archiveViews} role="tablist" aria-label="Data preparation stage">{archiveViews.map((item, index) => <button key={item.label} type="button" role="tab" aria-selected={view === index} onClick={() => setView(index)}>{item.label}</button>)}</div>
            <p className={styles.archiveViewText}>{archiveViews[view].text}</p>
          </div>
          <div className={styles.drawerHandle} aria-hidden="true" />
        </div>
        <div className={styles.sectionCopy}>
          <p className={styles.kicker}>THE DATA ARCHIVE</p>
          <h2 id="archive-heading">Every dataset has <em>a story.</em></h2>
          <p>Open a card before you choose a model. The source, features, and target tell you what the experiment can answer.</p>
          <Link className={styles.textLink} href="/datasets">Explore datasets <span aria-hidden="true">↗</span></Link>
        </div>
      </div>
    </section>
  );
}

const subjects = [
  { name: "Neural networks", detail: "Follow a signal through a layer, its activation, and the output it changes.", parts: ["Input", "Activation", "Output"], href: "/labs/neural" },
  { name: "Transformers", detail: "Look at which tokens can attend to one another and how the weights change.", parts: ["Tokens", "Attention", "Context"], href: "/labs/transformer" },
  { name: "Computer vision", detail: "Inspect image patches and the features a vision model builds from them.", parts: ["Pixels", "Features", "Prediction"], href: "/labs/vision" },
  { name: "Diffusion", detail: "Move through the denoising steps and watch structure emerge from noise.", parts: ["Noise", "Denoise", "Image"], href: "/labs/generative" },
  { name: "Embeddings", detail: "See how related items settle into nearby positions in a vector space.", parts: ["Text", "Vector", "Neighbour"], href: "/labs/retrieval" },
  { name: "AI agents", detail: "Trace a decision through a tool call and its observed result.", parts: ["Plan", "Tool", "Trace"], href: "/labs/agents" },
] as const;

function Microscope() {
  const [subject, setSubject] = useState(0);
  const [part, setPart] = useState(1);
  const current = subjects[subject];
  return (
    <section id="microscope" className={`${styles.section} ${styles.microscope}`} aria-labelledby="microscope-heading">
      <div className={styles.shell}>
        <div className={styles.sectionHeader}>
          <div><p className={styles.kicker}>UNDER THE MICROSCOPE</p><h2 id="microscope-heading">Look a little <em>closer.</em></h2></div>
          <p>Choose a subject, then tap a point on the inspection table. The full lab lets you run the computation yourself.</p>
        </div>
        <div className={styles.subjectTabs} role="tablist" aria-label="Inspection subjects">{subjects.map((item, index) => <button key={item.name} type="button" role="tab" aria-selected={subject === index} onClick={() => { setSubject(index); setPart(1); }}>{item.name}</button>)}</div>
        <div className={styles.inspectionTable}>
          <div className={styles.inspectionVisual} aria-label={`Concept diagram for ${current.name}`}>
            <div className={styles.inspectionLine} aria-hidden="true" />
            {current.parts.map((name, index) => <button key={name} type="button" className={`${styles.inspectionNode} ${part === index ? styles.inspectionNodeActive : ""}`} aria-pressed={part === index} onClick={() => setPart(index)}><span className={styles.nodeOrb} /><span>{name}</span></button>)}
            <div className={styles.inspectionLens} aria-hidden="true" />
          </div>
          <div className={styles.inspectionNote}><span>IN FOCUS / {current.parts[part].toUpperCase()}</span><h3>{current.name}</h3><p>{current.detail}</p><Link href={current.href}>Inspect the model <span aria-hidden="true">↗</span></Link></div>
        </div>
      </div>
    </section>
  );
}

const papers = [
  { title: "Attention Is All You Need", concept: "Attention between tokens", note: "Follow the weights that let one token use context from another.", href: "/research/attention" },
  { title: "Deep Residual Learning", concept: "Residual connections", note: "See how a shortcut changes the signal moving through a deep network.", href: "/research/resnet" },
  { title: "LoRA: Low-Rank Adaptation", concept: "Low-rank updates", note: "Inspect the smaller update that adapts a larger weight matrix.", href: "/research/lora" },
  { title: "FlashAttention", concept: "Tiled attention", note: "Trace how attention can be computed with less memory traffic.", href: "/research/flash-attention" },
  { title: "Denoising Diffusion Models", concept: "Denoising steps", note: "Move between noise and a progressively clearer sample.", href: "/research/ddpm" },
  { title: "Direct Preference Optimization", concept: "Preference pairs", note: "Compare preferred and rejected responses in the training objective.", href: "/research/dpo" },
  { title: "Switch Transformers", concept: "Expert routing", note: "Watch tokens take different paths through a mixture of experts.", href: "/research/moe" },
  { title: "Flow Matching", concept: "Transport paths", note: "See how a learned flow moves samples toward a target distribution.", href: "/research/flow-matching" },
] as const;

function PaperTrail() {
  const [selected, setSelected] = useState(0);
  const paper = papers[selected];
  return (
    <section id="paper-trail" className={`${styles.section} ${styles.papers}`} aria-labelledby="papers-heading">
      <div className={`${styles.shell} ${styles.paperLayout}`}>
        <div className={styles.sectionCopy}><p className={styles.kicker}>PAPER TRAIL</p><h2 id="papers-heading">From paper <em>to practice.</em></h2><p>Choose a paper to see the idea we can open up in the browser. Each reading page separates its live demonstration from the full research result.</p><div className={styles.paperList} aria-label="Research papers">{papers.map((item, index) => <button key={item.href} type="button" aria-pressed={selected === index} onClick={() => setSelected(index)}>{item.title}<span aria-hidden="true">↗</span></button>)}</div></div>
        <div className={styles.paperStack}>
          <div className={styles.paperBack} aria-hidden="true" /><div className={styles.paperMiddle} aria-hidden="true" />
          <article className={styles.paperFront}><span className={styles.paperBookmark} aria-hidden="true" /><p>CONFLUENCE / RESEARCH NOTES</p><h3>{paper.title}</h3><div className={styles.paperRule} /><p className={styles.paperConcept}>{paper.concept}</p><p className={styles.paperBody}>{paper.note}</p><span className={styles.paperMargin} aria-hidden="true">open this idea ↘</span><Link href={paper.href}>Read and experiment <span aria-hidden="true">↗</span></Link></article>
        </div>
      </div>
    </section>
  );
}

const notebookPages = [
  { tab: "The baseline", hypothesis: "How does a shallow tree handle the points near the boundary?", setup: "Keep the dataset and split fixed. Start with a small depth.", check: "Save the run, then inspect the boundary and held-out errors." },
  { tab: "The change", hypothesis: "Does more depth help, or does it start fitting the noise?", setup: "Use the same dataset and split. Change only the tree depth.", check: "Compare the held-out errors with your baseline before drawing a conclusion." },
] as const;

function ExperimentNotebook() {
  const [page, setPage] = useState(0);
  const current = notebookPages[page];
  return (
    <section id="experiment-notebook" className={`${styles.section} ${styles.notebook}`} aria-labelledby="notebook-heading">
      <div className={`${styles.shell} ${styles.notebookLayout}`}>
        <div className={styles.openNotebook}>
          <div className={styles.notebookPage}><p>HYPOTHESIS</p><h3>{current.hypothesis}</h3><span className={styles.handNote}>change one thing at a time ↗</span><div className={styles.notebookLines} aria-hidden="true" /></div>
          <div className={styles.notebookPage}><p>EXPERIMENT NOTES</p><dl><div><dt>Configuration</dt><dd>{current.setup}</dd></div><div><dt>What to compare</dt><dd>{current.check}</dd></div></dl><div className={styles.notebookPlot}>Results go here after a run.</div></div>
          <span className={styles.notebookSpine} aria-hidden="true" />
        </div>
        <div className={styles.sectionCopy}><p className={styles.kicker}>THE EXPERIMENT NOTEBOOK</p><h2 id="notebook-heading">Keep track of your <em>what-ifs.</em></h2><p>A good comparison starts with a saved baseline. Turn the page to see how one changed setting becomes a question you can test.</p><div className={styles.pageSwitch} aria-label="Notebook pages">{notebookPages.map((item, index) => <button key={item.tab} type="button" aria-pressed={page === index} onClick={() => setPage(index)}>{item.tab}</button>)}</div><p className={styles.notebookDisclaimer}>These are prompts for an experiment. Your measured results appear in your workspace after you run it.</p><Link className={styles.textLink} href="/workspace">Open your notebook <span aria-hidden="true">↗</span></Link></div>
      </div>
    </section>
  );
}

const stages = [
  { name: "Prepare data", detail: "Map fields, choose a target, and make a split before fitting anything." },
  { name: "Compute", detail: "Supported classical models run through scikit-learn in a Pyodide worker; neural labs use TensorFlow.js workers." },
  { name: "Predict", detail: "The fitted model produces predictions for the selected dataset and configuration." },
  { name: "Evaluate", detail: "Metrics and failing cases come from the run. Missing measurements stay unavailable." },
  { name: "Visualize", detail: "Boundaries and traces are drawn from the actual outputs of that run." },
  { name: "Keep the run", detail: "Guest projects and runs stay in this browser through IndexedDB until you export or choose to sync." },
] as const;

function HowItRuns() {
  const [active, setActive] = useState(0);
  return (
    <section id="how-it-runs" className={`${styles.section} ${styles.blueprint}`} aria-labelledby="blueprint-heading">
      <div className={styles.shell}>
        <div className={styles.sectionHeader}><div><p className={styles.kicker}>HOW IT RUNS</p><h2 id="blueprint-heading">From input <em>to insight.</em></h2></div><p>Follow one run from a dataset to the evidence you can inspect. Tap a stage to see what happens there.</p></div>
        <div className={styles.blueprintSheet}><div className={styles.blueprintLine} aria-hidden="true" /><div className={styles.stageList}>{stages.map((stage, index) => <button key={stage.name} type="button" className={active === index ? styles.stageActive : ""} aria-pressed={active === index} onClick={() => setActive(index)}><span className={styles.stageDot} /><span>{stage.name}</span></button>)}</div><div className={styles.stageDetail}><span>SELECTED STAGE</span><h3>{stages[active].name}</h3><p>{stages[active].detail}</p></div></div>
        <Link className={styles.textLink} href="/docs">Explore the architecture <span aria-hidden="true">↗</span></Link>
      </div>
    </section>
  );
}

const questions = ["Why does my model overfit?", "How does attention work?", "What happens if I change the learning rate?", "Can two models disagree on the same data?"];
function destinationFor(query: string) {
  const value = query.toLowerCase();
  if (/attention|transformer|token/.test(value)) return { href: "/labs/transformer", label: "Transformer microscope" };
  if (/learning rate|optim|gradient|converg/.test(value)) return { href: "/labs/foundations/optimization", label: "Optimization contours" };
  if (/overfit|tree|generaliz/.test(value)) return { href: "/labs/ml/classical", label: "Classical ML workspace" };
  if (/retriev|document|search/.test(value)) return { href: "/labs/retrieval", label: "Retrieval lab" };
  if (/diffus|image|noise/.test(value)) return { href: "/labs/generative", label: "Diffusion lab" };
  if (/agent|tool/.test(value)) return { href: "/labs/agents", label: "Agent workflow lab" };
  if (/compare|disagree|two models|boundary/.test(value)) return { href: "/app", label: "Model visualizer" };
  return { href: "/labs", label: "Explore the labs" };
}

function ClosingQuestion() {
  const router = useRouter();
  const [query, setQuery] = useState("");
  const destination = destinationFor(query);
  const submit = (event: FormEvent<HTMLFormElement>) => { event.preventDefault(); router.push(destination.href); };
  return (
    <section id="start-experimenting" className={`${styles.section} ${styles.closing}`} aria-labelledby="closing-heading">
      <div className={styles.closingInner}><p className={styles.kicker}>YOUR NEXT EXPERIMENT</p><h2 id="closing-heading">What are you <em>curious about?</em></h2><p>Tell us what you want to understand. We&apos;ll point you to a place to try it.</p><form className={styles.questionForm} onSubmit={submit}><label className="sr-only" htmlFor="homepage-question">Your machine learning question</label><input id="homepage-question" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Ask about a model, a paper, or a result" /><button type="submit">Start experimenting <span aria-hidden="true">↗</span></button></form><div className={styles.questionExamples}>{questions.map((question) => <button key={question} type="button" onClick={() => setQuery(question)}>{question}</button>)}</div><p className={styles.questionMatch}>Suggested destination: <Link href={destination.href}>{destination.label} ↗</Link></p></div>
    </section>
  );
}

export function HomepageChapters() {
  return <><ModelAtlas /><ErrorFiles /><DataArchive /><Microscope /><PaperTrail /><ExperimentNotebook /><HowItRuns /><ClosingQuestion /></>;
}
