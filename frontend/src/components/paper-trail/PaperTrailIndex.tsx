"use client";

import { useMemo, useState } from "react";
import Link from "next/link";
import { PAPERS } from "./papers";
import styles from "./PaperTrailIndex.module.css";

const FIELDS = ["All fields", ...Array.from(new Set(PAPERS.map((p) => p.field)))];

export function PaperTrailIndex() {
  const [selected, setSelected] = useState(0);
  const [query, setQuery] = useState("");
  const [field, setField] = useState("All fields");
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return PAPERS.map((paper, index) => ({ paper, index })).filter(({ paper }) => {
      if (field !== "All fields" && paper.field !== field) return false;
      if (!q) return true;
      return [paper.title, paper.authors, paper.field, paper.concept, paper.year]
        .join(" ")
        .toLowerCase()
        .includes(q);
    });
  }, [query, field]);
  const visibleSelected = filtered.some(({ index }) => index === selected) ? selected : (filtered[0]?.index ?? 0);
  const paper = PAPERS[visibleSelected];
  return (
    <>
      <section className={styles.section} aria-labelledby="paper-trail-heading">
        <div className={styles.shell}>
          <div className={styles.head}>
            <div>
              <p className={styles.kicker}>PAPER TRAIL</p>
              <h1 id="paper-trail-heading">Read the paper. <em>Test the idea.</em></h1>
            </div>
            <p className={styles.intro}>
              Sixteen papers, each with a small calculation you can change in the browser. Pick a file from the list, read the number that
              moves, then open the reading file or the original paper. The demo and the paper make different claims. Keep them apart.
            </p>
          </div>
          <div className={styles.controls}>
            <label className={styles.search}>
              <span>Find a paper</span>
              <input
                type="search"
                placeholder="Try attention, diffusion or Adam"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </label>
            <div className={styles.chips} role="group" aria-label="Filter by field">
              {FIELDS.map((f) => (
                <button key={f} type="button" aria-pressed={field === f} onClick={() => setField(f)}>
                  {f}
                </button>
              ))}
            </div>
            <p className={styles.count} aria-live="polite">
              {filtered.length} of {PAPERS.length} files
            </p>
          </div>
          <div className={styles.layout}>
            <div className={styles.paperList} aria-label="Research papers">
              {filtered.length === 0 ? (
                <p className={styles.empty}>
                  No paper matches that search.{" "}
                  <button
                    type="button"
                    onClick={() => {
                      setQuery("");
                      setField("All fields");
                    }}
                  >
                    Clear filters
                  </button>
                </p>
              ) : (
                filtered.map(({ paper: item, index }) => (
                  <button
                    key={item.slug}
                    type="button"
                    aria-pressed={visibleSelected === index}
                    onClick={() => setSelected(index)}
                  >
                    <span className={styles.paperListTitle}>
                      {item.title}
                      <small>{item.field}</small>
                    </span>
                    <span className={styles.paperListYear}>{item.year}</span>
                  </button>
                ))
              )}
            </div>
            <div className={styles.paperStack}>
              <div className={styles.paperBack} aria-hidden="true" />
              <div className={styles.paperMiddle} aria-hidden="true" />
              <article className={styles.paperFront} aria-live="polite">
                <span className={styles.paperBookmark} aria-hidden="true" />
                <p>CONFLUENCE / READING FILE</p>
                <div className={styles.paperByline}>
                  {paper.authors} · {paper.year} · {paper.field}
                </div>
                <h2>{paper.title}</h2>
                <div className={styles.paperRule} />
                <p className={styles.paperConcept}>{paper.concept}</p>
                <p className={styles.paperQuestion}>{paper.question}</p>
                <dl className={styles.paperNotes}>
                  <div>
                    <dt>In the browser</dt>
                    <dd>{paper.experiment}</dd>
                  </div>
                  <div>
                    <dt>Keep in mind</dt>
                    <dd>{paper.boundary}</dd>
                  </div>
                </dl>
                <p className={styles.paperEquation}>{paper.equation}</p>
                <div className={styles.paperLinks}>
                  <Link href={paper.href}>
                    Open the reading file <span aria-hidden="true">↗</span>
                  </Link>
                  <a href={paper.source} target="_blank" rel="noreferrer">
                    Original paper <span aria-hidden="true">↗</span>
                  </a>
                </div>
              </article>
            </div>
          </div>
        </div>
      </section>
      <section className={styles.allSection} aria-labelledby="all-papers-heading">
        <div className={styles.shell}>
          <div className={styles.head}>
            <div>
              <p className={styles.kicker}>THE FULL SET</p>
              <h2 id="all-papers-heading">All sixteen <em>files.</em></h2>
            </div>
            <p className={styles.intro}>Every reading file in one place. Open one to run its calculation, or follow the original paper link.</p>
          </div>
          <ol className={styles.grid}>
            {PAPERS.map((item) => (
              <li key={item.slug} className={styles.card}>
                <p className={styles.cardMeta}>
                  {item.year} · {item.field.toUpperCase()}
                </p>
                <h3>
                  <Link href={item.href}>{item.title}</Link>
                </h3>
                <p className={styles.cardAuthors}>{item.authors}</p>
                <p className={styles.cardConcept}>{item.concept}</p>
                <p className={styles.cardQuestion}>{item.question}</p>
                <p className={styles.cardEquation}>{item.equation}</p>
                <div className={styles.cardLinks}>
                  <Link href={item.href}>
                    Reading file <span aria-hidden="true">↗</span>
                  </Link>
                  <a href={item.source} target="_blank" rel="noreferrer">
                    arXiv <span aria-hidden="true">↗</span>
                  </a>
                </div>
              </li>
            ))}
          </ol>
        </div>
      </section>
    </>
  );
}
