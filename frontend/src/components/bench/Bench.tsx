"use client";
import { checks } from "./checks";
import { Evidence } from "./Evidence";
import { useState, useSyncExternalStore } from "react";
import { lessons, type Lesson } from "./lessons";
import { experiments, type Experiment } from "./experiments";
import { LabCurriculum } from "@/components/curriculum/LabCurriculum";
import "./bench.css";

type Route = {
  id: string;
  href: string;
  title: string;
  compute?: string;
  evidence?: string;
  modes?: string;
  inputs?: string;
  limits?: string;
  presets?: string;
  outputs?: string;
  evaluation?: string;
  exports?: string;
  dataRevision?: string;
  modelRevision?: string;
  learningHref?: string;
  learningLabel?: string;
  browserRequirements?: string;
  defaultPreset?: string;
};
type Props = { routes: Route[]; selected?: string; offline?: boolean };
const groups = ["All labs", ...new Set(lessons.map((l) => l.group))];
const palette = [
  "#f7f3ea",
  "#d8e1cf",
  "#ec8d78",
  "#d6cdf3",
  "#efd587",
  "#aacde3",
  "#b7d8cf",
];
const number = (i: number) => String(i + 1).padStart(2, "0");
const fmt = (n: number) =>
  !Number.isFinite(n) ? "Undefined" : String(+n.toFixed(4));
const key = "confluence:bench:v1:";
const link = (id: string, offline?: boolean) =>
  offline ? "#" + id : id ? "/labs/study/" + id : "/labs";
const local = (k: string) => {
  try {
    return localStorage.getItem(key + k) || "";
  } catch {
    return "";
  }
};
function subscribe(cb: () => void) {
  window.addEventListener("storage", cb);
  window.addEventListener("benchchange", cb);
  return () => {
    window.removeEventListener("storage", cb);
    window.removeEventListener("benchchange", cb);
  };
}
function useEntry(k: string) {
  return useSyncExternalStore(
    subscribe,
    () => local(k),
    () => "",
  );
}
function put(k: string, v: string) {
  try {
    localStorage.setItem(key + k, v);
    window.dispatchEvent(new Event("benchchange"));
    return true;
  } catch {
    return false;
  }
}
function paperPlot() {
  return (
    <svg viewBox="0 0 340 188" aria-hidden="true">
      <defs>
        <pattern id="grid" width="16" height="16" patternUnits="userSpaceOnUse">
          <path d="M16 0H0V16" fill="none" stroke="#294d5a" opacity=".14" />
        </pattern>
      </defs>
      <rect width="340" height="188" fill="#f9f5e9" />
      <rect width="340" height="188" fill="url(#grid)" />
      <path
        d="M14 148 Q90 148 163 91 T326 34"
        fill="none"
        stroke="#282623"
        strokeWidth="2"
        strokeDasharray="5 4"
      />
      {Array.from({ length: 22 }, (_, i) => {
        const t = (i * Math.PI) / 21;
        return (
          <g key={i}>
            <circle
              cx={114 + 85 * Math.cos(t)}
              cy={49 + 61 * Math.sin(t) + 7 * Math.sin(32 * t)}
              r="4.8"
              fill="#294d5a"
            />
            <circle
              cx={219 + 84 * Math.cos(t)}
              cy={141 - 64 * Math.sin(t) + 6 * Math.cos(27 * t)}
              r="4.8"
              fill="#b4513b"
            />
          </g>
        );
      })}
    </svg>
  );
}
function Catalog({ routes, offline }: Props) {
  const [group, G] = useState("All labs"),
    [q, Q] = useState(""),
    [only, O] = useState(false);
  const completed = useSyncExternalStore(
    subscribe,
    () =>
      lessons
        .filter((l) => local(l.id) === "done")
        .map((l) => l.id)
        .join(","),
    () => "",
  )
    .split(",")
    .filter(Boolean);
  const last = useEntry("last"),
    resume = lessons.find((l) => l.id === last);
  const found = lessons.filter(
    (l) =>
      (group === "All labs" || l.group === group) &&
      (!only || !completed.includes(l.id)) &&
      [
        l.title,
        l.group,
        l.question,
        l.context,
        l.method,
        l.id,
        routes.find((r) => r.id === l.id)?.title,
      ]
        .join(" ")
        .toLowerCase()
        .includes(q.toLowerCase().trim()),
  );
  return (
    <>
      <header className="benchHero">
        <div>
          <div className="benchMono">
            Confluence &nbsp; / &nbsp; The lab bench
          </div>
          <h1>
            What would you <em>change?</em>
          </h1>
          <p>
            Turn a dial, watch the numbers move and work out why. Start with a
            question or pick up where you left off.
          </p>
          <a className="benchBtn" href={link(resume?.id || "vectors", offline)}>
            {resume ? "Resume " + resume.title : "Start with vectors"} →
          </a>
        </div>
        <figure>
          <div>
            {paperPlot()}
            <figcaption>Can one line separate the two groups?</figcaption>
          </div>
        </figure>
      </header>
      <div className="benchShelf">
        <div className="benchFilters">
          {groups.map((g, i) => (
            <button
              key={g}
              aria-pressed={group === g}
              onClick={() => G(g)}
              style={{ background: palette[i] }}
            >
              {g}
            </button>
          ))}
        </div>
        <div className="benchIndex">
          <div className="benchRow benchFind">
            <label>
              <span className="benchMono">Find a lab</span>
              <input
                type="search"
                placeholder="Try attention, Bayes or agents"
                value={q}
                onChange={(e) => Q(e.target.value)}
              />
            </label>
            <div className="benchRow">
              <span aria-live="polite">
                {found.length} shown · {completed.length}/{lessons.length}{" "}
                solved
              </span>
              <label>
                <input
                  type="checkbox"
                  checked={only}
                  onChange={(e) => O(e.target.checked)}
                />{" "}
                Unsolved only
              </label>
            </div>
          </div>
          {!found.length && (
            <p>
              No matching labs.{" "}
              <button
                className="benchLink"
                onClick={() => {
                  G("All labs");
                  Q("");
                  O(false);
                }}
              >
                Clear filters
              </button>
            </p>
          )}
          {found.map((l) => {
            const i = lessons.indexOf(l),
              r = routes.find((t) => t.id === l.id);
            return (
              <article key={l.id}>
                <a href={link(l.id, offline)}>
                  <span className="benchMono">{number(i)}</span>
                  <span>
                    <b>{l.title}</b>
                    <span className="benchSub">{l.question}</span>
                  </span>
                  <span className="benchMono benchCategory">
                    <i
                      style={{ background: palette[groups.indexOf(l.group)] }}
                    />
                    {l.group}
                  </span>
                  <span>{completed.includes(l.id) ? "Solved" : "Start"} →</span>
                </a>
                {r && (
                  <a
                    className="benchDirect"
                    href={
                      offline ? "https://confluence.website" + r.href : r.href
                    }
                  >
                    Workbench ↗︎
                  </a>
                )}
                {r && (r.compute || r.modes || r.evaluation) && (
                  <details className="mt-2 rounded-md border border-border p-2 text-xs">
                    <summary className="min-h-11 cursor-pointer font-medium">Run details</summary>
                    <dl className="mt-1 space-y-1">
                      {r.compute && <div><dt className="inline font-medium">Compute: </dt><dd className="inline">{r.compute}</dd></div>}
                      {r.modes && <div><dt className="inline font-medium">Modes: </dt><dd className="inline">{r.modes}</dd></div>}
                      {r.inputs && <div><dt className="inline font-medium">Inputs: </dt><dd className="inline">{r.inputs}</dd></div>}
                      {r.limits && <div><dt className="inline font-medium">Limits: </dt><dd className="inline">{r.limits}</dd></div>}
                      {r.presets && <div><dt className="inline font-medium">Presets: </dt><dd className="inline">{r.presets}</dd></div>}
                      {r.defaultPreset && <div><dt className="inline font-medium">Default preset: </dt><dd className="inline">{r.defaultPreset}</dd></div>}
                      {r.outputs && <div><dt className="inline font-medium">Outputs: </dt><dd className="inline">{r.outputs}</dd></div>}
                      <div><dt className="inline font-medium">Evaluation: </dt><dd className="inline">{r.evaluation || "No evaluator implemented"}</dd></div>
                      <div><dt className="inline font-medium">Exports: </dt><dd className="inline">{r.exports || "No export implemented"}</dd></div>
                      {r.dataRevision && <div><dt className="inline font-medium">Data: </dt><dd className="inline">{r.dataRevision}</dd></div>}
                      {r.modelRevision && <div><dt className="inline font-medium">Model/compute: </dt><dd className="inline">{r.modelRevision}</dd></div>}
                      <div><dt className="inline font-medium">Learning context: </dt><dd className="inline">{r.learningHref && r.learningLabel ? <a className="benchLink" href={r.learningHref}>{r.learningLabel}</a> : "Explanations are integrated into this lab."}</dd></div>
                      {r.browserRequirements && <div><dt className="inline font-medium">Browser requirements: </dt><dd className="inline">{r.browserRequirements}</dd></div>}
                      {r.evidence && <div><dt className="inline font-medium">Evidence: </dt><dd className="inline">{r.evidence}</dd></div>}
                      <div><dt className="inline font-medium">Compute estimate: </dt><dd className="inline">Not measured in this browser — based on declared resource limits.</dd></div>
                    </dl>
                  </details>
                )}
              </article>
            );
          })}
        </div>
      </div>
    </>
  );
}
function curve(e: Experiment, at: number, base: number, which: number) {
  const n = Math.round((e.max - e.min) / e.step);
  const values = Array.from(
    { length: n + 1 },
    (_, i) => e.change(+(e.min + i * e.step).toFixed(6))[which],
  );
  const finite = values.filter(Number.isFinite),
    lo = Math.min(0, ...finite),
    hi = Math.max(...finite, 0) || 0;
  const x = (p: number) => 66 + ((p - e.min) / (e.max - e.min)) * 425;
  const y = (v: number) => 170 - ((v - lo) / (hi - lo || 1)) * 144;
  const v = e.change(at)[which],
    prev = e.change(base)[which];
  return (
    <svg
      className="benchChart"
      role="img"
      aria-label={
        (which ? e.other : e.result) +
        " versus " +
        e.control +
        ". Selected " +
        fmt(v) +
        ", baseline " +
        fmt(prev)
      }
      viewBox="0 0 516 208"
    >
      {[0, 0.5, 1].map((p) => (
        <g key={p}>
          <path
            d={"M66 " + y(lo + p * (hi - lo)) + " h425"}
            stroke="#c9c7bd"
            strokeDasharray="3 4"
          />
          <text x="57" y={y(lo + p * (hi - lo)) + 5} textAnchor="end">
            {+(lo + p * (hi - lo)).toPrecision(4)}
          </text>
        </g>
      ))}
      {[e.min, (e.min + e.max) / 2, e.max].map((p, i) => (
        <text
          key={p}
          x={x(p)}
          y={197}
          textAnchor={i === 0 ? "start" : i === 2 ? "end" : "middle"}
        >
          {fmt(p)}
        </text>
      ))}
      {n > 20 ? (
        <path
          d={values
            .map((p, i) =>
              Number.isFinite(p)
                ? (i && Number.isFinite(values[i - 1]) ? "L" : "M") +
                  x(e.min + i * e.step) +
                  " " +
                  y(p)
                : "",
            )
            .join(" ")}
          stroke="#294d5a"
          fill="none"
          strokeWidth="2.7"
        />
      ) : (
        values.map(
          (p, i) =>
            Number.isFinite(p) && (
              <g key={i}>
                <path
                  d={"M" + x(e.min + i * e.step) + " 170 V" + y(p)}
                  stroke="#b3ced1"
                  strokeWidth="6"
                />
                <circle
                  cx={x(e.min + i * e.step)}
                  cy={y(p)}
                  r={4}
                  fill="#294d5a"
                />
              </g>
            ),
        )
      )}
      {Number.isFinite(prev) && (
        <circle
          cx={x(base)}
          cy={y(prev)}
          r={8}
          fill="#fffdf7"
          stroke="#294d5a"
          strokeWidth={2.5}
        />
      )}
      {Number.isFinite(v) && (
        <g>
          <path
            d={"M" + x(at) + " 170 V" + y(v)}
            stroke="#b4513b"
            strokeDasharray="4 4"
          />
          <rect
            x={x(at) - 5}
            y={y(v) - 5}
            width="10"
            height="10"
            fill="#b4513b"
            transform={"rotate(45 " + x(at) + " " + y(v) + ")"}
          />
        </g>
      )}
    </svg>
  );
}
function NewCase({ id }: { id: string }) {
  const [question, answer, why] = checks[id];
  const [entry, set] = useState(""),
    [feedback, show] = useState("");
  const first = useEntry(id + "-first") === "yes";
  return (
    <form
      className="benchTransfer"
      onSubmit={(ev) => {
        ev.preventDefault();
        if (!entry.trim() || !Number.isFinite(Number(entry)))
          return show("Enter a number.");
        if (Math.abs(Number(entry) - answer) > 1e-6)
          return show(
            "Check the quantities in this case. Try again or open the explanation below.",
          );
        put(id + "-second", "yes");
        const ok = first && put(id, "done");
        show(
          "Correct. " +
            why +
            (ok
              ? " Both checks complete."
              : first
                ? " Browser storage unavailable."
                : " Finish the setting check above to solve the lab."),
        );
      }}
    >
      <div className="benchMono">04 &nbsp; / &nbsp; A different case</div>
      <h2>
        Does it still <em>hold?</em>
      </h2>
      <label htmlFor="bench-new">{question}</label>
      <div className="benchRow">
        <input
          id="bench-new"
          type="text"
          autoComplete="off"
          placeholder="Number only"
          value={entry}
          onChange={(e) => {
            set(e.target.value);
            show("");
          }}
        />
        <button className="benchBtn">Check answer</button>
      </div>
      <div role="status">{feedback}</div>
      <details>
        <summary>Show the reasoning</summary>
        <p>
          {answer} · {why}
        </p>
      </details>
    </form>
  );
}
function Study({
  lesson: l,
  route,
  offline,
}: {
  lesson: Lesson;
  route: Route;
  offline?: boolean;
}) {
  const e = experiments[l.id],
    i = lessons.indexOf(l),
    next = lessons[i + 1];
  const [at, A] = useState(e.start),
    [base, B] = useState(e.start),
    [which, W] = useState(0),
    [feedback, F] = useState(""),
    [revealed, R] = useState(false),
    [note, N] = useState<string | null>(null),
    [msg, M] = useState("");
  const saved = useEntry(l.id + "-note"),
    done = useEntry(l.id) === "done";
  function move(v: number) {
    A(+Math.min(e.max, Math.max(e.min, v)).toFixed(6));
    F("");
    put("last", l.id);
  }
  function check() {
    if (e.goal(at)) {
      const ok = put(l.id + "-first", "yes");
      const both = local(l.id + "-second") === "yes" && put(l.id, "done");
      F(
        "Correct. " +
          l.answer +
          (both
            ? " Both checks complete."
            : ok
              ? " Try the new case below."
              : " Browser storage unavailable."),
      );
      put("last", l.id);
    } else
      F(
        "Try another setting. " +
          e.control +
          " at " +
          fmt(at) +
          e.unit +
          " gives " +
          e.result.toLowerCase() +
          " = " +
          fmt(e.change(at)[0]) +
          ". " +
          l.challenge,
      );
  }
  const vals = e.change(at),
    old = e.change(base);
  return (
    <div className="benchStudy">
      <div className="benchRow">
        <a className="benchLink" href={link("", offline)}>
          ← All labs
        </a>
        <span className="benchMono">
          {l.group} &nbsp; / &nbsp; {number(i)} {done ? "· Solved" : ""}
        </span>
      </div>
      <div className="benchTitle">
        <span className="benchMono">{l.title}</span>
        <h1>
          {l.question.slice(0, l.question.lastIndexOf(" "))}{" "}
          <em>{l.question.slice(l.question.lastIndexOf(" ") + 1)}</em>
        </h1>
        <p>{l.context}</p>
      </div>
      <div className="benchExperiment">
        <div className="benchBrief">
          <span className="benchMono">01 &nbsp; / &nbsp; Try it</span>
          <h2>{l.title}</h2>
          <p>{l.method}</p>
          <div className="benchMath">{l.equation}</div>
          <p>{l.tryIt}</p>
          <a
            className="benchLink"
            href="#worked"
            onClick={(ev) => {
              ev.preventDefault();
              document.getElementById("worked")?.scrollIntoView();
            }}
          >
            See the calculation ↓
          </a>
        </div>
        <div className="benchSheet">
          <div className="benchRow">
            <label htmlFor="bench-value">{e.control}</label>
            <strong>
              {fmt(at)}
              {e.unit}
            </strong>
          </div>
          <input
            aria-valuetext={fmt(at) + e.unit}
            id="bench-value"
            type="range"
            min={e.min}
            max={e.max}
            step={e.step}
            value={at}
            onChange={(ev) => move(+ev.target.value)}
          />
          <div className="benchNumbers">
            {[e.result, e.other].map((label, j) => (
              <button
                key={label}
                aria-pressed={which === j}
                onClick={() => W(j)}
              >
                {label}
                <strong>{fmt(vals[j])}</strong>
                <span>Baseline &nbsp;{fmt(old[j])}</span>
              </button>
            ))}
          </div>
          <Evidence id={l.id} x={at} move={move} />
          {curve(e, at, base, which)}
          <div className="benchRow benchLegend">
            <span>
              ○ Baseline {fmt(base)} &nbsp; <b>◆ Current {fmt(at)}</b>
            </span>
            <span>
              {e.control}
              {e.unit ? " (" + e.unit.trim() + ")" : ""}
            </span>
          </div>
          <div className="benchRow benchActions">
            <button className="benchBtn" onClick={() => B(at)}>
              Pin baseline
            </button>
            <button
              className="benchLink"
              onClick={() => move(at === e.max ? e.min : at + e.step)}
            >
              Next step
            </button>
            <button
              className="benchLink"
              onClick={() => {
                move(e.start);
                B(e.start);
                W(0);
                R(false);
              }}
            >
              Reset
            </button>
          </div>
          <details>
            <summary>View all values</summary>
            <div className="benchTable">
              <table>
                <thead>
                  <tr>
                    <th>{e.control}</th>
                    <th>{e.result}</th>
                    <th>{e.other}</th>
                  </tr>
                </thead>
                <tbody>
                  {Array.from(
                    { length: Math.round((e.max - e.min) / e.step) + 1 },
                    (_, j) => {
                      const t = +(e.min + e.step * j).toFixed(6);
                      return (
                        <tr key={j}>
                          <td>{fmt(t)}</td>
                          {e.change(t).map((v, k) => (
                            <td key={k}>{fmt(v)}</td>
                          ))}
                        </tr>
                      );
                    },
                  )}
                </tbody>
              </table>
            </div>
          </details>
        </div>
      </div>
      <div className="benchRead" id="worked">
        <div>
          <span className="benchMono">02 &nbsp; / &nbsp; Worked example</span>
          <h2>
            Follow the <em>numbers.</em>
          </h2>
          <p>{l.example}</p>
          <p className="benchAside">{l.pitfall}</p>
        </div>
        <div className="benchQuiz">
          <span className="benchMono">03 &nbsp; / &nbsp; Your turn</span>
          <h2>
            Check your <em>reasoning.</em>
          </h2>
          <p>{l.challenge}</p>
          <label htmlFor="bench-answer">
            {e.control} &nbsp;{" "}
            <b>
              {at}
              {e.unit}
            </b>
          </label>
          <input
            id="bench-answer"
            type="range"
            min={e.min}
            max={e.max}
            step={e.step}
            value={at}
            onChange={(ev) => move(+ev.target.value)}
          />
          <div className="benchRow">
            <button className="benchBtn" onClick={check}>
              Check setting
            </button>
            <button className="benchLink" onClick={() => R(!revealed)}>
              {revealed ? "Hide solution" : "Show solution"}
            </button>
          </div>
          <div role="status">{feedback && <p>{feedback}</p>}</div>
          {revealed && !feedback.startsWith("Correct") && <p>{l.answer}</p>}
        </div>
      </div>
      <NewCase id={l.id} />
      <LabCurriculum id={l.id} controlValue={at} baselineValue={base} />
      <div className="benchRead benchLast">
        <div>
          <span className="benchMono">05 &nbsp; / &nbsp; Further work</span>
          <h2>
            In the <em>workbench.</em>
          </h2>
          <p>{l.transfer}</p>
          <a
            className="benchBtn"
            href={(offline ? "https://confluence.website" : "") + route.href}
            target="_blank"
            rel="noreferrer"
          >
            Open {route.title} ↗︎
          </a>
          {offline && (
            <p className="benchSub">
              The full workbench opens online. This lesson works offline.
            </p>
          )}
        </div>
        <div>
          <label htmlFor="bench-note" className="benchMono">
            Experiment notes
          </label>
          <textarea
            id="bench-note"
            value={note ?? saved}
            onChange={(ev) => {
              N(ev.target.value);
              M("");
            }}
            placeholder="What changed? Which value surprised you? What would you test next?"
          />
          <div className="benchRow">
            <button
              className="benchLink"
              onClick={() =>
                M(
                  put(l.id + "-note", note ?? saved)
                    ? "Saved in this browser."
                    : "Storage unavailable. Copy your note before leaving.",
                )
              }
            >
              Save note
            </button>
            <span role="status">{msg}</span>
          </div>
        </div>
      </div>
      <div className="benchRow benchEnd">
        <a href={link("", offline)}>All labs</a>
        {next && <a href={link(next.id, offline)}>Next · {next.title} →</a>}
      </div>
    </div>
  );
}
export default function Bench(props: Props) {
  const l = lessons.find((t) => t.id === props.selected),
    r = props.routes.find((t) => t.id === props.selected);
  return (
    <div className="benchRoot">
      {l && r ? (
        <Study key={l.id} lesson={l} route={r} offline={props.offline} />
      ) : (
        <Catalog {...props} />
      )}
    </div>
  );
}
