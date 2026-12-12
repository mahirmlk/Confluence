import Link from "next/link";
import styles from "./LabsFolders.module.css";

const folders = [
  {
    id: "classical",
    label: "CLASSICAL ML",
    title: "See the decision take shape.",
    description: "Move a point, fit a model, and watch the boundary change.",
    links: [
      { label: "Classical ML workspace", href: "/labs/ml/classical" },
      { label: "Logistic regression", href: "/labs/ml/logistic-regression" },
      { label: "Forecasting baselines", href: "/labs/forecasting" },
    ],
  },
  {
    id: "generative",
    label: "GENERATIVE AI",
    title: "Follow an idea through the noise.",
    description: "Explore how networks and diffusion turn inputs into outputs.",
    links: [
      { label: "Diffusion lab", href: "/labs/generative" },
      { label: "Neural network lab", href: "/labs/neural" },
      { label: "Computer vision lab", href: "/labs/vision" },
    ],
  },
  {
    id: "agents",
    label: "AGENT SYSTEMS",
    title: "Trace every step of the work.",
    description: "Build a workflow, inspect its choices, and check the result.",
    links: [
      { label: "Agent workflow lab", href: "/labs/agents" },
      { label: "Agent evaluation lab", href: "/labs/agent-evaluation" },
      { label: "Retrieval lab", href: "/labs/retrieval" },
    ],
  },
] as const;

function LabPrint({ kind }: { kind: string }) {
  if (kind === "classical") {
    return (
      <svg viewBox="0 0 280 210" role="presentation" aria-hidden="true">
        <defs><linearGradient id="boundary" x2="1" y2="1"><stop stopColor="#cbe2f4"/><stop offset=".52" stopColor="#ece9da"/><stop offset="1" stopColor="#f8b3a2"/></linearGradient></defs>
        <rect width="280" height="210" fill="url(#boundary)"/>
        <path d="M0 178C57 150 74 105 138 121S220 93 280 35" fill="none" stroke="#272d32" strokeWidth="3" strokeDasharray="5 5" opacity=".7"/>
        <g fill="#3b6992"><circle cx="31" cy="58" r="6"/><circle cx="69" cy="89" r="6"/><circle cx="88" cy="37" r="6"/><circle cx="111" cy="72" r="6"/><circle cx="146" cy="45" r="6"/><circle cx="52" cy="132" r="6"/><circle cx="19" cy="158" r="6"/></g>
        <g fill="#ce654d"><circle cx="166" cy="147" r="6"/><circle cx="207" cy="122" r="6"/><circle cx="242" cy="161" r="6"/><circle cx="198" cy="175" r="6"/><circle cx="251" cy="79" r="6"/><circle cx="124" cy="180" r="6"/></g>
      </svg>
    );
  }
  if (kind === "generative") {
    return (
      <svg viewBox="0 0 280 210" role="presentation" aria-hidden="true">
        <defs><linearGradient id="denoise" x2="1" y2="1"><stop stopColor="#36375a"/><stop offset=".52" stopColor="#a282a2"/><stop offset="1" stopColor="#e4a06e"/></linearGradient></defs>
        <rect width="280" height="210" fill="url(#denoise)"/>
        <g fill="none" stroke="#fff" opacity=".72"><circle cx="140" cy="105" r="21"/><circle cx="140" cy="105" r="43"/><circle cx="140" cy="105" r="67"/><circle cx="140" cy="105" r="89"/></g>
        <g fill="#fff" opacity=".68"><circle cx="42" cy="30" r="2"/><circle cx="69" cy="157" r="2"/><circle cx="100" cy="59" r="2"/><circle cx="204" cy="37" r="2"/><circle cx="228" cy="161" r="2"/><circle cx="178" cy="91" r="2"/><circle cx="50" cy="104" r="2"/><circle cx="243" cy="72" r="2"/></g>
        <path d="M92 133c28-51 77-55 99-9-30 25-66 31-99 9Z" fill="#f9e7ca" opacity=".78"/>
      </svg>
    );
  }
  return (
    <svg viewBox="0 0 280 210" role="presentation" aria-hidden="true">
      <rect width="280" height="210" fill="#242e36"/>
      <g stroke="#9dc4dd" strokeWidth="2" opacity=".8"><path d="M58 106 128 52 212 86 178 159 93 169 58 106Z"/><path d="M128 52 178 159M212 86 93 169M58 106 212 86"/></g>
      <g fill="#d5e9ef" stroke="#242e36" strokeWidth="4"><circle cx="58" cy="106" r="12"/><circle cx="128" cy="52" r="12"/><circle cx="212" cy="86" r="12"/><circle cx="178" cy="159" r="12"/><circle cx="93" cy="169" r="12"/></g>
      <circle cx="128" cy="52" r="5" fill="#da806b"/><circle cx="178" cy="159" r="5" fill="#da806b"/>
    </svg>
  );
}

export function LabsFolders() {
  return (
    <section className={styles.section} aria-labelledby="labs-folders-heading">
      <div className={styles.scene}>
        <header className={styles.board}>
          <div className={styles.boardTop}>
            <span>THE LAB BENCH</span>
            <span>CONFLUENCE / ML LABS</span>
          </div>
          <div className={styles.boardIntro}>
            <div>
              <p className={styles.kicker}>A PLACE TO TRY THINGS</p>
              <h2 id="labs-folders-heading">Pick a lab.<br />See what happens.</h2>
            </div>
            <div className={styles.note} aria-label="Pick a question. Change a setting. Follow what moves.">
              <span className={styles.clip} aria-hidden="true" />
              <p>Pick a question.<br />Change a setting.<br />Follow what moves.</p>
            </div>
            <div className={styles.boardPhoto} aria-hidden="true">
              <div><LabPrint kind="classical" /></div>
            </div>
          </div>
        </header>

        <div className={styles.stack}>
          {folders.map((folder) => (
            <article key={folder.id} className={`${styles.folder} ${styles[folder.id]}`} aria-labelledby={`folder-${folder.id}`}>
              <div className={styles.paperEdge} aria-hidden="true" />
              <div className={styles.tab} aria-hidden="true">{folder.label}</div>
              {folder.id === "agents" && <div className={styles.binderClip} aria-hidden="true" />}
              <div className={styles.folderFace}>
                {folder.id === "generative" && <div className={styles.cassette} aria-hidden="true"><span /><span /></div>}
                <div className={styles.folderCopy}>
                  <h3 id={`folder-${folder.id}`}>{folder.title}</h3>
                  <p>{folder.description}</p>
                  <ul>
                    {folder.links.map((link) => (
                      <li key={link.href}><Link href={link.href}>{link.label}<span aria-hidden="true">↗</span></Link></li>
                    ))}
                  </ul>
                </div>
                <div className={styles.polaroid} aria-hidden="true">
                  <div className={styles.print}><LabPrint kind={folder.id} /></div>
                  <span>{folder.id === "classical" ? "decision boundary / live" : folder.id === "generative" ? "from noise / to form" : "workflow / in motion"}</span>
                </div>
              </div>
            </article>
          ))}
        </div>

        <div className={styles.footer}>
          <span>KEEP EXPLORING</span>
          <div className={styles.footerDestinations}>
            <Link href="/labs/foundations/optimization">Math foundations <span aria-hidden="true">↗</span></Link>
            <Link href="/learn">Learning challenges <span aria-hidden="true">↗</span></Link>
          </div>
          <Link href="/labs">View every lab <span aria-hidden="true">↗</span></Link>
        </div>
      </div>
    </section>
  );
}
