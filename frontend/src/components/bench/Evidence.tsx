import { experiments } from "./experiments";
const f = (n: number) => String(+n.toFixed(4));
export function Evidence({
  id,
  x,
  move,
}: {
  id: string;
  x: number;
  move: (n: number) => void;
}) {
  const [a, b] = experiments[id].change(x);
  const row = (label: string, items: string[], active = items.length) => (
    <div className="benchProof">
      <b>{label}</b>
      <div>
        {items.map((v, i) => (
          <span key={i} data-active={i < active}>
            {v}
          </span>
        ))}
      </div>
    </div>
  );
  switch (id) {
    case "agent-evaluation":
      return row(
        "Case log · run in order",
        [
          "1 · Match",
          "2 · Match",
          "3 · Wrong record",
          "4 · Correct refusal",
        ].map((v, i) => (i < x ? v : i + 1 + " · Pending")),
        x,
      );
    case "agent-workflow":
      return row(
        "Score → decision",
        [90, 70, 60, 30].map(
          (v, i) =>
            v +
            " → " +
            (v >= x
              ? i < 2
                ? "Match"
                : "Unsupported answer"
              : i < 2
                ? "Miss"
                : "Correct refusal"),
        ),
      );
    case "agent-guardrails":
      return (
        <div className="benchProof">
          <b>
            {
              [
                "Invalid arguments · rejected",
                "Unlisted tool · denied",
                "Allowed read · executed",
                "Write · waiting for approval",
                "Approved write · simulated",
              ][x]
            }
          </b>
          <div>
            {[
              "Invalid",
              "Unlisted",
              "Read",
              "Request write",
              "Approve write",
            ].map((v, i) => (
              <button
                key={v}
                disabled={i === 4 && x !== 3 && x !== 4}
                aria-pressed={x === i}
                onClick={() => move(i)}
              >
                {v}
              </button>
            ))}
          </div>
        </div>
      );
    case "retrieval":
      return row(
        "Ranked passages · shaded items enter context",
        Array.from(
          { length: 8 },
          (_, i) => i + 1 + ([0, 3, 6].includes(i) ? " hit" : " miss"),
        ),
        x,
      );
    case "tokenizer-position":
      return row(
        "Each box is one token",
        Array.from({ length: a }, (_, i) =>
          "abababab".slice(b * i, b * (i + 1)),
        ),
      );
    case "computer-vision":
      return (
        <div className="benchProof">
          <b>Input patch · centre minus each direct neighbour</b>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(3,1fr)",
              maxWidth: 190,
            }}
          >
            {Array.from({ length: 9 }, (_, i) => {
              const v = i === 4 ? x : 64;
              return (
                <span
                  key={i}
                  style={{
                    background: "rgb(" + [v, v, v].join(",") + ")",
                    color: v > 118 ? "black" : "white",
                    textAlign: "center",
                  }}
                >
                  {v}
                </span>
              );
            })}
          </div>
        </div>
      );
    case "classical-ml-workspace":
      return row(
        "Nearest first · shaded votes count",
        ["B", "R", "R", "B", "B", "R", "R", "R", "B"],
        x,
      );
    case "logistic-regression":
      return row(
        "Predictions by score",
        [12, 35, 44, 55, 72, 91].map(
          (s, i) =>
            s +
            "% " +
            (s >= x
              ? [1, 4, 5].includes(i)
                ? "hit"
                : "false alarm"
              : [1, 4, 5].includes(i)
                ? "miss"
                : "correct rejection"),
        ),
      );
    case "optimization":
      return row(
        "Positions after each update",
        Array.from({ length: 7 }, (_, i) => f((1 - 4 * x) ** i)),
      );
    case "neural-network":
      return row(
        "Hidden units after ReLU",
        [1, -1].map((v) => f(v + x) + " → " + f(Math.max(0, v + x))),
      );
    case "transformer-microscope":
      return row("Contributions to the output", [
        "A · " + f(2 * (1 - a / 100)),
        "B · " + f((8 * a) / 100),
        "Sum · " + f(b),
      ]);
    case "text-generation":
      return row(
        "Probability by logit",
        [2, 1, 0].map((z) => z + " → " + f(a * Math.exp((z - 2) / x)) + "%"),
      );
    case "bayes":
      return row("Among 10,000 parts", [
        90 * x + " true alerts",
        b + " false alerts",
        10 * x + " missed defects",
      ]);
    case "forecasting":
      return row(
        "Actual vs drift · last-value forecast stays at 10",
        [1, 2, 3].map((t) => f(10 + t * x) + " vs " + (10 + t)),
      );
    case "reinforcement-learning":
      return row(
        "Discount the reward one step at a time",
        [0, 1, 2, 3].map((t) => "t" + t + " · " + f(10 * x ** t)),
      );
    case "pipeline-engineering":
      return row("How the same training value changes", [
        "3 − 2 = 1",
        "3 − " + f(a) + " = " + f(3 - a) + " with leakage",
      ]);
    case "generative-diffusion":
      return row(
        "Sample at three fixed noise values",
        [-1, 0, 1].map((noise) => "ε = " + noise + " → " + f(a + b * noise)),
      );
    case "flow-matching":
      return row(
        "Euler path · first few steps",
        Array.from({ length: Math.min(5, x + 1) }, (_, i) =>
          f((1 + 1 / x) ** i),
        ),
      );
    case "inference-efficiency":
      return row("Storage split", [
        "Keys · " + f(a / 2) + " MiB",
        "Values · " + f(a / 2) + " MiB",
      ]);
    case "matrices":
      return row("Transformed corners in order", [
        "(0, 0)",
        "(2, 0)",
        "(2, " + x + ")",
        "(0, " + x + ")",
      ]);
    case "vectors":
      return row("Components of the longer arrow", [
        "Along · " + f(a / 2),
        "Across · " + f(3 * Math.sin((x * Math.PI) / 180)),
      ]);
    case "span-bases":
      return row(
        "Reconstruct the target",
        x === 0
          ? ["No vertical component possible"]
          : [
              "Horizontal · " + f(a) + " + (" + f(b) + ") = 0",
              "Vertical · " + f(a) + " × " + x + " ≈ 1",
            ],
      );
    case "matrix-svd":
      return row("Squared singular values", [
        "Kept · 16",
        "Discarded · " + f(x * x),
      ]);
    case "discrete-probability":
      return row("Out of 1,000 rounds on average", [
        f(10 * a) + " with hits",
        f(1000 - 10 * a) + " without",
      ]);
    case "sampling-statistics":
      return row("If you quadrupled the sample", [
        "n = " + 4 * x,
        "Standard error · " + f(a / 2) + " s",
      ]);
    case "info-theory":
      return row("Average cost in bits", [
        "Coin uncertainty · " + f(a - b),
        "Excess cost · " + f(b),
      ]);
    case "mutual-information":
      return row("For 100 transmissions of a zero on average", [
        100 - x + " zeros",
        x + " ones",
      ]);
    case "derivatives":
      return row("Errors relative to slope 12", [
        "Forward · " + f(a - 12),
        "Centred · " + f(b - 12),
      ]);
    case "multivariable-calculus":
      return row("Contributions along the two axes", [
        "Horizontal · " + f(2 * Math.cos((x * Math.PI) / 180)),
        "Vertical · " + f(4 * Math.sin((x * Math.PI) / 180)),
      ]);
    case "chain-rule": {
      const p = 1 / (1 + Math.exp(-2 * x));
      return row("Factors in the gradient", [
        "Error · " + f(p - 1),
        "Sigmoid slope · " + f(p * (1 - p)),
        "Input · 2",
      ]);
    }
    default:
      return null;
  }
}
