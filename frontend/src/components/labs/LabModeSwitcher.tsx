export type LabViewMode = "learn" | "research";

/** Small, state-preserving mode control shared by interactive laboratory routes. */
export function LabModeSwitcher({
  mode,
  onModeChange,
}: {
  mode: LabViewMode;
  onModeChange: (mode: LabViewMode) => void;
}) {
  return (
    <div role="group" aria-label="Laboratory view mode" className="inline-flex rounded-lg border border-border bg-background p-1">
      {(["learn", "research"] as const).map((option) => (
        <button
          key={option}
          type="button"
          aria-pressed={mode === option}
          onClick={() => onModeChange(option)}
          className={`min-h-9 rounded-md px-3 text-xs font-medium capitalize transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${mode === option ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:bg-accent hover:text-foreground"}`}
        >
          {option === "learn" ? "Learn" : "Research"}
        </button>
      ))}
    </div>
  );
}
