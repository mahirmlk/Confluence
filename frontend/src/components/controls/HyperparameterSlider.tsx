"use client";

import React, { useEffect, useId, useState } from "react";
import * as SliderPrimitive from "@radix-ui/react-slider";

interface HyperparameterSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  formatValue?: (value: number) => string;
  unit?: string;
  description?: string;
  defaultValue?: number;
  /** Map the thumb logarithmically across wide positive ranges (e.g. C). */
  logScale?: boolean;
}

/**
 * Slider with an editable numeric value (ML_LAB_DESIGN §3): associated
 * label, bounds, keyboard steps and commit-on-blur/Enter validation.
 * Dragging updates immediately; typing commits only on blur/Enter so
 * partial numbers never reach the draft configuration.
 */
export function HyperparameterSlider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  formatValue = (v) => v.toFixed(2),
  unit,
  description,
  defaultValue,
  logScale = false,
}: HyperparameterSliderProps) {
  const inputId = useId();
  const boundsId = `${inputId}-bounds`;
  const descId = `${inputId}-desc`;
  const useLog = logScale && min > 0 && max > min;
  const logMin = Math.log10(min);
  const logMax = Math.log10(max);
  const toPosition = (v: number) => useLog
    ? Math.round(((Math.log10(Math.min(max, Math.max(min, v))) - logMin) / (logMax - logMin)) * 1000)
    : v;
  const fromPosition = (p: number) => {
    if (!useLog) return p;
    const raw = Math.pow(10, logMin + (p / 1000) * (logMax - logMin));
    const snapped = step > 0 ? Math.round(raw / step) * step : raw;
    return Math.min(max, Math.max(min, Math.round(snapped * 1e10) / 1e10));
  };
  const [draft, setDraft] = useState(() => String(value));
  const [editing, setEditing] = useState(false);

  useEffect(() => {
    if (!editing) setDraft(String(value));
  }, [value, editing]);

  const commitDraft = () => {
    setEditing(false);
    const parsed = Number.parseFloat(draft);
    if (!Number.isFinite(parsed)) {
      setDraft(String(value));
      return;
    }
    const clamped = Math.min(max, Math.max(min, parsed));
    const snapped = step > 0 ? Math.round(clamped / step) * step : clamped;
    const bounded = Math.min(max, Math.max(min, Math.round(snapped * 1e10) / 1e10));
    setDraft(String(bounded));
    if (bounded !== value) onChange(bounded);
  };

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between gap-2 text-sm">
        <label htmlFor={inputId} className="min-w-0 font-medium text-foreground">
          {label}
          {unit ? <span className="ml-1 text-xs font-normal text-muted-foreground">({unit})</span> : null}
        </label>
        <span className="flex items-center gap-1.5">
          <input
            id={inputId}
            type="number"
            inputMode="decimal"
            min={min}
            max={max}
            step={step}
            value={draft}
            aria-describedby={description ? `${boundsId} ${descId}` : boundsId}
            aria-label={`${label}, editable value between ${min} and ${max}`}
            className="min-h-9 w-20 shrink-0 rounded-md border border-border bg-background px-2 py-1 text-right font-mono text-sm tabular-nums text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            onFocus={() => setEditing(true)}
            onChange={(event) => setDraft(event.target.value)}
            onBlur={commitDraft}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                commitDraft();
                event.currentTarget.blur();
              }
              if (event.key === "Escape") {
                setDraft(String(value));
                setEditing(false);
                event.currentTarget.blur();
              }
            }}
          />
          {defaultValue !== undefined && value !== defaultValue && (
            <button
              type="button"
              onClick={() => onChange(defaultValue)}
              aria-label={`Reset ${label} to default ${formatValue(defaultValue)}`}
              className="min-h-9 rounded-md px-1.5 text-xs font-medium text-muted-foreground underline underline-offset-2 transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              Reset
            </button>
          )}
        </span>
      </div>
      {description && (
        <p id={descId} className="text-sm leading-relaxed text-muted-foreground">
          {description}
        </p>
      )}
      <SliderPrimitive.Root
        aria-label={label}
        aria-valuetext={`${formatValue(value)}${unit ? ` ${unit}` : ""}, range ${min} to ${max}`}
        className="relative flex h-7 max-md:h-10 w-full touch-none select-none items-center"
        value={[toPosition(value)]}
        min={useLog ? 0 : min}
        max={useLog ? 1000 : max}
        step={useLog ? 1 : step}
        onValueChange={([p]) => onChange(fromPosition(p))}
      >
        <SliderPrimitive.Track className="relative h-1.5 max-md:h-2 grow rounded-full bg-secondary">
          <SliderPrimitive.Range className="absolute h-full rounded-full bg-primary" />
        </SliderPrimitive.Track>
        <SliderPrimitive.Thumb className="block h-4 w-4 max-md:h-6 max-md:w-6 rounded-full border border-primary/50 bg-background shadow transition-colors duration-150 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-50" />
      </SliderPrimitive.Root>
      <p id={boundsId} className="text-xs tabular-nums text-muted-foreground">
        {min} – {max}
        {unit ? ` ${unit}` : ""} · step {step}
      </p>
    </div>
  );
}
