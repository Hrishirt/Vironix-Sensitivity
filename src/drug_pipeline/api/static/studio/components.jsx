/* components.jsx — UI building blocks for Drug Sensitivity Studio */
const { useState, useRef, useEffect, useMemo } = React;

/* ---------- small primitives ---------- */

function Label({ children, hint }) {
  return (
    <div className="flex items-baseline gap-2 mb-2">
      <span className="text-[12px] font-semibold uppercase tracking-[0.14em] text-slate-400">{children}</span>
      {hint && <span className="text-[12px] font-medium tracking-normal normal-case text-slate-500">{hint}</span>}
    </div>
  );
}

const fieldBase =
  "w-full rounded-xl bg-slate-950/40 border border-white/[0.07] text-slate-100 " +
  "placeholder:text-slate-500 px-4 py-3 text-[15px] outline-none transition " +
  "focus:border-teal-300/50 focus:ring-2 focus:ring-teal-300/15 hover:border-white/[0.13]";

/* ---------- typeahead cell-line search ---------- */

function CellLineSearch({ list, value, onChange }) {
  const [q, setQ] = useState(value || "");
  const [open, setOpen] = useState(false);
  const [hi, setHi] = useState(0);
  const boxRef = useRef(null);

  useEffect(() => { setQ(value || ""); }, [value]);
  useEffect(() => {
    const h = (e) => { if (boxRef.current && !boxRef.current.contains(e.target)) setOpen(false); };
    document.addEventListener("mousedown", h);
    return () => document.removeEventListener("mousedown", h);
  }, []);

  const matches = useMemo(() => {
    const s = q.trim().toLowerCase();
    if (!s) return list.slice(0, 8);
    return list.filter(c => c.toLowerCase().includes(s)).slice(0, 12);
  }, [q, list]);

  const choose = (c) => { onChange(c); setQ(c); setOpen(false); };

  const onKey = (e) => {
    if (!open && (e.key === "ArrowDown" || e.key === "Enter")) { setOpen(true); return; }
    if (e.key === "ArrowDown") { e.preventDefault(); setHi(h => Math.min(h + 1, matches.length - 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setHi(h => Math.max(h - 1, 0)); }
    else if (e.key === "Enter") { e.preventDefault(); if (matches[hi]) choose(matches[hi]); }
    else if (e.key === "Escape") setOpen(false);
  };

  return (
    <div className="relative" ref={boxRef}>
      <div className="relative">
        <svg className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-slate-500" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>
        <input
          className={fieldBase + " pl-10"}
          value={q}
          placeholder="Search cell lines…"
          onChange={(e) => { setQ(e.target.value); setOpen(true); setHi(0); }}
          onFocus={() => setOpen(true)}
          onKeyDown={onKey}
        />
        {value && (
          <span className="absolute right-3 top-1/2 -translate-y-1/2 flex items-center gap-1 text-teal-300/90 text-[12px] font-semibold">
            <span className="h-1.5 w-1.5 rounded-full bg-teal-300 shadow-[0_0_8px_2px_rgba(45,212,191,0.5)]"></span>
            selected
          </span>
        )}
      </div>

      {open && matches.length > 0 && (
        <div className="absolute z-30 mt-2 w-full overflow-hidden rounded-xl border border-white/[0.08] bg-[#0b1020]/95 backdrop-blur-xl shadow-2xl shadow-black/60">
          <div className="max-h-[244px] overflow-y-auto py-1 ddscroll">
            {matches.map((c, i) => {
              const active = c === value;
              return (
                <button
                  key={c}
                  onMouseEnter={() => setHi(i)}
                  onClick={() => choose(c)}
                  className={"flex w-full items-center justify-between px-4 py-2.5 text-left text-[15px] transition " +
                    (active ? "text-teal-200 " : "text-slate-200 ") +
                    (i === hi ? "bg-teal-300/10" : "bg-transparent")}
                >
                  <span className="font-medium tabular-nums tracking-wide">{c}</span>
                  {active && <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5"><path d="M20 6 9 17l-5-5"/></svg>}
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

/* ---------- preset dropdown ---------- */

function PresetSelect({ presets, value, onChange }) {
  const [open, setOpen] = useState(false);
  const ref = useRef(null);
  useEffect(() => {
    const h = (e) => { if (ref.current && !ref.current.contains(e.target)) setOpen(false); };
    document.addEventListener("mousedown", h);
    return () => document.removeEventListener("mousedown", h);
  }, []);
  const cur = presets.find(p => p.name === value);
  return (
    <div className="relative" ref={ref}>
      <button onClick={() => setOpen(o => !o)} className={fieldBase + " flex items-center justify-between text-left"}>
        <span className={cur ? "text-slate-100" : "text-slate-500"}>
          {cur ? <>{cur.name} <span className="text-slate-500">— {cur.pathway}</span></> : "Select a reference compound…"}
        </span>
        <svg className={"text-slate-400 transition " + (open ? "rotate-180" : "")} width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="m6 9 6 6 6-6"/></svg>
      </button>
      {open && (
        <div className="absolute z-30 mt-2 w-full overflow-hidden rounded-xl border border-white/[0.08] bg-[#0b1020]/95 backdrop-blur-xl shadow-2xl shadow-black/60">
          <div className="py-1 max-h-[280px] overflow-y-auto ddscroll">
            {presets.map(p => (
              <button key={p.name} onClick={() => { onChange(p); setOpen(false); }}
                className={"flex w-full flex-col items-start px-4 py-2.5 text-left transition hover:bg-teal-300/10 " + (p.name === value ? "bg-teal-300/[0.07]" : "")}>
                <span className="text-[15px] font-medium text-slate-100">{p.name}</span>
                <span className="text-[12.5px] text-slate-500">{p.pathway}</span>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

/* ---------- segmented model toggle ---------- */

function Segmented({ options, value, onChange }) {
  return (
    <div className="relative grid grid-cols-2 gap-1 rounded-xl bg-slate-950/50 border border-white/[0.07] p-1">
      {options.map(o => {
        const on = o.value === value;
        return (
          <button key={o.value} onClick={() => onChange(o.value)}
            className={"relative z-10 rounded-lg py-2.5 text-[14px] font-semibold transition " +
              (on ? "text-slate-950" : "text-slate-300 hover:text-white")}>
            {on && <span className="absolute inset-0 -z-10 rounded-lg bg-teal-300 shadow-[0_0_20px_-2px_rgba(45,212,191,0.6)]"></span>}
            {o.label}
          </button>
        );
      })}
    </div>
  );
}

/* ---------- number stepper ---------- */

function Stepper({ value, onChange, min = 4, max = 12 }) {
  const set = (v) => onChange(Math.max(min, Math.min(max, v)));
  return (
    <div className="flex items-center rounded-xl bg-slate-950/40 border border-white/[0.07] overflow-hidden w-[120px]">
      <button onClick={() => set(value - 1)} className="px-3.5 py-3 text-slate-400 hover:text-white hover:bg-white/[0.04] transition text-lg leading-none">−</button>
      <span className="flex-1 text-center text-[15px] font-semibold tabular-nums text-slate-100">{value}</span>
      <button onClick={() => set(value + 1)} className="px-3.5 py-3 text-slate-400 hover:text-white hover:bg-white/[0.04] transition text-lg leading-none">+</button>
    </div>
  );
}

/* ---------- toggle switch ---------- */

function Switch({ checked, onChange, label }) {
  return (
    <button onClick={() => onChange(!checked)} className="flex items-center gap-3 group">
      <span className={"relative h-6 w-11 rounded-full transition " + (checked ? "bg-teal-300/90" : "bg-slate-700")}>
        <span className={"absolute top-0.5 h-5 w-5 rounded-full bg-white shadow transition-all " + (checked ? "left-[22px]" : "left-0.5")}></span>
      </span>
      <span className="text-[14px] font-medium text-slate-300 group-hover:text-white transition">{label}</span>
    </button>
  );
}

Object.assign(window, { Label, fieldBase, CellLineSearch, PresetSelect, Segmented, Stepper, Switch });
